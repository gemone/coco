"""The web fetch tool: one GET, the page as Markdown.

Depends on the contract (coco-api) and trafilatura -- never on the
application or the core. The tool fetches a URL over HTTP(S) and hands the
model the page as Markdown, under its title line,
instead of raw HTML: trafilatura pulls the main content out and renders it in
Markdown shape, so a 260k-character tag soup turns into a few thousand
characters the model can actually read. Pages whose content only exists after
JavaScript runs are the known limit: a plain GET sees the shell, and the
optional ``render`` extra drives a headless Chromium for those -- off by
default, a clear error names the two commands that enable it.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from typing import Any

import anyio
lazy import trafilatura

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.tools import Tool, ToolPlugin
from coco.tools.views import ToolDisplaySpec, WebViews

#: How much raw HTML the no-content fallback keeps: enough to see the shell's
#: shape, never enough to bury the model.
_FALLBACK_CHARS = 2000
#: Bound on a single GET body: enough for extraction, never enough to grow
#: without limit on a large or infinite stream.
_MAX_RESPONSE_BYTES = 5 * 1024 * 1024
#: Wall-clock bound on reading that body: a trickle that never idles still
#: has to finish.
_HTTP_TOTAL_TIMEOUT_S = 30.0
#: Read size so the deadline is checked often enough without a syscall per byte.
_READ_CHUNK = 64 * 1024
#: A browser UA and language get the page a reader would see: the tool UA met
#: DuckDuckGo's bot challenge and localized result pages.
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
_ACCEPT = "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8"
_ACCEPT_LANGUAGE = "en-US,en;q=0.9"
#: The legacy environment lever for the Brave key, read only when neither
#: the inline key nor the named credential supplies one.
_BRAVE_ENV = "BRAVE_API_KEY"
#: The page's ``title`` element, attributes and case aside, across lines.
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _checked_url(url: object) -> str:
    """The URL when it is an HTTP(S) address with a host; anything else --
    another scheme, a missing host, an unparseable address -- raises."""
    if not isinstance(url, str):
        raise ValueError(f"web_fetch: URL must be a string, got {type(url).__name__}")
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
    except ValueError as exc:
        raise ValueError(f"web_fetch: invalid URL {url!r}: {exc}") from exc
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise ValueError(
            f"web_fetch: only http:// and https:// URLs are supported, got {url!r}"
        )
    return url


class _HttpOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects only to checked HTTP(S) URLs.

    urllib's own handler allows redirects to ``ftp:``, and the default opener
    installs ``file:``, ``data:`` and ``ftp:`` handlers beside the HTTP ones;
    this refuses any redirect target outside HTTP(S), mirroring the check on
    the initial URL.
    """

    def http_error_302(self, req, fp, code, msg, headers):
        location = headers.get("location") or headers.get("uri")
        if location:
            _checked_url(urllib.parse.urljoin(req.full_url, location))
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_HTTP_OPENER = urllib.request.build_opener(_HttpOnlyRedirects)


def _read_capped(response: Any, url: str) -> str:
    """``response``'s body as text, stopped at the byte cap or the wall-clock
    deadline. A body over the cap keeps the prefix and names the truncation;
    a trickle that never finishes names the URL and the deadline."""
    deadline = time.monotonic() + _HTTP_TOTAL_TIMEOUT_S
    buf = bytearray()
    while len(buf) < _MAX_RESPONSE_BYTES:
        if time.monotonic() >= deadline:
            raise ValueError(f"{url}: timed out after {_HTTP_TOTAL_TIMEOUT_S:g}s")
        chunk = response.read(min(_READ_CHUNK, _MAX_RESPONSE_BYTES - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
    text = bytes(buf).decode("utf-8", errors="replace")
    if len(buf) >= _MAX_RESPONSE_BYTES:
        text += f"\n\n(truncated at {_MAX_RESPONSE_BYTES} bytes)"
    return text


def _http_get(url: str, headers: Mapping[str, str] | None = None) -> str:
    """The page body as text, capped in size and wall-clock time;
    connection and HTTP failures name the URL."""
    checked = _checked_url(url)
    request = urllib.request.Request(
        checked,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": _ACCEPT,
            "Accept-Language": _ACCEPT_LANGUAGE,
            **(headers or {}),
        },
    )
    try:
        with _HTTP_OPENER.open(request, timeout=_HTTP_TOTAL_TIMEOUT_S) as response:
            return _read_capped(response, url)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ValueError(f"{url}: {exc.reason}") from exc


def _looks_like_html(body: str) -> bool:
    """Whether the body is HTML at all: plain text (a raw test file, a JSON
    document) passes through verbatim and never meets the extractor."""
    head = body[:512].lstrip().lower()
    return head.startswith(("<!doctype html", "<html")) or "<html" in head


def _markdown(body: str) -> str | None:
    """The page's main content as Markdown. Plain text is not a conversion
    job: it comes back whole. HTML that yields no main content -- a shell, an
    empty page -- returns ``None`` for the fallback."""
    if not _looks_like_html(body):
        return None
    try:
        extracted = trafilatura.extract(
            body,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            favor_recall=True,
        )
    except Exception:  # extraction is best-effort: raw HTML is the fallback
        return None
    return extracted if extracted and extracted.strip() else None


def _extract(body: str, url: str, rendered: bool) -> str:
    """The conversion pipeline: main content as Markdown under the title
    line, or the no-content fallback. trafilatura is CPU-bound, so the
    caller runs this in a worker thread, never on the event loop."""
    markdown = _markdown(body)
    if markdown is not None:
        title = _title(body)
        return f"<title>{title}</title>\n{markdown}" if title else markdown
    return _fallback(url, body, rendered)


def _title(body: str) -> str:
    """The page's title as one line, entities decoded and whitespace folded;
    empty when the page has none."""
    match = _TITLE.search(body)
    if match is None:
        return ""
    return " ".join(html.unescape(match[1]).split())


def _playwright_html(url: str) -> str:
    """The page after JavaScript runs; the error names how to enable it."""
    checked = _checked_url(url)
    try:
        from playwright.sync_api import Error as PlaywrightError, Response, sync_playwright
    except ImportError as exc:
        raise ValueError(
            "web_fetch render=true needs the render extra: sync with "
            "'coco-tools[render]' and run 'playwright install chromium'"
        ) from exc
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(user_agent=_USER_AGENT)
            refused: list[str] = []

            def check_redirect(response: Response) -> None:
                location = response.headers.get("location")
                if (
                    response.status not in (301, 302, 303, 307, 308)
                    or not location
                ):
                    return
                target = urllib.parse.urljoin(response.url, location)
                try:
                    _checked_url(target)
                except ValueError:
                    refused.append(target)

            page.on("response", check_redirect)
            try:
                page.goto(checked, wait_until="domcontentloaded", timeout=45_000)
            except PlaywrightError as exc:
                if refused:
                    raise ValueError(
                        f"web_fetch: redirect to {refused[0]!r} refused: only "
                        "http:// and https:// URLs are supported"
                    ) from exc
                if "ERR_UNSAFE_REDIRECT" in str(exc):
                    raise ValueError(
                        f"web_fetch: {url} redirects to a URL that is not http:// "
                        "or https://; only those are supported"
                    ) from exc
                raise
            page.wait_for_timeout(800)
            if refused:
                raise ValueError(
                    f"web_fetch: redirect to {refused[0]!r} refused: only "
                    "http:// and https:// URLs are supported"
                )
            try:
                _checked_url(page.url)
            except ValueError as exc:
                raise ValueError(
                    f"web_fetch: {url} navigated to {page.url!r}; only http:// "
                    "and https:// URLs are supported"
                ) from exc
            return page.content()
        finally:
            browser.close()


def _capped(text: str) -> str:
    """The rendered DOM has no bound of its own: cap it the way the HTTP
    path is capped (a character count, not a byte encode -- the goal is
    the memory bound, not an exact byte count), or a JS-heavy page
    materializes hundreds of MB before extraction ever runs."""
    if len(text) > _MAX_RESPONSE_BYTES:
        return text[:_MAX_RESPONSE_BYTES] + (
            f"\n\n(truncated at {_MAX_RESPONSE_BYTES} bytes)"
        )
    return text


def _fallback(url: str, html: str, rendered: bool) -> str:
    """The no-content answer: what happened and enough raw HTML to see it."""
    note = f"(web_fetch: no main content extracted from {url}"
    if not rendered:
        note += "; the page may be JavaScript-rendered -- retry with render=true"
    note += ")\n\n"
    return note + html[:_FALLBACK_CHARS]


class WebFetchTool:
    """``web_fetch``: one HTTP(S) GET, the page's main content as Markdown
    under its title line.

    The extractor drops the ``title`` element with the rest of the head, and
    a model asked for a page's title went to the shell for it: the title is
    read off the raw HTML and prepended as ``<title>…</title>`` whenever the
    page has one. A page without one gets no line -- nothing is invented.
    """

    def __init__(self, fetch=None, render=None) -> None:
        self._fetch = fetch or _http_get
        self._render = render or _playwright_html
        self.name = "web_fetch"
        self.description = (
            "Fetch one URL over HTTP(S) and return the page's main content as "
            "Markdown, under a <title>…</title> first line when the page has "
            "one. Plain text (a raw file, a JSON document) comes back "
            "verbatim. A page with no extractable content answers with a note "
            "and a 2000-character head of the raw HTML: retry with "
            "render=true when the text only appears after JavaScript runs "
            "(needs the render extra; without it the error names how to "
            "enable it). An HTTP error names the URL and the status. Use "
            "web_search to find a URL; this tool reads one you already have, "
            "and fetching belongs here, never to curl or wget in run_command."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "the http:// or https:// address to fetch"},
                "render": {
                    "type": "boolean",
                    "description": (
                        "run JavaScript before extraction, for pages whose "
                        "text only appears after it (needs the render extra); "
                        "default false"
                    ),
                },
            },
            "required": ["url"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        url = _checked_url(arguments["url"])
        rendered = bool(arguments.get("render", False))
        body = await anyio.to_thread.run_sync(
            self._render if rendered else self._fetch, url
        )
        if rendered:
            body = _capped(body)
        if not rendered and not _looks_like_html(body):
            # Plain text -- a raw test file, a JSON document -- is already the
            # readable shape: it passes through whole, the ledger clips it.
            return body
        # The extraction is CPU-bound (trafilatura): keep it off the event
        # loop, in the worker thread like the fetch itself.
        return await anyio.to_thread.run_sync(_extract, body, url, rendered)


class WebFetchConfig(Section, frozen=True):
    """The ``web-fetch`` section: where ``web_search`` finds its Brave key.

    ``brave_key`` is a Brave Search API key (default ""), switching
    ``web_search`` to the reliable backend; ``brave_secret`` names a
    ``credentials.yaml`` entry holding that key (default ""), the way to
    configure it without the secret in config. The inline key wins, then the
    named credential, then the ``BRAVE_API_KEY`` environment variable -- a
    legacy lever kept for existing deployments. With none of the three the
    keyless DuckDuckGo backend takes over, best-effort against bot
    challenges.
    """

    brave_key: str = ""
    brave_secret: str = ""


def _brave_key(cfg: WebFetchConfig, ctx: Context) -> str:
    """The Brave key by precedence: the inline key, the named credential,
    the legacy environment variable; empty when none is configured."""
    if cfg.brave_key:
        return cfg.brave_key
    if cfg.brave_secret:
        secret = ctx.secret(cfg.brave_secret)
        if secret:
            return secret
    return os.environ.get(_BRAVE_ENV, "")


class WebFetchPlugin(ToolPlugin):
    """Provides the web fetch and web search tools through the tools
    extension point.

    Its ``web-fetch`` config section is ``WebFetchConfig``, whose docstring
    says how the Brave key is found.
    """

    config_spec = WebFetchConfig

    def __init__(self) -> None:
        self._tools: tuple[Tool, ...] | None = None
        self._key = ""

    async def setup(self, ctx: Context) -> None:
        """Register the extension points and this module's implementations --
        the tools and their views; the toolset is built once, after setup, on
        the first round."""
        ctx.register_hookspecs(ToolDisplaySpec)
        await super().setup(ctx)
        ctx.register_hooks(WebViews())
        self._key = _brave_key(ctx.config(WebFetchConfig), ctx)
        self._tools = None

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        if self._tools is None:
            self._tools = (WebFetchTool(), WebSearchTool(key=self._key))
        return self._tools


class WebSearchTool:
    """``web_search``: a web search, the results as ``title — url`` lines.

    Two backends, chosen at construction: a Brave Search key is the reliable
    path; the keyless DuckDuckGo Lite backend is best-effort and loses to bot
    challenges, where the error says what to configure.
    """

    def __init__(self, key: str = "", get=None) -> None:
        self._key = key.strip()
        self._get = get or _http_get
        self.name = "web_search"
        self.description = (
            "Search the web and return the top results as 'title — url' "
            "lines -- titles and addresses only, no page text: web_fetch a "
            "result to read it. Without a Brave key configured the keyless "
            "backend is best-effort: DuckDuckGo Lite, then Bing, and when "
            "both refuse the error names what to configure."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "the search query"},
                "count": {"type": "integer", "description": "results, default 8"},
            },
            "required": ["query"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        query = arguments["query"]
        count = int(arguments.get("count", 8))
        if self._key:
            body = await anyio.to_thread.run_sync(self._brave, query, count)
            return _brave_results(body, count)
        body = await anyio.to_thread.run_sync(self._duckduckgo, query)
        try:
            return _lite_results(body, count)
        except ValueError as challenge:
            # DuckDuckGo challenges datacenter addresses; Bing serves a plain
            # result page to the same reader, so the keyless path degrades to
            # it instead of losing search entirely.
            body = await anyio.to_thread.run_sync(self._bing, query, count)
            lines = _bing_results(body, count)
            if lines:
                return lines
            raise challenge

    def _brave(self, query: str, count: int) -> str:
        url = (
            "https://api.search.brave.com/res/v1/web/search"
            f"?q={urllib.parse.quote_plus(query)}&count={count}"
        )
        return self._get(
            url,
            headers={
                "X-Subscription-Token": self._key,
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
            },
        )

    def _duckduckgo(self, query: str) -> str:
        url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote_plus(query)
        return self._get(url, headers={"User-Agent": _USER_AGENT})

    def _bing(self, query: str, count: int) -> str:
        url = (
            "https://www.bing.com/search?q="
            f"{urllib.parse.quote_plus(query)}&count={count}&setlang=en&cc=us"
        )
        return self._get(url, headers={"User-Agent": _USER_AGENT})


def _brave_results(body: str, count: int) -> str:
    """The Brave JSON payload as 'title — url' lines."""
    data = json.loads(body)
    results = (data.get("web") or {}).get("results") or []
    if not results:
        return "(web_search: no results)"
    return "\n".join(
        f"{row.get('title', '').strip()} — {row.get('url', '')}"
        for row in results[:count]
        if row.get("url")
    )


def _lite_results(body: str, count: int) -> str:
    """The DuckDuckGo Lite page as 'title — url' lines; a bot challenge is a
    configuration error, not empty results."""
    if "anomaly-modal" in body:
        raise ValueError(
            "web_search: the keyless DuckDuckGo backend hit a bot challenge -- "
            f"configure a Brave key (web-fetch.brave_key, web-fetch.brave_secret or {_BRAVE_ENV})"
        )
    rows = re.findall(
        r'href="(https?://[^"]+)"[^>]*class=.result-link.[^>]*>([^<]+)</a>', body
    )
    seen: set[str] = set()
    lines: list[str] = []
    for url, title in rows:
        if url in seen:
            continue
        seen.add(url)
        lines.append(f"{title.strip()} — {url}")
        if len(lines) >= count:
            break
    return "\n".join(lines) if lines else "(web_search: no results)"


def _bing_results(body: str, count: int) -> str:
    """The Bing result page as 'title — url' lines; empty when the page is a
    challenge or carries no organic results, so the caller keeps its error."""
    seen: set[str] = set()
    lines: list[str] = []
    for block in re.findall(r'<li class="b_algo".*?</li>', body, re.DOTALL):
        match = re.search(
            r'<h2[^>]*><a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.DOTALL
        )
        if match is None:
            continue
        url = html.unescape(match[1])
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", "", match[2])).split())
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        lines.append(f"{title} — {url}")
        if len(lines) >= count:
            break
    return "\n".join(lines)
