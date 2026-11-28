"""The web fetch tool: one GET, the page as Markdown.

The tool fetches a URL over HTTP(S) and hands the model the page as Markdown
instead of raw HTML: trafilatura pulls the main content out and renders it in
Markdown shape, so a 260k-character tag soup turns into a few thousand
characters the model can actually read. Pages whose content only exists after
JavaScript runs are the known limit: a plain GET sees the shell, and the
optional ``render`` extra drives a headless Chromium for those -- off by
default, a clear error names the two commands that enable it.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from typing import Any

import anyio
import trafilatura

from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.tools import Tool, ToolPlugin

#: How much raw HTML the no-content fallback keeps: enough to see the shell's
#: shape, never enough to bury the model.
_FALLBACK_CHARS = 2000
_USER_AGENT = "coco-web-fetch/0.1"


def _http_get(url: str) -> str:
    """The page body as text; connection and HTTP failures name the URL."""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise ValueError(f"web_fetch: {url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ValueError(f"web_fetch: {url}: {exc.reason}") from exc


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


def _playwright_html(url: str) -> str:
    """The page after JavaScript runs; the error names how to enable it."""
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "web_fetch render=true needs the render extra: sync with "
            "'coco-web-fetch[render]' and run 'playwright install chromium'"
        ) from exc
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(user_agent=_USER_AGENT)
            page.goto(url, wait_until="domcontentloaded", timeout=45_000)
            page.wait_for_timeout(800)
            return page.content()
        finally:
            browser.close()


def _fallback(url: str, html: str, rendered: bool) -> str:
    """The no-content answer: what happened and enough raw HTML to see it."""
    note = f"(web_fetch: no main content extracted from {url}"
    if not rendered:
        note += "; the page may be JavaScript-rendered -- retry with render=true"
    note += ")\n\n"
    return note + html[:_FALLBACK_CHARS]


class WebFetchTool:
    """``web_fetch``: one HTTP(S) GET, the page's main content as Markdown."""

    def __init__(self, fetch=None, render=None) -> None:
        self._fetch = fetch or _http_get
        self._render = render or _playwright_html
        self.name = "web_fetch"
        self.description = (
            "Fetch a URL over HTTP(S) and return the page's main content as "
            "Markdown. Set render=true for pages whose text only appears "
            "after JavaScript runs (needs the render extra)."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "render": {"type": "boolean", "description": "run JavaScript first"},
            },
            "required": ["url"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        url = arguments["url"]
        rendered = bool(arguments.get("render", False))
        body = await anyio.to_thread.run_sync(
            self._render if rendered else self._fetch, url
        )
        if not rendered and not _looks_like_html(body):
            # Plain text -- a raw test file, a JSON document -- is already the
            # readable shape: it passes through whole, the ledger clips it.
            return body
        markdown = _markdown(body)
        if markdown is not None:
            return markdown
        return _fallback(url, body, rendered)


class WebFetchPlugin(ToolPlugin):
    """Provides the web fetch tool through the tools extension point."""

    def __init__(self) -> None:
        self._tools: tuple[Tool, ...] | None = None

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation; the toolset
        is built once, after setup, on the first round."""
        await super().setup(ctx)
        self._tools = None

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        if self._tools is None:
            self._tools = (WebFetchTool(),)
        return self._tools
