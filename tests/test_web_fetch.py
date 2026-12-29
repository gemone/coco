"""The web fetch tool: conversion, fallback, and the render error.

The fetcher is injected, so no test touches the network; trafilatura runs for
real on hand-written HTML.
"""

import http.client
import io
import sys
import threading
import urllib.request

import pytest
from coco.api.config import AppConfig
from coco.tools import web as web_module
from coco.tools.web import WebFetchPlugin, WebFetchTool, WebSearchTool

from conftest import real_ctx, write_credentials

pytestmark = pytest.mark.anyio

ARTICLE = """<!doctype html>
<html><head><title>t</title></head><body>
<article>
  <h1>Heading One</h1>
  <p>First paragraph with a [link](https://example.com).</p>
  <ul><li>alpha</li><li>beta</li></ul>
</article>
</body></html>
"""


def tool() -> WebFetchTool:
    """The tool with an injected in-memory fetcher."""
    return WebFetchTool(fetch=lambda url: ARTICLE)


async def test_the_page_lands_as_markdown():
    out = await tool().run({"url": "https://example.com/a"})

    assert out.startswith("<title>t</title>\n"), "the title leads the body"
    assert "# Heading One" in out
    assert "- alpha" in out or "* alpha" in out, "lists render as Markdown"
    assert "<h1>" not in out, "raw tags do not survive"


async def test_the_extraction_runs_off_the_event_loop(monkeypatch):
    """trafilatura is CPU-bound: its extraction must land in a worker
    thread, never on the event loop that drives the rest of the session."""
    loop_thread = threading.get_ident()
    seen: list[int] = []
    real_markdown = web_module._markdown

    def spy(body: str) -> str | None:
        seen.append(threading.get_ident())
        return real_markdown(body)

    monkeypatch.setattr(web_module, "_markdown", spy)

    out = await tool().run({"url": "https://example.com/a"})

    assert out.startswith("<title>t</title>\n"), "the page still converts"
    assert seen, "the extractor ran"
    assert loop_thread not in seen, "extraction stayed on the event loop"


async def test_the_title_is_decoded_and_folded_to_one_line():
    """The extractor drops the head with the title in it; the tool reads the
    title off the raw HTML -- case, attributes, entities and line breaks
    aside -- and puts it first, so a model asked for a page's title does not
    go to the shell for it."""
    page = (
        "<!doctype html><html><head><TITLE class='x'>\n  Example &amp; Co\n"
        "  <b>Ltd</b>\n</TITLE></head><body><p>Text.</p></body></html>"
    )

    out = await WebFetchTool(fetch=lambda url: page).run({"url": "https://example.com/a"})

    assert out.splitlines()[0] == "<title>Example & Co <b>Ltd</b></title>"


async def test_a_page_without_a_title_gets_no_title_line():
    page = "<html><head></head><body><article><p>Only text.</p></article></body></html>"

    out = await WebFetchTool(fetch=lambda url: page).run({"url": "https://example.com/a"})

    assert "Only text." in out
    assert "<title>" not in out, "no title is invented"


async def test_a_shell_page_takes_the_fallback_with_the_render_pointer():
    shell = "<html><body><div id=root></div><script>var x = 1;</script></body></html>"
    fetcher = lambda url: shell

    out = await WebFetchTool(fetch=fetcher).run({"url": "https://example.com/shell"})

    assert out.startswith("(web_fetch: no main content extracted")
    assert "render=true" in out
    assert "<script>" in out, "the raw head keeps the shell's shape"


async def test_render_true_without_the_extra_names_the_two_commands(monkeypatch):
    """With the optional dependency absent the error names the extra and the
    install command. Playwright is installed in this workspace (coco-browser
    depends on it), so the absence is simulated at the import gate."""
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    fetcher = lambda url: ARTICLE

    with pytest.raises(ValueError, match="render extra"):
        await WebFetchTool(fetch=fetcher).run(
            {"url": "https://example.com/a", "render": True}
        )


async def test_the_plugin_contributes_read_only_tools():
    for fetch in WebFetchPlugin().tools():
        assert fetch.read_only is True
    assert "url" in {p for t in WebFetchPlugin().tools() for p in t.parameters["properties"]}


async def test_the_rendered_page_converts_like_any_other():
    calls: list[str] = []
    renderer = lambda url: calls.append(url) or ARTICLE

    out = await WebFetchTool(render=renderer).run(
        {"url": "https://example.com/js", "render": True}
    )

    assert "# Heading One" in out
    assert calls == ["https://example.com/js"]


async def test_plain_text_bodies_pass_through_verbatim():
    """A raw test file or a JSON document is not a conversion job: the body
    comes back whole, beyond the 2000-character fallback head."""
    body = "\n".join(f"def test_{i}(): ...  " + "x" * 60 for i in range(80))
    fetcher = lambda url: body

    out = await WebFetchTool(fetch=fetcher).run({"url": "https://example.com/tests.py"})

    assert out == body, "plain text is returned verbatim, no sniff, no clip"


async def test_brave_results_read_as_title_url_lines():
    import json as json_mod

    payload = json_mod.dumps(
        {
            "web": {
                "results": [
                    {"title": "Alpha", "url": "https://a.example/"},
                    {"title": "Beta", "url": "https://b.example/"},
                ]
            }
        }
    )
    tool = WebSearchTool(key="k", get=lambda url, headers=None: payload)

    out = await tool.run({"query": "x"})

    assert out.splitlines() == ["Alpha — https://a.example/", "Beta — https://b.example/"]


async def test_lite_results_survive_and_dedupe():
    html = (
        '<a rel="nofollow" href="https://a.example/" class=\'result-link\'>Alpha</a>'
        '<a rel="nofollow" href="https://a.example/" class=\'result-link\'>Alpha again</a>'
        '<a rel="nofollow" href="https://b.example/" class=\'result-link\'>Beta</a>'
    )
    tool = WebSearchTool(get=lambda url, headers=None: html)

    out = await tool.run({"query": "x"})

    assert out.splitlines() == ["Alpha — https://a.example/", "Beta — https://b.example/"]


async def test_a_lite_bot_challenge_is_a_configuration_error():
    tool = WebSearchTool(get=lambda url, headers=None: "<div class=anomaly-modal>duck</div>")

    with pytest.raises(ValueError, match="Brave key"):
        await tool.run({"query": "x"})


async def test_the_plugin_toolset_carries_fetch_and_search():
    tools = {t.name for t in WebFetchPlugin().tools()}
    assert tools == {"web_fetch", "web_search"}


# --- the Brave key's three sources ----------------------------------------------


async def resolved_key(coco_home, section: dict, monkeypatch, env: str | None = None) -> str:
    """The key the plugin hands ``web_search`` for one section, through the
    real context: the credentials file is the fixture's config home's, and
    the legacy environment lever holds ``env`` -- unset when it is None."""
    if env is None:
        monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    else:
        monkeypatch.setenv("BRAVE_API_KEY", env)
    config = AppConfig(plugin_config={"WebFetchPlugin": dict(section)})
    ctx = real_ctx(WebFetchPlugin, config=config)
    plugin = WebFetchPlugin()
    with ctx.installing("WebFetchPlugin"):
        await plugin.setup(ctx)
    [search] = [tool for tool in plugin.tools() if isinstance(tool, WebSearchTool)]
    return search._key


async def test_the_named_credential_supplies_the_key(coco_home, monkeypatch):
    """``brave_secret`` is a credentials.yaml name: the plugin reads it
    through ``ctx.secret`` and hands the value to ``web_search``."""
    write_credentials(coco_home, brave="from-credentials")

    assert await resolved_key(coco_home, {"brave_secret": "brave"}, monkeypatch) == "from-credentials"


async def test_a_missing_credential_leaves_the_key_empty(coco_home, monkeypatch):
    """A name the credentials file does not carry is "not configured": the
    keyless backend takes over, as with no section at all."""
    write_credentials(coco_home, other="x")

    assert await resolved_key(coco_home, {"brave_secret": "brave"}, monkeypatch) == ""


@pytest.mark.parametrize(
    ("section", "env", "expected"),
    [
        ({"brave_key": "inline", "brave_secret": "brave"}, "from-env", "inline"),
        ({"brave_secret": "brave"}, "from-env", "from-credentials"),
        ({}, "from-env", "from-env"),
        ({"brave_key": ""}, "from-env", "from-env"),
        ({}, "", ""),
    ],
    ids=["inline-wins", "credential-over-env", "env-alone", "empty-inline-yields", "nothing"],
)
async def test_the_key_precedence_inline_then_credential_then_env(coco_home, monkeypatch, section, env, expected):
    """The inline key wins, then the named credential, then the legacy
    ``BRAVE_API_KEY`` environment variable; an inline key left empty is no
    key, so the next source still answers."""
    write_credentials(coco_home, brave="from-credentials")

    assert await resolved_key(coco_home, section, monkeypatch, env) == expected


async def test_non_http_urls_are_refused_before_any_fetch_or_render():
    """Only http(s) URLs with a host reach the fetcher or the renderer: a
    file:// URL would read a local file and a data: URL would return carried
    content, both of them under a tool that promises HTTP(S)."""
    calls: list[str] = []
    tool = WebFetchTool(
        fetch=lambda url: calls.append(url) or ARTICLE,
        render=lambda url: calls.append(url) or ARTICLE,
    )

    for url in ("file:///etc/passwd", "data:text/plain,secret"):
        for render in (False, True):
            with pytest.raises(ValueError, match="only http:// and https://"):
                await tool.run({"url": url, "render": render})

    assert calls == []


async def test_a_redirect_to_another_scheme_is_refused():
    """urllib's redirect handler refuses a Location outside HTTP(S)."""
    headers = http.client.HTTPMessage()
    headers["Location"] = "file:///etc/passwd"
    handler = web_module._HttpOnlyRedirects()

    with pytest.raises(ValueError, match="only http:// and https://"):
        handler.http_error_302(
            urllib.request.Request("https://example.com/"),
            io.BytesIO(),
            302,
            "Found",
            headers,
        )


async def test_the_fetch_presents_a_browser_reader(monkeypatch):
    """A reader's UA and language: the tool UA met DuckDuckGo's bot challenge
    and localized search pages, so the default request must not look like a
    crawler."""
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self):
            return b"ok"

    def open(request, timeout=None):
        seen["headers"] = request.headers
        return Response()

    monkeypatch.setattr(web_module._HTTP_OPENER, "open", open)

    assert web_module._http_get("https://example.com") == "ok"
    headers = seen["headers"]
    assert "Mozilla/5.0" in headers["User-agent"]
    assert headers["Accept-language"] == "en-US,en;q=0.9"


async def test_a_lite_challenge_falls_back_to_bing():
    """DuckDuckGo challenges datacenter addresses; the keyless path reads
    Bing's organic results instead of losing search entirely. Titles lose
    their tags and entities, and repeated addresses collapse."""
    challenge = "<div class=anomaly-modal>duck</div>"
    bing = (
        '<li class="b_algo"><h2><a href="https://a.example/?x=1&amp;y=2">'
        'Alpha &#183; <b>bold</b></a></h2></li>'
        '<li class="b_algo"><h2><a href="https://a.example/?x=1&amp;y=2">'
        'Again</a></h2></li>'
        '<li class="b_algo"><h2><a href="https://b.example/">Beta</a></h2></li>'
    )

    def get(url, headers=None):
        return challenge if "duckduckgo" in url else bing

    out = await WebSearchTool(get=get).run({"query": "x"})

    assert out.splitlines() == [
        "Alpha · bold — https://a.example/?x=1&y=2",
        "Beta — https://b.example/",
    ]
