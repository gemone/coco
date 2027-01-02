"""The web fetch tool: conversion, fallback, and the render error.

The fetcher is injected, so no test touches the network; trafilatura runs for
real on hand-written HTML.
"""

import http.client
import io
import sys
import threading
import time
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


def _serve(monkeypatch, body: bytes, reader=None):
    """Point ``_HTTP_OPENER.open`` at an in-memory response of ``body``.

    ``reader(stream, amt)`` overrides each ``read`` when the test needs a
    trickle or a counter; the returned map records how many bytes left the
    stream so a cap can prove the rest was not consumed.
    """
    stream = io.BytesIO(body)
    seen = {"bytes_read": 0, "reads": 0, "stream": stream}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, amt=None):
            seen["reads"] += 1
            chunk = reader(stream, amt) if reader else stream.read(amt)
            seen["bytes_read"] += len(chunk)
            return chunk

    monkeypatch.setattr(
        web_module._HTTP_OPENER, "open", lambda request, timeout=None: Response()
    )
    return seen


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


async def test_the_rendered_body_is_capped_like_the_http_body(monkeypatch):
    """page.content() has no size bound of its own: the render path applies
    the same cap as the HTTP path, so a huge DOM cannot materialize whole
    before extraction runs."""
    monkeypatch.setattr(web_module, "_MAX_RESPONSE_BYTES", 8)
    renderer = lambda url: "HEAD" + "z" * 100

    out = await WebFetchTool(render=renderer).run(
        {"url": "https://example.com/big", "render": True}
    )

    assert f"(truncated at {web_module._MAX_RESPONSE_BYTES} bytes)" in out
    assert "z" * 100 not in out, "the body past the cap must not survive"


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
        def __init__(self):
            self._buf = io.BytesIO(b"ok")

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, amt=None):
            return self._buf.read(amt)

    def open(request, timeout=None):
        seen["headers"] = request.headers
        return Response()

    monkeypatch.setattr(web_module._HTTP_OPENER, "open", open)

    assert web_module._http_get("https://example.com") == "ok"
    headers = seen["headers"]
    assert "Mozilla/5.0" in headers["User-agent"]
    assert headers["Accept-language"] == "en-US,en;q=0.9"


async def test_a_response_over_the_cap_is_truncated_and_the_rest_is_not_read(monkeypatch):
    """A body larger than the cap is not buffered whole: reading stops at
    the cap, the rest of the stream is left unread, and the text names the
    truncation so a caller can tell a short page from a clipped one."""
    monkeypatch.setattr(web_module, "_MAX_RESPONSE_BYTES", 8)
    body = b"hello world and more"
    seen = _serve(monkeypatch, body)

    out = web_module._http_get("https://example.com/big")

    assert seen["bytes_read"] == 8, "the rest of the stream must not be read"
    assert body[seen["bytes_read"] :] == b"rld and more"
    assert out.startswith("hello wo")
    assert f"(truncated at {web_module._MAX_RESPONSE_BYTES} bytes)" in out
    assert "and more" not in out


async def test_a_response_under_the_cap_comes_back_unchanged(monkeypatch):
    """JSON and other short bodies -- the shape ``web_search`` parses --
    come back verbatim: the cap must not append a notice or clip a byte."""
    payload = '{"web":{"results":[{"title":"A","url":"https://a.example/"}]}}'
    _serve(monkeypatch, payload.encode("utf-8"))

    assert web_module._http_get("https://example.com/search") == payload


async def test_a_trickling_stream_stops_at_the_deadline(monkeypatch):
    """A server that never idles still cannot hold the GET open: a small
    patched deadline ends the read instead of looping until the body cap."""
    monkeypatch.setattr(web_module, "_HTTP_TOTAL_TIMEOUT_S", 0.05)
    monkeypatch.setattr(web_module, "_MAX_RESPONSE_BYTES", 1_000_000)

    reads = {"n": 0}

    def trickle(stream, amt):
        reads["n"] += 1
        assert reads["n"] < 20, "the deadline should have stopped the loop"
        time.sleep(0.02)
        n = 8 if amt is None else min(amt, 8)
        return stream.read(n)

    _serve(monkeypatch, b"x" * 10_000, reader=trickle)

    with pytest.raises(ValueError, match="timed out"):
        web_module._http_get("https://example.com/slow")


async def test_a_utf8_character_split_at_the_cap_decodes_safely(monkeypatch):
    """Cutting inside a multi-byte UTF-8 sequence must not raise: the
    incomplete bytes decode with replacement and the truncation notice
    still follows."""
    monkeypatch.setattr(web_module, "_MAX_RESPONSE_BYTES", 3)
    # "ab" + EURO SIGN (e2 82 ac) + "cd" -- cap 3 splits the euro.
    _serve(monkeypatch, b"ab\xe2\x82\xaccd")

    out = web_module._http_get("https://example.com/utf8")

    assert isinstance(out, str)
    assert out.startswith("ab")
    assert "€" not in out
    assert f"(truncated at {web_module._MAX_RESPONSE_BYTES} bytes)" in out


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
