"""The web fetch tool: conversion, fallback, and the render error.

The fetcher is injected, so no test touches the network; trafilatura runs for
real on hand-written HTML.
"""

import pytest
from coco.tools.web import WebFetchPlugin, WebFetchTool, WebSearchTool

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

    assert "# Heading One" in out
    assert "- alpha" in out or "* alpha" in out, "lists render as Markdown"
    assert "<h1>" not in out, "raw tags do not survive"


async def test_a_shell_page_takes_the_fallback_with_the_render_pointer():
    shell = "<html><body><div id=root></div><script>var x = 1;</script></body></html>"
    fetcher = lambda url: shell

    out = await WebFetchTool(fetch=fetcher).run({"url": "https://example.com/shell"})

    assert out.startswith("(web_fetch: no main content extracted")
    assert "render=true" in out
    assert "<script>" in out, "the raw head keeps the shell's shape"


async def test_render_true_without_the_extra_names_the_two_commands():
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
