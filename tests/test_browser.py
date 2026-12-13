"""The browser tool: its plugin surface, and live-Chrome verification.

The surface tests need no browser. The integration tests drive the system
Chrome through a file:// page -- no network -- and are skipped where no Chrome
is installed. Every page and profile lives under ``tmp_path``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.browser import Browser, BrowserConfig, BrowserTool

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")

#: The Chrome the integration tests will drive, or ``None`` to skip them.
CHROME = shutil.which("google-chrome-stable") or shutil.which("chromium")

needs_chrome = pytest.mark.skipif(
    CHROME is None,
    reason="needs google-chrome-stable or chromium on PATH",
)

CANVAS_PAGE = """<!doctype html>
<html>
<head><title>Canvas Verify</title></head>
<body>
<canvas id="c" width="8" height="8"></canvas>
<script>
const ctx = document.getElementById("c").getContext("2d", {willReadFrequently: true});
let n = 0;
function paint() {
  n = (n + 17) % 256;
  ctx.fillStyle = "rgb(" + n + ", 0, 0)";
  ctx.fillRect(0, 0, 8, 8);
  requestAnimationFrame(paint);
}
paint();
</script>
</body>
</html>
"""

PIXEL = (
    "Array.from(document.getElementById('c').getContext('2d')"
    ".getImageData(0, 0, 1, 1).data)"
)


def live_tool(tmp_path: Path) -> BrowserTool:
    """A tool over the system Chrome with a profile under the test's tmp_path."""
    return BrowserTool(
        BrowserConfig(
            executable=CHROME or "",
            user_data_dir=str(tmp_path / "profile"),
            timeout_seconds=30.0,
        )
    )


async def close(tool: BrowserTool) -> None:
    """Release the browser whatever the assertion did."""
    await tool.run({"action": "close"})


# --- the plugin surface -------------------------------------------------------


async def test_the_plugin_contributes_one_read_only_browser_tool():
    """Setup registers the tools and guidance specs, and the plugin answers
    with one read-only tool named ``browser`` plus two guidance lines."""
    async with assembly(plan_of(Browser), config=AppConfig()) as (ctx, asm):
        await asm.setup_all()

        tools = {
            tool.name: tool
            for batch in ctx.hook.tools(session=SESSION, spec=SPEC)
            for tool in batch
        }
        guidance = [
            line
            for batch in ctx.hook.tool_guidance(session=SESSION, spec=SPEC)
            for line in batch
        ]

    assert set(tools) == {"browser"}
    assert tools["browser"].read_only is True
    assert set(tools["browser"].parameters["properties"]) == {
        "action",
        "url",
        "expression",
        "await_promise",
    }
    assert len(guidance) == 2
    assert "eval" in guidance[0]
    assert "console" in guidance[1]


async def test_an_unknown_action_is_refused_before_any_browser_starts():
    """The action is checked on the caller's side of the worker crossing, so a
    typo answers immediately instead of launching Chrome."""
    with pytest.raises(ValueError, match="action must be one of"):
        await BrowserTool().run({"action": "explode"})


# --- a live page --------------------------------------------------------------


@needs_chrome
async def test_open_eval_and_console_verify_a_rendered_page(tmp_path: Path):
    """The page loads with its title and final URL; eval reads the DOM; two
    pixel samples 300 ms apart differ, proving the canvas animates; and the
    page raised nothing on the console."""
    page = tmp_path / "canvas.html"
    page.write_text(CANVAS_PAGE, encoding="utf-8")
    tool = live_tool(tmp_path)
    try:
        opened = await tool.run({"action": "open", "url": page.as_uri()})
        assert "Canvas Verify" in opened
        assert "canvas.html" in opened

        title = await tool.run({"action": "eval", "expression": "document.title"})
        assert title == "Canvas Verify"

        first = await tool.run({"action": "eval", "expression": PIXEL})
        await anyio.sleep(0.3)
        second = await tool.run({"action": "eval", "expression": PIXEL})

        pixels = json.loads(first)
        assert isinstance(pixels, list) and len(pixels) == 4
        assert json.loads(second) != pixels, "the canvas is still painting"

        console = await tool.run({"action": "console"})
        assert "no messages" in console
    finally:
        await close(tool)


@needs_chrome
async def test_an_uncaught_error_reaches_the_console_action(tmp_path: Path):
    """A page that throws during load yields a console entry naming the error."""
    page = tmp_path / "boom.html"
    page.write_text(
        "<!doctype html><title>Boom</title><script>throw new Error('boom')</script>",
        encoding="utf-8",
    )
    tool = live_tool(tmp_path)
    try:
        await tool.run({"action": "open", "url": page.as_uri()})
        console = await tool.run({"action": "console"})
    finally:
        await close(tool)

    assert "boom" in console
    assert "[error]" in console


@needs_chrome
async def test_close_is_idempotent(tmp_path: Path):
    """The first close releases the browser; a second close is a no-op answer,
    not an error."""
    page = tmp_path / "blank.html"
    page.write_text("<!doctype html><title>Blank</title>", encoding="utf-8")
    tool = live_tool(tmp_path)
    await tool.run({"action": "open", "url": page.as_uri()})

    first = await tool.run({"action": "close"})
    second = await tool.run({"action": "close"})

    assert "closed" in first
    assert "not running" in second
