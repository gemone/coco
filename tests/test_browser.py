"""The browser tool: its plugin surface, and live-Chrome verification.

The surface tests need no browser. The integration tests drive the system
Chrome through a loopback HTTP page -- no network -- and are skipped where no Chrome
is installed. Every page and profile lives under ``tmp_path``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anyio
import pytest
import coco.browser as browser_mod
from coco.api.config import AppConfig
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.browser import Browser, BrowserConfig, BrowserTool

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")


def _detect_chrome() -> str | None:
    """The browser the integration tests drive, or ``None`` to skip them."""
    try:
        return BrowserTool()._executable()
    except RuntimeError:
        return None


#: The Chrome the integration tests will drive, or ``None`` to skip them.
CHROME = _detect_chrome()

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


@pytest.fixture
def serve(tmp_path: Path):
    """Serve ``tmp_path`` over a loopback HTTP server: ``open`` only takes
    http(s) URLs, so the live page reaches the browser over HTTP like any
    real page would."""
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    )
    # Chrome asks for /favicon.ico over HTTP; a missing one lands as a console
    # error and would mask the "page raised nothing" assertion.
    (tmp_path / "favicon.ico").write_bytes(b"")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield lambda name: f"http://127.0.0.1:{server.server_address[1]}/{name}"
    finally:
        server.shutdown()
        server.server_close()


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
            for batch in ctx.hook.tool_guidance(
                session=SESSION, spec=SPEC, tools=frozenset({"browser"})
            )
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


async def test_the_plugin_gives_no_guidance_when_the_browser_tool_is_excluded():
    """The effective toolset has no ``browser``, so the guidance naming it is
    left out."""
    async with assembly(plan_of(Browser), config=AppConfig()) as (ctx, asm):
        await asm.setup_all()

        guidance = [
            line
            for batch in ctx.hook.tool_guidance(
                session=SESSION, spec=SPEC, tools=frozenset()
            )
            for line in batch
        ]

    assert guidance == []


async def test_an_unknown_action_is_refused_before_any_browser_starts():
    """The action is checked on the caller's side of the worker crossing, so a
    typo answers immediately instead of launching Chrome."""
    with pytest.raises(ValueError, match="action must be one of"):
        await BrowserTool().run({"action": "explode"})


async def test_open_refuses_non_http_urls_before_any_browser_starts():
    """``file://``, ``data:`` and other local schemes render local documents
    in the read-only browser, so ``open`` refuses them on the caller's side
    before a browser launches -- the same restriction ``web_fetch`` carries."""
    tool = BrowserTool()
    for url in (
        "file:///etc/passwd",
        "data:text/html,<p>data page</p>",
        "chrome://settings",
        "/etc/passwd",
    ):
        with pytest.raises(ValueError, match="only http"):
            await tool.run({"action": "open", "url": url})
    assert tool._loop_thread is None, "no browser may launch for a refused URL"


# --- browser discovery --------------------------------------------------------


def test_coco_browser_env_overrides_platform_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A set COCO_BROWSER names the browser and bypasses the platform search."""
    fake = tmp_path / "my-chrome"
    fake.write_text("", encoding="utf-8")
    if sys.platform != "win32":
        fake.chmod(0o755)
    monkeypatch.setenv("COCO_BROWSER", str(fake))

    def fail(name: str) -> str:
        raise AssertionError(f"platform search must not run for {name}")

    monkeypatch.setattr(browser_mod.shutil, "which", fail)

    assert BrowserTool()._executable() == str(fake)


def test_coco_browser_env_resolves_a_bare_name_on_path(monkeypatch: pytest.MonkeyPatch):
    """A bare COCO_BROWSER value is looked up on PATH like a program name."""
    monkeypatch.setenv("COCO_BROWSER", "coco-test-chrome")

    def fake_which(name: str) -> str | None:
        return "/opt/coco-test-chrome" if name == "coco-test-chrome" else None

    monkeypatch.setattr(browser_mod.shutil, "which", fake_which)

    assert BrowserTool()._executable() == "/opt/coco-test-chrome"


def test_coco_browser_env_missing_file_is_a_tool_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An explicit env override that is not an executable file fails loudly."""
    monkeypatch.setenv("COCO_BROWSER", str(tmp_path / "missing-chrome"))

    with pytest.raises(RuntimeError, match=r"COCO_BROWSER .* is not an executable file"):
        BrowserTool()._executable()


def test_configured_executable_wins_over_coco_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Explicit configuration takes precedence over the environment override."""
    configured = tmp_path / "configured"
    override = tmp_path / "override"
    for path in (configured, override):
        path.write_text("", encoding="utf-8")
        if sys.platform != "win32":
            path.chmod(0o755)
    monkeypatch.setenv("COCO_BROWSER", str(override))

    tool = BrowserTool(BrowserConfig(executable=str(configured)))

    assert tool._executable() == str(configured)


def test_linux_candidates_follow_the_documented_path_order(monkeypatch: pytest.MonkeyPatch):
    """Linux searches the four PATH names in order and stops at the first match."""
    monkeypatch.setattr(browser_mod.sys, "platform", "linux")
    monkeypatch.delenv("COCO_BROWSER", raising=False)
    seen: list[str] = []

    def fake_which(name: str) -> str | None:
        seen.append(name)
        return "/usr/bin/chromium" if name == "chromium" else None

    monkeypatch.setattr(browser_mod.shutil, "which", fake_which)

    assert BrowserTool()._executable() == "/usr/bin/chromium"
    assert seen == ["google-chrome-stable", "google-chrome", "chromium"]


def test_macos_candidates_are_the_application_binaries_in_order(monkeypatch: pytest.MonkeyPatch):
    """macOS checks the Chrome and Chromium application binaries in order."""
    monkeypatch.setattr(browser_mod.sys, "platform", "darwin")
    monkeypatch.delenv("COCO_BROWSER", raising=False)
    checked: list[str] = []

    def fake_is_executable(path: Path) -> bool:
        text = str(path).replace("\\", "/")
        checked.append(text)
        return text == browser_mod._MAC_CHROMES[1]

    def fail_which(name: str) -> str:
        raise AssertionError(f"macOS must not search PATH for {name}")

    monkeypatch.setattr(browser_mod, "_is_executable_file", fake_is_executable)
    monkeypatch.setattr(browser_mod.shutil, "which", fail_which)

    assert BrowserTool()._executable() == browser_mod._MAC_CHROMES[1]
    assert checked == list(browser_mod._MAC_CHROMES)


def test_windows_searches_exe_names_and_program_files_without_posix_x_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Windows checks chrome.exe then msedge.exe on PATH, then the common
    Program Files and LocalAppData installs. Existence alone counts: a file
    without a POSIX execute bit is accepted and os.access is never consulted."""
    monkeypatch.setattr(browser_mod.sys, "platform", "win32")
    monkeypatch.delenv("COCO_BROWSER", raising=False)
    program_files = tmp_path / "Program Files"
    monkeypatch.setenv("ProgramFiles", str(program_files))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Program Files (x86)"))
    monkeypatch.setenv("LocalAppData", str(tmp_path / "LocalAppData"))
    chrome = program_files / "Google" / "Chrome" / "Application" / "chrome.exe"
    chrome.parent.mkdir(parents=True)
    chrome.write_text("", encoding="utf-8")

    seen: list[str] = []

    def fake_which(name: str) -> None:
        seen.append(name)

    def fail_access(*args: object, **kwargs: object) -> bool:
        raise AssertionError("Windows must not call os.access")

    monkeypatch.setattr(browser_mod.shutil, "which", fake_which)
    monkeypatch.setattr(browser_mod.os, "access", fail_access)

    assert BrowserTool()._executable() == str(chrome)
    assert seen == ["chrome.exe", "msedge.exe"]


# --- a live page --------------------------------------------------------------


@needs_chrome
async def test_open_eval_and_console_verify_a_rendered_page(tmp_path: Path, serve):
    """The page loads with its title and final URL; eval reads the DOM; two
    pixel samples 300 ms apart differ, proving the canvas animates; and the
    page raised nothing on the console."""
    page = tmp_path / "canvas.html"
    page.write_text(CANVAS_PAGE, encoding="utf-8")
    tool = live_tool(tmp_path)
    try:
        opened = await tool.run({"action": "open", "url": serve(page.name)})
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
async def test_an_uncaught_error_reaches_the_console_action(tmp_path: Path, serve):
    """A page that throws during load yields a console entry naming the error."""
    page = tmp_path / "boom.html"
    page.write_text(
        "<!doctype html><title>Boom</title><script>throw new Error('boom')</script>",
        encoding="utf-8",
    )
    tool = live_tool(tmp_path)
    try:
        await tool.run({"action": "open", "url": serve(page.name)})
        console = await tool.run({"action": "console"})
    finally:
        await close(tool)

    assert "boom" in console
    assert "[error]" in console


@needs_chrome
async def test_a_dead_browser_is_relaunched_without_an_explicit_close(tmp_path: Path, serve):
    """A browser process that dies (crash, OOM kill) is relaunched on the
    next action instead of failing every call until an explicit close."""
    page = tmp_path / "blank.html"
    page.write_text("<!doctype html><title>Blank</title>", encoding="utf-8")
    tool = live_tool(tmp_path)
    try:
        await tool.run({"action": "open", "url": serve(page.name)})
        # Kill the browser behind the tool's back, the way a crash would.
        loop, browser = tool._loop_thread, tool._browser
        assert loop is not None and browser is not None

        async def kill() -> str:
            await browser.close()
            return "(browser: killed)"

        loop.run(kill())
        reopened = await tool.run({"action": "open", "url": serve(page.name)})
        assert "blank.html" in reopened
        title = await tool.run({"action": "eval", "expression": "document.title"})
        assert title == "Blank"
    finally:
        await close(tool)


@needs_chrome
async def test_close_is_idempotent(tmp_path: Path, serve):
    """The first close releases the browser; a second close is a no-op answer,
    not an error."""
    page = tmp_path / "blank.html"
    page.write_text("<!doctype html><title>Blank</title>", encoding="utf-8")
    tool = live_tool(tmp_path)
    await tool.run({"action": "open", "url": serve(page.name)})

    first = await tool.run({"action": "close"})
    second = await tool.run({"action": "close"})

    assert "closed" in first
    assert "not running" in second


def test_close_is_bounded_when_the_shutdown_wedges(monkeypatch: pytest.MonkeyPatch):
    """A wedged shutdown must not hang close or teardown: the close returns
    within its deadline instead of blocking the tool lock forever."""
    tool = BrowserTool(BrowserConfig(timeout_seconds=0.5))
    tool._loop_thread = browser_mod._LoopThread()

    async def wedged() -> str:
        await asyncio.sleep(30)
        return "(browser: closed)"

    monkeypatch.setattr(tool, "_shutdown", wedged)
    tool._loop_thread = browser_mod._LoopThread()
    started = time.monotonic()
    assert tool._perform("close", {}) == "(browser: closed)"
    assert tool._loop_thread is None
    # Teardown rides the same bounded path.
    tool._loop_thread = browser_mod._LoopThread()
    tool.shutdown()
    assert tool._loop_thread is None
    assert time.monotonic() - started < 10
