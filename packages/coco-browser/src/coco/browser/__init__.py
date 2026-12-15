"""The browser plugin: a Chrome DevTools Protocol sandbox for verifying pages.

One ``browser`` tool with four actions: ``open`` loads a URL, ``eval`` runs an
expression against the live page, ``console`` drains the messages and uncaught
exceptions collected since the last call, and ``close`` tears everything down.
The point is verification -- reading a page's source proves what was written;
evaluating against the rendered DOM, computed styles and canvas pixels proves
what the browser actually did.

Playwright is the CDP client. The runtime runs on anyio's trio backend while
Playwright's async API speaks asyncio, so every Playwright object lives on a
private asyncio loop in a daemon thread; tool calls cross to it from a worker
thread and the agent's event loop is never blocked. A launched browser uses a
system Chromium when one is found and Playwright's bundled browser otherwise;
a positive ``port`` attaches to an existing localhost CDP endpoint instead.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from collections import deque
from contextlib import suppress
from collections.abc import Coroutine, Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any

import anyio
import msgspec
lazy from playwright.async_api import (
    Browser as Chromium,
    BrowserContext,
    ConsoleMessage,
    Error as PlaywrightError,
    Page,
    Playwright,
    async_playwright,
)

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.text import clip
from coco.api.tools import Tool, ToolPlugin

#: The actions the tool accepts, in the order its error names them.
_ACTIONS = ("open", "eval", "console", "close")

#: The executables an empty ``executable`` searches, in order.
_CHROMES = ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser")

#: The answer when no console entry is waiting.
_NO_MESSAGES = "(browser console: no messages)"

#: How many console entries the buffer keeps; the oldest fall off.
_MAX_CONSOLE = 200

#: The two guidance lines the plugin adds to the turn's system prompt.
_GUIDANCE = (
    "Use browser eval to verify a page against the live DOM, not just its source.",
    "Check browser console for uncaught errors, and sample canvas pixels twice to prove motion.",
)


class BrowserConfig(Section, frozen=True):
    """The ``browser`` section: which Chromium, how it runs, and how much is shown.

    ``executable`` is the browser binary (default ""): empty searches
    ``google-chrome-stable``, ``google-chrome``, ``chromium`` and
    ``chromium-browser`` on PATH, in that order, and falls back to Playwright's
    bundled Chromium. A configured path is used as written; a path that is not
    an executable file is a tool error naming it.

    ``headless`` runs the browser without a window (default true).

    ``port`` (at least 0; default 0) chooses between launching and attaching:
    ``0`` launches a private browser for the plugin's lifetime, and a positive
    port attaches to an existing CDP endpoint at ``http://127.0.0.1:<port>``
    instead of launching.

    ``timeout_seconds`` bounds each action (greater than 0; default 30).

    ``max_output_chars`` caps an eval result (at least 0; default 4000); ``0``
    keeps it whole.

    ``user_data_dir`` is the browser profile (default ""): empty uses
    Playwright's temporary profile, removed at teardown; a set path is opened as
    a persistent profile and is never deleted. It is ignored when ``port``
    attaches to an existing endpoint, which owns its own profile.
    """

    executable: str = ""
    headless: bool = True
    port: Annotated[int, msgspec.Meta(ge=0)] = 0
    timeout_seconds: Annotated[float, msgspec.Meta(gt=0)] = 30.0
    max_output_chars: Annotated[int, msgspec.Meta(ge=0)] = 4_000
    user_data_dir: str = ""


class _LoopThread:
    """A private asyncio loop on a daemon thread.

    Playwright's async API belongs to one asyncio loop, while the agent runs on
    anyio's trio backend; the loop is created here once and every Playwright
    object is used on it. ``run`` blocks the calling worker thread on one
    coroutine at a time -- the tool's lock already serialises calls.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="coco-browser", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coroutine: Coroutine[Any, Any, str]) -> str:
        """Run one coroutine on the private loop and hand back its result."""
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    def stop(self) -> None:
        """Stop the loop and join the thread; the loop is closed when it exits."""
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        if not self._thread.is_alive():
            self._loop.close()


def _serialize(value: object) -> str:
    """An evaluated value as text: a string stands as written, everything else
    is JSON. A value JSON cannot carry falls back to ``str``."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


class BrowserTool:
    """``browser``: open a page, evaluate against it, read its console, close it.

    The browser and its single page are created lazily on the first action and
    held for the plugin's lifetime; ``open`` navigates that page again instead
    of creating another. A closed page is replaced on the same browser. The
    console buffer is bounded and drained by each ``console`` call.
    """

    name = "browser"
    read_only = True
    description = (
        "Open a web page in a headless Chromium and verify it: evaluate "
        "JavaScript against the live DOM with action=eval (measure elements, "
        "read text, sample canvas pixels by calling getImageData twice to "
        "prove motion), read the page's console errors with action=console, "
        "navigate with action=open {url}, and release the browser with "
        "action=close. Use this to verify web pages and canvas animations "
        "instead of guessing from the source."
    )
    parameters: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(_ACTIONS),
                "description": "open a URL, eval an expression, read the console, or close",
            },
            "url": {
                "type": "string",
                "description": "the address to load, for action=open",
            },
            "expression": {
                "type": "string",
                "description": "JavaScript to evaluate against the page, for action=eval",
            },
            "await_promise": {
                "type": "boolean",
                "description": (
                    "accepted for compatibility; page.evaluate always awaits a "
                    "returned promise"
                ),
            },
        },
        "required": ["action"],
    }

    def __init__(self, config: BrowserConfig | None = None) -> None:
        self._cfg = config or BrowserConfig()
        self._lock = threading.Lock()
        self._loop_thread: _LoopThread | None = None
        self._console: deque[tuple[str, str]] = deque(maxlen=_MAX_CONSOLE)
        # The Playwright objects below are created and used on the private loop
        # only; the worker thread reaches them through ``_LoopThread.run``.
        self._playwright: Playwright | None = None
        self._browser: Chromium | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._owned_context = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        action = arguments.get("action")
        if not isinstance(action, str) or action not in _ACTIONS:
            raise ValueError(
                f"browser: action must be one of {', '.join(_ACTIONS)}; got {action!r}"
            )
        return await anyio.to_thread.run_sync(self._perform, action, dict(arguments))

    def shutdown(self) -> None:
        """Release the browser, if one is running; safe to call more than once."""
        with self._lock:
            self._close_locked()

    def _perform(self, action: str, arguments: Mapping[str, Any]) -> str:
        """The worker-thread side: serialise one call and cross to the loop."""
        with self._lock:
            if action == "close":
                return self._close_locked()
            if self._loop_thread is None:
                if action == "console":
                    return _NO_MESSAGES
                self._loop_thread = _LoopThread()
            return self._loop_thread.run(self._action(action, arguments))

    def _close_locked(self) -> str:
        """Close the page and the browser, then stop the private loop. A browser
        that is already gone is not an error: closing is idempotent."""
        loop = self._loop_thread
        if loop is None:
            return "(browser: not running)"
        self._loop_thread = None
        try:
            result = loop.run(self._shutdown())
        except Exception:
            result = "(browser: closed)"
        loop.stop()
        return result

    async def _action(self, action: str, arguments: Mapping[str, Any]) -> str:
        """One action under its deadline; Playwright failures become tool errors."""
        try:
            return await asyncio.wait_for(
                self._dispatch(action, arguments), timeout=self._cfg.timeout_seconds
            )
        except TimeoutError as exc:
            raise RuntimeError(
                f"browser: {action} timed out after {self._cfg.timeout_seconds:g}s"
            ) from exc
        except PlaywrightError as exc:
            raise RuntimeError(f"browser: {action} failed: {exc}") from exc

    async def _dispatch(self, action: str, arguments: Mapping[str, Any]) -> str:
        if action == "console":
            if self._page is None:
                return _NO_MESSAGES
            await asyncio.sleep(0)  # let queued console events land first
            return self._drain()
        await self._ensure()
        page = self._page
        assert page is not None, "ensure leaves a live page"
        if action == "open":
            return await self._open(page, arguments)
        if action == "eval":
            return await self._eval(page, arguments)
        raise ValueError(f"browser: action {action!r} is not callable")

    async def _ensure(self) -> None:
        """Launch or attach on first use; replace a page the site closed."""
        if self._page is not None and not self._page.is_closed():
            return
        self._page = None
        context = self._context
        if context is not None:
            page = await context.new_page()
            self._page = page
            self._wire(page)
            return
        if self._playwright is None:
            self._playwright = await async_playwright().start()
        try:
            if self._cfg.port:
                page = await self._attach(self._cfg.port)
            elif self._cfg.user_data_dir:
                page = await self._launch_persistent()
            else:
                page = await self._launch()
            self._page = page
            self._wire(page)
        except BaseException:
            await self._shutdown()
            raise

    async def _attach(self, port: int) -> Page:
        """Connect to an existing localhost CDP endpoint and open a new page."""
        assert self._playwright is not None
        endpoint = f"http://127.0.0.1:{port}"
        try:
            self._browser = await self._playwright.chromium.connect_over_cdp(
                endpoint, timeout=self._timeout_ms
            )
        except PlaywrightError as exc:
            raise RuntimeError(
                f"browser: cannot attach to CDP endpoint {endpoint}: {exc}"
            ) from exc
        contexts = self._browser.contexts
        if contexts:
            self._context = contexts[0]
            self._owned_context = False
        else:
            # A context this plugin created in someone else's Chrome: close it
            # on teardown, but never close the browser itself (see _shutdown).
            self._context = await self._browser.new_context()
            self._owned_context = True
        return await self._context.new_page()

    async def _launch(self) -> Page:
        """Launch a private browser with Playwright's temporary profile."""
        assert self._playwright is not None
        path = self._executable()
        try:
            self._browser = await self._playwright.chromium.launch(
                executable_path=path, headless=self._cfg.headless, timeout=self._timeout_ms
            )
        except PlaywrightError as exc:
            raise self._cannot_launch(path, exc) from exc
        self._context = await self._browser.new_context()
        self._owned_context = True
        return await self._context.new_page()

    async def _launch_persistent(self) -> Page:
        """Launch against a configured profile, which teardown never deletes."""
        assert self._playwright is not None
        path = self._executable()
        profile = Path(self._cfg.user_data_dir).expanduser()
        try:
            profile.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"browser: cannot create user_data_dir {profile}: {exc}"
            ) from exc
        try:
            self._context = await self._playwright.chromium.launch_persistent_context(
                str(profile),
                executable_path=path,
                headless=self._cfg.headless,
                timeout=self._timeout_ms,
            )
        except PlaywrightError as exc:
            raise self._cannot_launch(path, exc) from exc
        self._browser = self._context.browser
        self._owned_context = True
        pages = self._context.pages
        return pages[0] if pages else await self._context.new_page()

    def _executable(self) -> str | None:
        """The browser binary: the configured path as written, or the first
        PATH match; ``None`` lets Playwright use its bundled Chromium."""
        if self._cfg.executable:
            path = Path(self._cfg.executable)
            if not path.is_file() or not os.access(path, os.X_OK):
                raise RuntimeError(
                    f"browser: executable {self._cfg.executable!r} is not an executable file"
                )
            return self._cfg.executable
        for name in _CHROMES:
            found = shutil.which(name)
            if found is not None:
                return found
        return None

    def _cannot_launch(self, path: str | None, error: PlaywrightError) -> RuntimeError:
        """The failure to raise when the browser cannot start; an empty search
        names the candidates and the bundled-browser remedy."""
        if path is None:
            return RuntimeError(
                "browser: no Chrome executable found -- looked for "
                f"{', '.join(_CHROMES)} on PATH and Playwright's bundled Chromium "
                "is unavailable; set browser.executable or run 'playwright install chromium'"
            )
        return RuntimeError(f"browser: cannot launch {path}: {error}")

    def _wire(self, page: Page) -> None:
        """Collect console messages and uncaught exceptions from ``page``."""
        page.on("console", self._on_console)
        page.on("pageerror", self._on_pageerror)

    def _on_console(self, message: ConsoleMessage) -> None:
        self._console.append((message.type, message.text or "(empty)"))

    def _on_pageerror(self, error: BaseException) -> None:
        self._console.append(("error", str(error) or repr(error)))

    def _drain(self) -> str:
        """The buffered entries as ``[level] text`` lines, then clear them."""
        if not self._console:
            return _NO_MESSAGES
        lines = [f"[{level}] {text}" for level, text in self._console]
        self._console.clear()
        return "\n".join(lines)

    async def _open(self, page: Page, arguments: Mapping[str, Any]) -> str:
        url = arguments.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError("browser open: 'url' must be a non-empty string")
        try:
            await page.goto(url, wait_until="load", timeout=self._timeout_ms)
        except PlaywrightError as exc:
            raise RuntimeError(f"browser: cannot open {url}: {exc}") from exc
        return f"url: {page.url}\ntitle: {await page.title()}"

    async def _eval(self, page: Page, arguments: Mapping[str, Any]) -> str:
        expression = arguments.get("expression")
        if not isinstance(expression, str) or not expression:
            raise ValueError("browser eval: 'expression' must be a non-empty string")
        text = _serialize(await page.evaluate(expression))
        return clip(text, self._cfg.max_output_chars) if self._cfg.max_output_chars else text

    async def _shutdown(self) -> str:
        """Close the page, context and browser and stop Playwright; errors from
        a browser that is already gone are ignored, so closing is idempotent."""
        page, context = self._page, self._context
        browser, playwright = self._browser, self._playwright
        owned_context = self._owned_context
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None
        self._owned_context = False
        self._console.clear()
        if page is not None and not page.is_closed():
            with suppress(PlaywrightError):
                await page.close()
        if context is not None and owned_context:
            with suppress(PlaywrightError):
                await context.close()
        if browser is not None:
            # Owned: terminates it. Attached: disconnects, leaving Chrome running.
            with suppress(PlaywrightError):
                await browser.close()
        if playwright is not None:
            with suppress(PlaywrightError):
                await playwright.stop()
        return "(browser: closed)"

    @property
    def _timeout_ms(self) -> float:
        """The per-action deadline in the milliseconds Playwright expects."""
        return self._cfg.timeout_seconds * 1000.0


class Browser(ToolPlugin):
    """Provides the ``browser`` tool through the tools extension point.

    Its ``browser`` config section is ``BrowserConfig``, whose docstring says
    what each field does. The tool launches its browser lazily; teardown closes
    whatever is running.
    """

    config_spec = BrowserConfig

    def __init__(self) -> None:
        self._tool: BrowserTool | None = None

    async def setup(self, ctx: Context) -> None:
        """Register the extension points and this module's implementations."""
        await super().setup(ctx)
        self._tool = BrowserTool(ctx.config(BrowserConfig))

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        return () if self._tool is None else (self._tool,)

    @hookimpl
    def tool_guidance(self) -> Iterable[str]:
        return _GUIDANCE

    async def teardown(self) -> None:
        if self._tool is not None:
            await anyio.to_thread.run_sync(self._tool.shutdown)
