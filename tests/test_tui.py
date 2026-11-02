"""The textual front: widget wiring, the input seam, the approval modal.

textual's pilot runs the app on the test's own asyncio loop, and
``call_from_thread`` refuses a same-thread call -- so these tests drive the
plain-method half of the seam directly (``show_*``, ``ask_approval``, key
handlers). The thread crossing itself lives in ``ChatUI`` and ``Bridge``,
covered by their own tests.
"""

from collections.abc import Callable, Mapping
from typing import cast

import pytest
from coco.agent.bridge import Bridge
from coco.agent.tui import ChatApp, ChatUI
from coco.api.models import Event, EventKind
from textual.widgets import Input, RichLog, Static

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    """textual runs on asyncio; the pilot needs the same backend."""
    return "asyncio"


def queued(bridge: Bridge) -> list[tuple[str, object]]:
    """A snapshot of the bridge's queue -- the trio side sees it via receive."""
    return list(bridge._pending)


async def test_compose_mounts_the_transcript_and_prompt():
    """The screen is the two surfaces that matter: a log to render into, an
    input to type at."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        assert app.query_one(RichLog) is not None
        assert app.query_one(Input) is not None


async def test_a_submitted_line_crosses_the_bridge_and_clears_the_input():
    """Typing then enter hands the drive one raw line; the prompt empties."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        assert queued(bridge) == [("line", "hi")]
        assert app.query_one(Input).value == ""


async def test_a_submitted_line_echoes_into_the_transcript():
    """The prompt clears on submit, so the front renders the question itself;
    slash commands stay out -- the drive answers them with notices."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        assert any("you" in line.text and "hi" in line.text for line in app.query_one(RichLog).lines)
        await pilot.press(*"/tools")
        await pilot.press("enter")
        # the banner legitimately names /tools; the echo (a "you" line) must not exist
        assert not any("you" in line.text and "/tools" in line.text for line in app.query_one(RichLog).lines)


async def test_show_methods_append_to_the_transcript():
    """Every render entry point lands a line in the log."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        log = app.query_one(RichLog)
        before = len(log.lines)
        app.show_user("hello")
        app.show_assistant("echo: hello")
        app.show_tool({"tool": "t", "args": '{"a": 1}'})
        app.show_tool({"tool": "t", "result": "ok"})
        app.show_notice("model -> echo")
        assert len(log.lines) > before


async def test_ctrl_c_queues_a_cancel():
    """The cancel binding reaches the drive's watcher through the bridge."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        assert ("cancel", None) in queued(bridge)


async def test_ctrl_d_closes_the_bridge_and_exits_cleanly():
    """ctrl+d is the polite exit: the bridge closes, the app leaves."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+d")
    assert bridge.closed()


async def test_the_approval_modal_answers_through_the_bridge():
    """An ask pushes the modal; y answers True, escape answers False. While the
    modal holds the floor the status waits; the answer flips it back."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.ask_approval('t {"x": 1}')
        await pilot.pause()
        assert app.query_one("#status", Static).content == "waiting for approval…"
        await pilot.press("y")
        assert ("answer", True) in queued(bridge)
        assert app.query_one("#status", Static).content == "thinking…"

        app.ask_approval('t {"x": 1}')
        await pilot.pause()
        await pilot.press("escape")
        assert ("answer", False) in queued(bridge)


async def test_the_session_opens_with_the_banner_and_a_ready_status():
    """Mount writes the app's own key cheatsheet and parks the status at ready."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        assert any("coco chat" in line.text for line in app.query_one(RichLog).lines)
        assert app.query_one("#status", Static).content == "ready"


async def test_status_tracks_the_turns_flow():
    """The status pairs the trio side will emit: thinking on open, running per
    tool, thinking between tools, ready on the reply."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        status = app.query_one("#status", Static)
        app.show_status("thinking…")
        assert status.content == "thinking…"
        app.show_tool({"tool": "t", "args": "{}"})
        app.show_status("running t…")
        assert status.content == "running t…"
        app.show_tool({"tool": "t", "result": "ok"})
        app.show_status("thinking…")
        assert status.content == "thinking…"
        app.show_assistant("echo: hi")
        app.show_status("ready")
        assert status.content == "ready"


class RecordingApp:
    """A ChatApp stand-in: records every method call ``_to_app`` would cross."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def call_from_thread(self, fn: Callable[..., object], *args: object) -> None:
        self.calls.append((getattr(fn, "__name__", "?"), args))

    def show_status(self, text: str) -> None: ...

    def show_tool(self, detail: Mapping[str, str]) -> None: ...

    def show_assistant(self, text: str) -> None: ...


async def test_render_drives_the_tui_sequence():
    """``ChatUI._render`` emits the exact show_* sequence the TUI paints -- one
    status per event, the tool lines, the reply."""
    ui = ChatUI()
    app = RecordingApp()
    ui._app = cast(ChatApp, app)

    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": '{"a": 1}'}))
    await ui._render(Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "t", "result": "ok"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))

    assert app.calls == [
        ("show_status", ("thinking…",)),
        ("show_tool", ({"tool": "t", "args": '{"a": 1}'},)),
        ("show_status", ("running t…",)),
        ("show_tool", ({"tool": "t", "result": "ok"},)),
        ("show_status", ("thinking…",)),
        ("show_assistant", ("echo: hi",)),
        ("show_status", ("ready",)),
    ]


async def test_history_walks_submitted_lines():
    """ctrl+p steps back through the ring (newest first), ctrl+n steps forward,
    and the bottom restores the draft the walk displaced."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        inp = app.query_one(Input)
        await pilot.press(*"one")
        await pilot.press("enter")
        await pilot.press(*"two")
        await pilot.press("enter")
        await pilot.press("ctrl+p")
        assert inp.value == "two"
        await pilot.press("ctrl+p")
        assert inp.value == "one"
        await pilot.press("ctrl+n")
        assert inp.value == "two"
        await pilot.press("ctrl+n")
        assert inp.value == ""


async def test_adjacent_duplicate_submits_ring_once():
    """A submit equal to the newest entry is not stored again: two ctrl+p from
    the bottom step onto two, then one."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        inp = app.query_one(Input)
        await pilot.press(*"one")
        await pilot.press("enter")
        for _ in range(2):
            await pilot.press(*"two")
            await pilot.press("enter")
        await pilot.press("ctrl+p")
        assert inp.value == "two"
        await pilot.press("ctrl+p")
        assert inp.value == "one"


async def test_transcript_layering_separates_speakers():
    """A blank fence opens each user turn; the reply closes with one; tool
    results indent under their marker."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        log = app.query_one(RichLog)
        base = len(log.lines)
        app.show_user("hello")
        app.show_tool({"tool": "t", "args": '{"a": 1}'})
        app.show_tool({"tool": "t", "result": "ok"})
        app.show_assistant("echo: hello")
        texts = [line.text.rstrip() for line in log.lines]
        assert len(texts) == base + 6
        assert texts[base] == ""
        assert texts[base + 1] == "you  hello"
        assert texts[base + 2] == '● t {"a": 1}'
        assert texts[base + 3] == "│ ok"
        assert texts[base + 4] == "echo: hello"
        assert texts[base + 5] == ""
