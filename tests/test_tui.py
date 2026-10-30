"""The textual front: widget wiring, the input seam, the approval modal.

textual's pilot runs the app on the test's own asyncio loop, and
``call_from_thread`` refuses a same-thread call -- so these tests drive the
plain-method half of the seam directly (``show_*``, ``ask_approval``, key
handlers). The thread crossing itself lives in ``ChatUI`` and ``Bridge``,
covered by their own tests.
"""

import pytest
from coco.agent.bridge import Bridge
from coco.agent.tui import ChatApp
from textual.widgets import Input, RichLog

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
    """An ask pushes the modal; y answers True, escape answers False."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.ask_approval("t {\"x\": 1}")
        await pilot.pause()
        await pilot.press("y")
        assert ("answer", True) in queued(bridge)

        app.ask_approval("t {\"x\": 1}")
        await pilot.pause()
        await pilot.press("escape")
        assert ("answer", False) in queued(bridge)
