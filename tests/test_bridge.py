"""The thread handoff: lines, cancels, answers and close across the boundary.

A real ``threading.Thread`` plays the TUI side, because the whole point of the
bridge is what crosses a thread safely -- a same-thread call would prove
nothing about the wake.
"""

import sys
import threading
import time
from types import SimpleNamespace
from typing import cast

import anyio
import pytest
from coco.agent import bridge as bridge_module
from coco.agent import tui
from coco.agent.bridge import Bridge
from coco.agent.capabilities import Console
from coco.agent.tui import ChatUI
from coco.api import ToolView, UiPlugin
from coco.api.hooks import hookimpl
from coco.api.models import Event, EventKind
from coco.core.bus import EventBus
from conftest import RecordingFront, assembly, plan_of

pytestmark = pytest.mark.anyio


def _tui_side(target, *args) -> None:
    """Start the TUI side on a real thread, as the textual app would run it."""
    threading.Thread(target=target, args=args, daemon=True).start()


async def test_lines_arrive_in_order_then_close_ends_the_stream():
    """Three sends then a close: three receives, then ``None`` -- queued lines
    still land after the close, the close only ends the wait for more."""
    bridge = Bridge()
    await bridge.start()

    def tui() -> None:
        bridge.send("one")
        bridge.send("two")
        bridge.send("three")
        bridge.close()

    t = threading.Thread(target=tui)
    t.start()
    t.join()

    assert await bridge.receive() == "one"
    assert await bridge.receive() == "two"
    assert await bridge.receive() == "three"
    assert await bridge.receive() is None
    assert bridge.closed()


async def test_close_wakes_a_blocked_receive():
    """A receive already parked when the front closes still returns ``None``."""
    bridge = Bridge()
    await bridge.start()
    got: list[str | None] = []

    async def reader() -> None:
        got.append(await bridge.receive())

    _tui_side(bridge.close)
    async with anyio.create_task_group() as tg:
        tg.start_soon(reader)
        # whichever order the close and the park land in, the reader must leave
    assert got == [None]


async def test_cancel_fires_wait_cancel_and_re_arms():
    """A cancel reaches a parked watcher, and the wake re-arms: without a new
    cancel the second wait blocks."""
    bridge = Bridge()
    await bridge.start()
    fired: list[bool] = []

    async def watcher() -> None:
        await bridge.wait_cancel()
        fired.append(True)

    async with anyio.create_task_group() as tg:
        tg.start_soon(watcher)
        await anyio.wait_all_tasks_blocked()
        _tui_side(bridge.cancel)
        while not fired:
            await anyio.sleep(0.01)

    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.1):
            await bridge.wait_cancel()
    bridge.cancel()
    await bridge.wait_cancel()  # re-armed: a fresh cancel fires again


async def test_an_idle_cancel_does_not_poison_the_next_turn():
    """A ctrl+c that lands while no turn runs is dropped by ``receive`` -- the
    contract is "harmless when idle", not "kill whatever starts next"."""
    bridge = Bridge()
    await bridge.start()
    bridge.cancel()
    bridge.cancel()
    bridge.send("line")

    assert await bridge.receive() == "line"
    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.1):
            await bridge.wait_cancel()


async def test_ask_round_trips_through_the_injected_ui():
    """The question reaches the injected poster, the TUI's answer resolves the
    ask, and a queued line is not eaten while the ask waits."""
    bridge = Bridge()
    await bridge.start()
    questions: list[str] = []
    bridge.ask_ui = questions.append
    answers: list[bool] = []

    async def asker() -> None:
        answers.append(await bridge.ask("run the thing?"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(asker)
        await anyio.wait_all_tasks_blocked()
        bridge.send("next line")
        _tui_side(bridge.answer, True)
        while not answers:
            await anyio.sleep(0.01)

    assert questions == ["run the thing?"]
    assert answers == [True]
    assert await bridge.receive() == "next line"


async def test_ask_refuses_when_the_ui_never_answers(monkeypatch):
    """A silent front resolves ``False`` after the backstop, and close resolves
    a parked ask the same way -- a dead UI must not park the loop."""
    monkeypatch.setattr(bridge_module, "ASK_TIMEOUT", 0.05)
    bridge = Bridge()
    await bridge.start()
    bridge.ask_ui = lambda question: None

    assert await bridge.ask("anyone?") is False

    _tui_side(bridge.close)
    while not bridge.closed():
        await anyio.sleep(0.01)
    assert await bridge.ask("after close?") is False


async def test_close_resolves_a_parked_ask_as_refusal(monkeypatch):
    """An ask parked on the modal is refused the moment the front closes."""
    monkeypatch.setattr(bridge_module, "ASK_TIMEOUT", 10.0)
    bridge = Bridge()
    await bridge.start()
    answers: list[bool] = []

    async def asker() -> None:
        answers.append(await bridge.ask("still there?"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(asker)
        await anyio.wait_all_tasks_blocked()
        _tui_side(bridge.close)
        while not answers:
            await anyio.sleep(0.01)

    assert answers == [False]


class FakeApp(RecordingFront):
    """The ChatApp stand-in the tty-branch test runs on a real thread: the
    shared recording front plus the poll loop and the question list the bridge
    wiring needs."""

    def __init__(self, bridge: Bridge, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.bridge = bridge
        self.questions: list[str] = []

    @classmethod
    def configured(cls, _bindings: object) -> type[FakeApp]:
        """The real ChatApp builds a binding-carrying subclass; the fake has
        no bindings to carry."""
        return cls

    def run(self) -> None:
        while not self.bridge.closed():
            time.sleep(0.01)

    def ask_approval(self, question: str) -> None:
        self.questions.append(question)


async def test_the_tty_branch_wires_the_front_through_the_bridge(coco_home, monkeypatch):
    """With ttys on both ends, the UI plugin builds a bridge and a (faked)
    app on a thread; renders cross onto the app, an approval round-trips, and
    the console surface routes to the bridge -- the drive stays mode-agnostic.
    ``coco_home`` keeps the setup-time config read hermetic."""
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(tui, "ChatApp", FakeApp)

    bus = EventBus()
    async with assembly(plan_of(ChatUI), bus=bus) as (ctx, asm):
        await asm.setup_all()
        ui = cast(ChatUI, ctx.select(Console))
        ui._on_app_ready()  # the fake never mounts; flush the queued startup calls
        app, bridge = cast(FakeApp, ui._app), ui._bridge
        assert app is not None and bridge is not None
        # nothing is configured under this home, so the front opens on the menu
        assert app.init["open_menu"] is True

        await ui._render(Event(kind=EventKind.TURN_STARTED))
        await ui._render(Event(kind=EventKind.ASSISTANT_REASONING, detail={"text": "hmm"}))
        await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "echo"}))
        await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "echo: hi"}))
        await ui._render(
            Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": '{"a": 1}'})
        )
        await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))
        assert [name for name, _ in app.log] == [
            "turn_started",
            "show_reasoning",
            "show_delta",
            "finish_assistant",
            "show_usage",
            "show_tool",
            "tool_started",
            "turn_finished",
        ]

        answers: list[bool] = []

        async def asker() -> None:
            answers.append(await ui.ask("t", 't {"a": 1}'))

        async with anyio.create_task_group() as tg:
            tg.start_soon(asker)
            await anyio.wait_all_tasks_blocked()
            assert app.questions == ['t {"a": 1}']
            bridge.answer(True)
            while not answers:
                await anyio.sleep(0.01)
        assert answers == [True]

        bridge.send("a line")
        assert await ui.receive() == "a line"
        ui.request_cancel()
        await ui.wait_cancel()
        ui._join()
        assert bridge.closed()


@pytest.mark.parametrize("order", [(ChatUI, "views"), ("views", ChatUI)], ids=["front-first", "views-first"])
async def test_a_contributed_view_crosses_the_bridge_beside_its_event(coco_home, monkeypatch, order):
    """The front declares the tool-view spec at setup and captures the live
    relay there; a contributor's view -- its plugin set up before or after the
    front -- is resolved on the loop's thread at render time and crosses
    ``call_from_thread`` beside the event, the frozen data crossing safely."""
    class Views(UiPlugin):
        @hookimpl
        def tool_view(self, tool, arguments, result, duration):
            return ToolView(headline=f"view of {tool}")

    classes = [Views if slot == "views" else slot for slot in order]
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(tui, "ChatApp", FakeApp)
    async with assembly(plan_of(*classes), bus=EventBus()) as (ctx, asm):
        await asm.setup_all()
        ui = cast(ChatUI, ctx.select(Console))
        ui._on_app_ready()  # the fake never mounts; flush the queued startup calls
        app = cast(FakeApp, ui._app)
        await ui._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": '{"a": 1}'}))
        await ui._render(
            Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "t", "result": "ok", "duration": "0.400"})
        )
        view = ToolView(headline="view of t")
        assert [entry for entry in app.log if entry[0] == "show_tool"] == [
            ("show_tool", ({"tool": "t", "args": '{"a": 1}'}, view)),
            ("show_tool", ({"tool": "t", "result": "ok", "duration": "0.400"}, view)),
        ]
        ui._join()
