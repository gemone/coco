"""The thread handoff: lines, cancels, answers and close across the boundary.

A real ``threading.Thread`` plays the TUI side, because the whole point of the
bridge is what crosses a thread safely -- a same-thread call would prove
nothing about the wake.
"""

import sys
import threading
import time
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any, cast

import anyio
import pytest
from coco.agent import bridge as bridge_module
from coco.agent import tui
from coco.agent.bridge import Bridge
from coco.agent.capabilities import Console
from coco.agent.tui import ChatUI
from coco.api.models import Event, EventKind
from coco.core.bus import EventBus
from conftest import assembly, plan_of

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


async def test_a_restart_request_names_the_profile_and_ends_the_session():
    """``request_restart`` records the profile and model config and closes the
    bridge: a receive parked before the request drains to ``None`` and both
    survive the unwind -- the cli loop reads them once the session is gone."""
    bridge = Bridge()
    await bridge.start()
    assert bridge.restart_profile is None
    assert bridge.restart_model is None
    _tui_side(bridge.request_restart, "openai", "deep")
    while not bridge.closed():
        await anyio.sleep(0.01)
    assert await bridge.receive() is None
    assert bridge.restart_profile == "openai"
    assert bridge.restart_model == "deep"


async def test_a_restart_without_a_model_leaves_the_next_session_unselected():
    """A provider switch names no config: the restart channel reports the
    profile and ``None`` for the model, so the next session starts with no
    selection rather than a remembered default."""
    bridge = Bridge()
    await bridge.start()
    _tui_side(bridge.request_restart, "anthropic")
    while not bridge.closed():
        await anyio.sleep(0.01)
    assert bridge.restart_profile == "anthropic"
    assert bridge.restart_model is None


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


class FakeApp:
    """A ChatApp stand-in: records what crosses ``call_from_thread`` and runs
    a poll loop instead of textual's event loop, so no real TUI is needed."""

    def __init__(self, bridge: Bridge, **kwargs: object) -> None:
        self.bridge = bridge
        self.init = kwargs
        self.questions: list[str] = []
        self.log: list[tuple[str, tuple[object, ...]]] = []

    def call_from_thread(self, fn: Callable[..., Any], *args: object) -> None:
        self.log.append((getattr(fn, "__name__", "?"), args))
        fn(*args)

    def run(self) -> None:
        while not self.bridge.closed():
            time.sleep(0.01)

    def ask_approval(self, question: str) -> None:
        self.questions.append(question)

    def show_tool(self, detail: Mapping[str, str]) -> None:
        pass

    def show_model(self, name: str | None) -> None:
        pass

    def turn_started(self) -> None:
        pass

    def tool_started(self, tool: str) -> None:
        pass

    def tool_finished(self) -> None:
        pass

    def turn_finished(self) -> None:
        pass

    def show_assistant(self, text: str) -> None:
        pass

    def show_notice(self, text: str) -> None:
        pass

    def exit(self) -> None:
        pass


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
        app, bridge = cast(FakeApp, ui._app), ui._bridge
        assert app is not None and bridge is not None
        # nothing is configured under this home, so the front opens on the menu
        assert app.init["open_menu"] is True

        await ui._render(Event(kind=EventKind.TURN_STARTED))
        await ui._render(
            Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": '{"a": 1}'})
        )
        await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))
        crossed = [name for name, _ in app.log]
        assert "show_tool" in crossed and "show_assistant" in crossed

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
