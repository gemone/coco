"""The thread handoff: lines, cancels, answers, panel intents and close across
the boundary.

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
from coco.agent.bridge import Bridge, Intent
from coco.agent.capabilities import Console
from coco.agent.panels import AgentPanels, ApprovalPanel
from coco.agent.chatui import ChatUI, LineUI
from coco.api import PanelPlugin, PanelView, ToolView, UiPlugin
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.models import Event, EventKind, Message, Session
from coco.core.bus import EventBus
from coco.sessions import SessionStore
from conftest import RecordingFront, assembly, plan_of, set_up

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


async def test_ask_records_an_always_answer_once():
    """An ``always`` answer approves the ask and leaves a one-shot flag the
    caller reads; a later ask clears it again."""
    bridge = Bridge()
    await bridge.start()
    bridge.ask_ui = lambda question: None
    answers: list[bool] = []

    async def asker() -> None:
        answers.append(await bridge.ask("run the thing?"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(asker)
        await anyio.wait_all_tasks_blocked()
        _tui_side(bridge.always)
        while not answers:
            await anyio.sleep(0.01)

    assert answers == [True]
    assert bridge.take_always() is True
    assert bridge.take_always() is False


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
    """The ChatApp stand-in the tty-branch tests run on a real thread: the
    shared recording front plus the poll loop and the panel log the bridge
    wiring needs. ``show_panel`` and ``close_panel`` keep the bar's state the
    way the real surface would: what is up, and nothing after a close."""

    def __init__(self, bridge: Bridge, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.bridge = bridge
        self.panels: list[tuple[str, object]] = []

    @classmethod
    def configured(cls, _bindings: object) -> type[FakeApp]:
        """The real ChatApp builds a binding-carrying subclass; the fake has
        no bindings to carry."""
        return cls

    def run(self) -> None:
        while not self.bridge.closed():
            time.sleep(0.01)

    def show_panel(self, name: str, view: object) -> None:
        self.panels.append((name, view))

    def close_panel(self) -> None:
        self.panels.clear()


def approval_view(question: str) -> object:
    """The view the approval panel renders for ``question``; the panel reads
    nothing off the context."""
    return ApprovalPanel().open(cast(Context, None), question)


@pytest.mark.parametrize("order", [(ChatUI, AgentPanels), (AgentPanels, ChatUI)], ids=["front-first", "panels-first"])
async def test_the_tty_branch_wires_the_front_through_the_bridge(coco_home, monkeypatch, order):
    """With ttys on both ends, the UI plugin builds a bridge and a (faked)
    app on a thread; renders cross onto the app, an approval round-trips
    through the panel server -- the gate's question opens the approval
    panel's bar, the pressed action crosses back as a submit intent, and the
    panel's ``submit`` answers the ask through the bridge -- and the console
    surface routes to the bridge: the drive stays mode-agnostic. The panels
    register before or after the front alike, since the registry is read per
    request. ``coco_home`` keeps the setup-time config read hermetic."""
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(tui, "ChatApp", FakeApp)

    bus = EventBus()
    async with assembly(plan_of(*order), bus=bus) as (ctx, asm):
        await asm.setup_all()
        ui = cast(ChatUI, ctx.select(Console))
        ui._on_app_ready()  # the fake never mounts; flush the queued startup calls
        app, bridge = cast(FakeApp, ui._app), ui._bridge
        assert app is not None and bridge is not None
        # nothing is configured under this home, so the front opens on the model panel
        assert app.init["open_panel"] == "model"
        assert app.init["labels"] == {}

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
        question = 't {"a": 1}'

        async def asker() -> None:
            answers.append(await ui.ask("t", question))

        view = approval_view(question)
        async with anyio.create_task_group() as tg:
            tg.start_soon(asker)
            await anyio.wait_all_tasks_blocked()
            assert app.panels == [("approval", view)], "the gate's question opens the approval panel's bar"
            bridge.intent(Intent("submit", "approval", "allow"))
            while not answers:
                await anyio.sleep(0.01)
        assert answers == [True]
        assert app.log[-1] == ("close_panel", ()), "the panel answered silently: the server closes"
        assert app.panels == []

        async with anyio.create_task_group() as tg:
            tg.start_soon(asker)
            await anyio.wait_all_tasks_blocked()
            bridge.intent(Intent("submit", "approval", "deny"))
            while len(answers) < 2:
                await anyio.sleep(0.01)
        assert answers == [True, False]

        bridge.send("a line")
        assert await ui.receive() == "a line"
        ui.request_cancel()
        await ui.wait_cancel()
        ui._join()
        assert bridge.closed()


async def test_the_sessions_panel_round_trips_through_the_live_server(
    coco_home, monkeypatch, tmp_path
):
    """With ttys on both ends and the store in the assembly, the drive's entry
    opens the sessions panel with no bridge hop: ``open_panel`` runs on the
    loop's thread, the panel lists the store there, and its view crosses to
    the app -- no intent is queued. The chosen row crosses back as a submit
    intent; the panel's ``submit`` sends the ``/sessions <id>`` line through
    the bridge -- the drive's ``receive`` hands that over, never the intent --
    and the server closes the panel. The line front answers False instead,
    and the drive lists the sessions itself."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(tui, "ChatApp", FakeApp)
    seed = SessionStore()
    await set_up(seed, "SessionStore")  # the key plan_of lists it by: the grant builds on it
    seed.turn_done(Session(id="20261108-150001", messages=[Message.human("hello there")]))

    async with assembly(plan_of(ChatUI, AgentPanels, SessionStore), bus=EventBus()) as (ctx, asm):
        await asm.setup_all()
        ui = cast(ChatUI, ctx.select(Console))
        ui._on_app_ready()  # the fake never mounts; flush the queued startup calls
        app, bridge = cast(FakeApp, ui._app), ui._bridge
        assert app is not None and bridge is not None

        assert ui.open_panel("sessions") is True
        [(name, view)] = app.panels
        assert name == "sessions" and isinstance(view, PanelView)
        assert (view.kind, view.title) == ("options", "sessions")
        assert [option.value for option in view.options] == ["new", "20261108-150001"]
        assert not [kind for kind, _ in bridge._pending if kind == "intent"], "the drive's thread resolved the view"

        bridge.intent(Intent("submit", "sessions", "20261108-150001"))
        with anyio.fail_after(5.0):
            while app.panels:
                await anyio.sleep(0.01)
        assert app.log[-1] == ("close_panel", ()), "the panel answered silently: the server closes"
        assert await ui.receive() == "/sessions 20261108-150001"
        ui._join()

    line = LineUI()
    assert line.open_panel("sessions") is False, "the line front has no surface"


async def test_an_ask_without_an_approval_panel_is_refused_and_reported(coco_home, monkeypatch):
    """A profile that contributes no approval panel must not park the gate:
    the ask resolves as refused at once, the notice says why, and no bar is
    shown."""
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(tui, "ChatApp", FakeApp)

    async with assembly(plan_of(ChatUI), bus=EventBus()) as (ctx, asm):
        await asm.setup_all()
        ui = cast(ChatUI, ctx.select(Console))
        ui._on_app_ready()
        app = cast(FakeApp, ui._app)

        with anyio.fail_after(1.0):
            assert await ui.ask("t", 't {"a": 1}') is False
        assert app.panels == []
        assert app.log[-1] == ("show_notice", ("(no 'approval' panel in this profile: refusing)",))
        ui._join()


async def test_always_approves_the_tool_silently_for_the_run():
    """The front remembers a tool approved with ``always``: the next ask for
    the same tool returns without a new question, while another tool asks."""

    class Stub:
        def __init__(self) -> None:
            self.questions = 0
            self.always = True

        async def ask(self, question: str) -> bool:
            self.questions += 1
            return True

        def take_always(self) -> bool:
            value, self.always = self.always, False
            return value

    ui = ChatUI()
    stub = Stub()
    ui._bridge = cast(Bridge, stub)

    assert await ui.ask("write_file", "approve?") is True
    assert await ui.ask("write_file", "approve?") is True
    assert stub.questions == 1
    assert await ui.ask("run_command", "approve?") is True
    assert stub.questions == 2


async def test_always_is_scoped_to_the_session_and_tool():
    class Stub:
        def __init__(self) -> None:
            self.questions = 0
            self.always = True

        async def ask(self, question: str) -> bool:
            self.questions += 1
            return True

        def take_always(self) -> bool:
            value, self.always = self.always, False
            return value

    class SessionUI(ChatUI):
        def __init__(self) -> None:
            super().__init__()
            self.session_marker = "s1"

        def _always_session(self) -> str:
            return self.session_marker

    ui = SessionUI()
    stub = Stub()
    ui._bridge = cast(Bridge, stub)

    assert await ui.ask("write_file", "approve?") is True
    assert await ui.ask("write_file", "approve?") is True
    assert stub.questions == 1
    ui.session_marker = "s2"
    assert await ui.ask("write_file", "approve?") is True
    assert stub.questions == 2
    ui.session_marker = "s1"
    assert await ui.ask("write_file", "approve?") is True
    assert stub.questions == 2


async def test_a_broken_approval_panel_is_reported_and_refuses(coco_home, monkeypatch):
    """A panel whose ``open`` raises is reported by name and the ask resolves
    as refused: a broken panel never parks the gate, and the front goes on."""

    class Broken(PanelPlugin):
        @hookimpl
        def panels(self):
            return (BrokenPanel(),)

    class BrokenPanel:
        name = "approval"

        def open(self, ctx, payload=None):
            raise RuntimeError("boom")

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(tui, "ChatApp", FakeApp)

    async with assembly(plan_of(ChatUI, Broken), bus=EventBus()) as (ctx, asm):
        await asm.setup_all()
        ui = cast(ChatUI, ctx.select(Console))
        ui._on_app_ready()
        app = cast(FakeApp, ui._app)

        with anyio.fail_after(1.0):
            assert await ui.ask("t", "run?") is False
        assert app.log[-2] == ("show_notice", ("(panel 'approval' failed to open: boom)",))
        assert app.log[-1] == ("show_notice", ("(no 'approval' panel in this profile: refusing)",))
        assert app.panels == []
        ui._join()


async def test_intents_queue_in_order_and_never_reach_the_drive():
    """Intents queue under their own kind and come out in arrival order, each
    pop skipping everything else: a line sent between them still reaches
    ``receive``, and an intent never lands on the drive -- ``receive`` blocks
    while only intents remain, and ``next_intent`` skips past a line."""
    bridge = Bridge()
    await bridge.start()
    bridge.intent(Intent("open", "model"))
    bridge.send("a line")
    bridge.intent(Intent("submit", "approval", "allow"))
    bridge.intent(Intent("submit", "approval", "deny"))

    assert await bridge.next_intent() == Intent("open", "model"), "the line keeps its place"
    assert await bridge.receive() == "a line"
    with pytest.raises(TimeoutError):  # an intent is never the drive's to read
        with anyio.fail_after(0.1):
            await bridge.receive()
    assert await bridge.next_intent() == Intent("submit", "approval", "allow")
    assert await bridge.next_intent() == Intent("submit", "approval", "deny")
    with pytest.raises(TimeoutError):
        with anyio.fail_after(0.1):
            await bridge.next_intent()


async def test_an_intent_from_the_tui_thread_wakes_a_parked_server():
    """The server parks on ``next_intent``; an intent pushed from the TUI
    thread wakes it and hands the intent over."""
    bridge = Bridge()
    await bridge.start()
    got: list[Intent | None] = []

    async def server() -> None:
        got.append(await bridge.next_intent())

    async with anyio.create_task_group() as tg:
        tg.start_soon(server)
        await anyio.wait_all_tasks_blocked()
        _tui_side(bridge.intent, Intent("submit", "approval", "allow"))
        while not got:
            await anyio.sleep(0.01)
    assert got == [Intent("submit", "approval", "allow")]


async def test_next_intent_drains_after_close_then_ends():
    """An intent queued before the close still comes out, then ``None``; a
    server parked when the close lands reads ``None`` too."""
    bridge = Bridge()
    await bridge.start()
    bridge.intent(Intent("open", "model"))
    bridge.close()
    assert await bridge.next_intent() == Intent("open", "model")
    assert await bridge.next_intent() is None

    parked = Bridge()
    await parked.start()
    got: list[Intent | None] = []

    async def server() -> None:
        got.append(await parked.next_intent())

    async with anyio.create_task_group() as tg:
        tg.start_soon(server)
        await anyio.wait_all_tasks_blocked()
        _tui_side(parked.close)
        while not got:
            await anyio.sleep(0.01)
    assert got == [None]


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
