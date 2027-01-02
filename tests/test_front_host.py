"""Shared front host: event mapping, resource action routing, intent server."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import anyio
import pytest
from coco.agent.bridge import Bridge
from coco.agent.chatui import LineUI
from coco.agent.capabilities import ResourceFront
from coco.agent.front import (
    FrontHost,
    _labels,
    event_actions,
    session_list,
)
from coco.api.context import Context
from coco.api.errors import CocoError
from coco.api.models import Event, EventKind
from coco.api.resources import CommandResult, IntentReply, ResourceIntent
from coco.api.sessions import SessionInfo
from coco.core.bus import EventBus
from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio


class Host(FrontHost):
    def __init__(self) -> None:
        super().__init__()
        self.seen_events: list[Event] = []

    async def _start(self, ctx: Context) -> None:
        self._ctx = ctx

    async def _on_event(self, event: Event) -> None:
        self.seen_events.append(event)

    def _post_to_app(self, method: Any, *args: object) -> None:
        method(*args)


class App:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        def call(*args: object) -> None:
            self.calls.append((name, args))

        return call


class FakeBridge:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.cancelled = 0

    def send(self, line: str) -> None:
        self.sent.append(line)

    def cancel(self) -> None:
        self.cancelled += 1

    def closed(self) -> bool:
        return False


def test_event_actions_map_conversation_events_to_generic_calls():
    def detail(event: Event) -> list[tuple[str, tuple[Any, ...]]]:
        return event_actions(event)

    assert detail(Event(kind=EventKind.TURN_STARTED)) == [("turn_started", ())]
    assert detail(
        Event(kind=EventKind.ASSISTANT_REASONING, detail={"text": "thinking"})
    ) == [("show_reasoning", ("thinking",))]
    assert detail(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "hi"})) == [
        ("show_delta", ("hi",))
    ]
    finished = detail(
        Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "done"})
    )
    assert finished[0] == ("finish_assistant", ("done",))
    assert finished[1][0] == "show_usage"
    assert detail(Event(kind=EventKind.REVIEW, detail={"text": "look"})) == [
        ("show_review", ("look",))
    ]
    assert detail(
        Event(kind=EventKind.NOTICE, detail={"text": "context compacted automatically"})
    ) == [("show_notice", ("context compacted automatically",))]
    tool = Event(kind=EventKind.TOOL_STARTED, detail={"tool": "read_file", "args": "{}"})
    calls = detail(tool)
    assert calls[0][0] == "show_tool"
    assert calls[1] == ("tool_started", ("read_file",))
    assert detail(Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "read_file"})) == [
        ("show_tool", ({"tool": "read_file"},)),
        ("tool_finished", ()),
    ]
    assert detail(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "done"})) == [
        ("turn_finished", ())
    ]
    assert detail(
        Event(kind=EventKind.RETRY, detail={"reason": "unparsed_tool_call", "attempt": "1"})
    ) == [("restart_assistant", ())]


async def test_front_host_delivers_retry_events():
    """``RETRY`` reaches the front as an explicit attempt boundary, so the live
    reply state resets before the replacement call streams."""
    bus = EventBus()
    async with assembly(plan_of(Host), bus=bus) as (ctx, asm):
        await asm.setup_all()
        front = cast(Host, ctx.try_select(ResourceFront, "ui"))
        ctx.emit(
            Event(
                kind=EventKind.RETRY,
                detail={"reason": "rate_limited", "attempt": "1"},
            )
        )
        await bus.drain()
    assert [event.kind for event in front.seen_events] == [EventKind.RETRY]


async def test_front_host_forwards_session_lifecycle_to_the_app():
    """``sessions.begun``/``sessions.loaded`` reach the front app as
    ``show_session``, so the kernel's active session follows ``/new``,
    ``/sessions <id>`` and the picker without the drive naming them."""
    bus = EventBus()
    async with assembly(plan_of(Host), bus=bus) as (ctx, asm):
        await asm.setup_all()
        front = cast(Host, ctx.try_select(ResourceFront, "ui"))
        app = App()
        front._app = app
        front._ready.set()
        ctx.emit(Event(kind="sessions.begun", detail={"id": "sess-b"}))
        ctx.emit(Event(kind="sessions.loaded", detail={"id": "sess-c"}))
        await bus.drain()
    # The bus may dispatch the two lifecycle events concurrently, so the
    # assertion is on the delivered set, not the order.
    assert all(name == "show_session" for name, _ in app.calls)
    assert {args[0] for _, args in app.calls} == {"sess-b", "sess-c"}
    assert len(app.calls) == 2


def test_session_list_and_labels(coco_home):
    infos = (
        SessionInfo(id="a1", title="first", updated="2024-01-01 09:00:00", turns=1),
        SessionInfo(id="b2", title="second", updated="2024-01-02 09:00:00", turns=3),
    )
    assert session_list(infos) == "1. a1  first (1 turn)\n2. b2  second (3 turns)"
    assert session_list(()) == "no saved sessions"
    assert _labels() == {}


async def test_resource_action_events_become_driver_lines_and_cancels():
    host = Host()
    bridge = FakeBridge()
    host._bridge = cast(Bridge, bridge)
    cases = [
        ("sessions.open", {"id": "s1"}, "/sessions s1"),
        ("sessions.new", {"id": "s2"}, "/sessions s2"),
        ("sessions.forked", {"id": "s3", "source": "s1"}, "/sessions s3"),
        ("agent.model.selected", {"selection": "p/m", "session": "s"}, "/model p/m"),
        ("agent.profile.selected", {"profile": "code"}, "/profile code"),
        ("agent.command.invoke", {"name": "model", "arguments": "p/m"}, "/model p/m"),
    ]
    for kind, detail, expected in cases:
        await host._on_action_event(Event(kind=kind, detail=detail))
        assert bridge.sent[-1] == expected
    await host._on_action_event(
        Event(kind="agent.turn.cancel", detail={"session": "s1", "turn": "turn-1"})
    )
    assert bridge.cancelled == 1
    # Renames/deletes have no driver line: the store already applied them.
    before = len(bridge.sent)
    await host._on_action_event(Event(kind="sessions.renamed", detail={"id": "s1"}))
    await host._on_action_event(Event(kind="sessions.deleted", detail={"id": "s1"}))
    assert len(bridge.sent) == before


async def test_to_app_queues_until_ready_then_flushes():
    host = Host()
    app = App()
    host._app = app
    host._post_to_app = lambda method, *args: method(*args)
    host._to_app(app.record, "first")
    assert app.calls == []
    host._on_app_ready()
    assert app.calls == [("record", ("first",))]
    host._to_app(app.record, "second")
    assert app.calls[-1] == ("record", ("second",))


async def test_serve_routes_resource_intents_and_replies():
    host = Host()
    bridge = Bridge()
    await bridge.start()
    app = App()
    replied: list[IntentReply] = []

    class FakeCtx:
        async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
            if intent.action == "bad":
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error="field title: required",
                    error_code="validation",
                    error_field="title",
                )
            return IntentReply(
                request_id=intent.request_id,
                ok=True,
                result=CommandResult(level="info", text="done"),
            )

    def show_reply(request_id: str, reply: IntentReply, intent: ResourceIntent) -> None:
        replied.append(reply)

    app.show_intent_reply = show_reply  # type: ignore[attr-defined]
    bridge.resource_intent(
        ResourceIntent(op="action", kind="p/K", action="ok", request_id="r1")
    )
    bridge.resource_intent(
        ResourceIntent(op="action", kind="p/K", action="bad", request_id="r2")
    )
    bridge.close()
    await host._serve(cast(Context, FakeCtx()), bridge, app)
    assert [reply.ok for reply in replied] == [True, False]
    assert replied[0].result == CommandResult(level="info", text="done")
    assert "title" in replied[1].error and replied[1].error_code == "validation"


async def test_serve_reports_a_failing_intent_and_continues():
    host = Host()
    bridge = Bridge()
    await bridge.start()
    host._bridge = bridge
    reports: list[str] = []
    host.report = reports.append  # type: ignore[method-assign]

    class FakeCtx:
        async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
            raise CocoError("boom")

    bridge.resource_intent(ResourceIntent(op="action", kind="p/K", action="x"))
    bridge.close()
    await host._serve(cast(Context, FakeCtx()), bridge, App())
    assert reports and "boom" in reports[0]


async def test_serve_resolves_a_failing_resource_call():
    host = Host()
    bridge = Bridge()
    await bridge.start()
    host._bridge = bridge
    reports: list[str] = []
    host.report = reports.append  # type: ignore[method-assign]

    class FakeCtx:
        async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
            raise CocoError("boom")

    call = bridge.call_resource(
        ResourceIntent(op="action", kind="p/K", action="x", request_id="r1")
    )
    bridge.close()
    await host._serve(cast(Context, FakeCtx()), bridge, App())
    assert call.done.is_set()
    assert call.reply is not None
    assert call.reply.request_id == "r1"
    assert call.reply.ok is False
    assert call.reply.error_code == "internal"
    assert "boom" in call.reply.error
    assert reports and "boom" in reports[0]


async def test_serve_resolves_a_resource_call_when_cancelled_while_serving():
    host = Host()
    bridge = Bridge()
    await bridge.start()
    host._bridge = bridge
    entered = anyio.Event()

    class SlowCtx:
        async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
            entered.set()
            await anyio.sleep_forever()
            raise AssertionError("unreachable")

    call = bridge.call_resource(
        ResourceIntent(op="action", kind="p/K", action="x", request_id="r2")
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(host._serve, cast(Context, SlowCtx()), bridge, App())
        await entered.wait()
        tg.cancel_scope.cancel()
    assert call.done.is_set()
    assert call.reply is not None
    assert call.reply.request_id == "r2"
    assert call.reply.ok is False
    assert call.reply.error_code == "cancelled"
    assert "cancel" in call.reply.error


async def test_line_ui_streams_the_reply_and_keeps_stdout_clean(capsys):
    ui = LineUI()
    ui.set_model("local/fast")
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "hi"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "hi"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "hi"}))
    captured = capsys.readouterr()
    assert captured.out == "hi\n"
    assert "model -> local/fast" in captured.err


def test_front_host_no_longer_exposes_panel_server():
    assert not hasattr(FrontHost, "open_panel")
    assert not hasattr(FrontHost, "_open_panel")
    assert not hasattr(FrontHost, "_panel")


def test_front_host_provides_only_the_resource_front_marker():
    """The shared front no longer owns approval/console capabilities: those
    moved to the Approval resource and the internal driver channel."""
    assert FrontHost.provides == ((ResourceFront, "ui"),)
    assert not hasattr(FrontHost, "ask")
    assert not hasattr(FrontHost, "_ask_ui")
    assert not hasattr(FrontHost, "_always_session")
    assert not hasattr(FrontHost, "_tool_view_of")
    assert SimpleNamespace  # keep helper import used for style
