"""The thread-safe Bridge and front resource handoff across threads."""

from __future__ import annotations

import anyio
import pytest
from conftest import TEST_PROFILE, assembly, entry

from coco.agent.bridge import Bridge, ResourceCall
from coco.agent.capabilities import ApprovalSeat, ResourceFront
from coco.agent.chatui import ChatUI, LineUI
from coco.api.config import AppConfig
from coco.api.front import ApprovalReply, FrontEvent
from coco.api.models import Event, EventKind
from coco.api.resources import IntentReply, ResourceIntent
from coco.core.bus import EventBus
from coco.core.resolve import solve

pytestmark = pytest.mark.anyio


async def test_lines_and_cancels_stay_separate():
    bridge = Bridge()
    await bridge.start()
    bridge.send("one")
    bridge.cancel()
    await bridge.wait_cancel()
    assert await bridge.receive() == "one"
    bridge.send("two")
    assert await bridge.receive() == "two"
    bridge.close()
    assert await bridge.receive() is None


async def test_receive_drops_an_idle_cancel_and_waits_for_a_line():
    bridge = Bridge()
    await bridge.start()
    bridge.cancel()
    bridge.send("late")
    assert await bridge.receive() == "late"


async def test_receive_drops_a_cancel_queued_while_it_was_parked():
    bridge = Bridge()
    await bridge.start()
    seen: list[str | None] = []

    async def receive_line() -> None:
        seen.append(await bridge.receive())

    async with anyio.create_task_group() as tg:
        tg.start_soon(receive_line)
        await anyio.sleep(0.05)  # receive() is parked waiting for input
        bridge.cancel()
        await anyio.sleep(0.05)
        bridge.send("late")
        await anyio.sleep(0.05)
        tg.cancel_scope.cancel()
    assert seen == ["late"]

    with anyio.move_on_after(0.1) as scope:
        await bridge.wait_cancel()
    assert scope.cancelled_caught
    bridge.cancel()
    await bridge.wait_cancel()


async def test_resource_intents_and_calls_use_the_same_queue():
    bridge = Bridge()
    await bridge.start()
    intent = ResourceIntent(
        op="action", kind="p/K", name="n", action="go", request_id="r1"
    )
    bridge.resource_intent(intent)
    first = await bridge.next_request()
    assert first == intent
    call = bridge.call_resource(
        ResourceIntent(op="action", kind="p/K", action="other", request_id="r2")
    )
    third = ResourceIntent(
        op="action", kind="p/K", name="n3", action="third", request_id="r3"
    )
    bridge.resource_intent(third)
    next_item = await bridge.next_request()
    assert isinstance(next_item, ResourceCall)
    assert next_item is call
    assert await bridge.next_request() == third


async def test_resource_call_completes_across_threads():
    bridge = Bridge()
    await bridge.start()
    reply = IntentReply(request_id="r1", ok=True, result="done")

    async def server() -> None:
        request = await bridge.next_request()
        assert isinstance(request, ResourceCall)
        request.reply = reply
        request.done.set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(server)
        call = bridge.call_resource(
            ResourceIntent(op="action", kind="p/K", action="x", request_id="r1")
        )
        await anyio.to_thread.run_sync(call.done.wait, 2.0)
        assert call.reply == reply
        tg.cancel_scope.cancel()


async def test_next_request_returns_none_when_closed_and_empty():
    bridge = Bridge()
    await bridge.start()
    bridge.close()
    assert await bridge.next_request() is None


async def test_ask_waits_for_an_answer_and_takes_always():
    bridge = Bridge()
    await bridge.start()
    asked: list[str] = []
    bridge.ask_ui = asked.append

    async def answerer() -> None:
        await anyio.sleep(0.01)
        bridge.always()

    async with anyio.create_task_group() as tg:
        tg.start_soon(answerer)
        assert await bridge.ask("write a.py?") == ApprovalReply("allow")
        tg.cancel_scope.cancel()
    assert bridge.take_always() is True
    assert asked == ["write a.py?"]


async def test_ask_carries_the_note_of_a_denial():
    bridge = Bridge()
    await bridge.start()

    async def answerer() -> None:
        await anyio.sleep(0.01)
        bridge.answer(False, "use the read_file tool")

    async with anyio.create_task_group() as tg:
        tg.start_soon(answerer)
        assert await bridge.ask("write a.py?") == ApprovalReply(
            "deny", "use the read_file tool"
        )
        tg.cancel_scope.cancel()


async def test_line_ui_provides_resource_front_and_an_internal_approval_seat():
    found = {
        "agent-ui": entry("agent-ui", LineUI),
    }
    plan = solve(list(found), found, AppConfig(), TEST_PROFILE)
    async with assembly(plan, bus=EventBus(), config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        front = ctx.select(ResourceFront)
        assert isinstance(front, LineUI)
        assert LineUI.interactive is False
        seat = ctx.select(ApprovalSeat)
        assert isinstance(seat, LineUI)
        assert await seat.ask("write_file", "preview") == ApprovalReply("deny")
        # The plugin is still the injected front under its plan key.
        assert plan.order and plan.order[0].key == "agent-ui"


async def test_chat_ui_declares_the_resource_front_capability():
    assert (ResourceFront, "ui") in ChatUI.provides


async def test_front_event_carries_a_resource_delta_beside_the_drive_event():
    from coco.api.resources import ObjectMeta, Resource, ResourceEvent

    resource = Resource(
        kind="p/K",
        metadata=ObjectMeta(namespace="", name="n", resource_version=3),
        spec={},
        status={},
    )
    event = ResourceEvent(op="added", resource=resource, resource_version=3)
    update = FrontEvent(
        runtime="r1",
        event=Event(kind=EventKind.TURN_STARTED, detail={}),
        resource=event,
    )
    assert update.resource is event
    assert update.runtime == "r1"
