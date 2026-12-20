"""The shared front kernel: event mapping and panel routing without a toolkit."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import anyio
import pytest
from coco.agent.bridge import Bridge, Intent
from coco.agent.front import FrontHost, event_actions
from coco.agent.panels import APPROVAL, ApprovalPanel
from coco.api import PanelPlugin, PanelView, ToolView, UiPlugin
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.models import Event, EventKind
from conftest import RecordingFront

pytestmark = pytest.mark.anyio


def test_event_actions_map_the_drive_events_to_view_calls():
    resolved: list[tuple[str, str]] = []

    def resolve(detail):
        resolved.append(("resolved", detail.get("tool", "")))
        return ToolView(headline="row")

    started = event_actions(
        Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": "{}"}), resolve
    )
    assert [name for name, _ in started] == ["show_tool", "tool_started"]
    assert started[0][1][1] == ToolView(headline="row")
    assert resolved == [("resolved", "t")]

    finished = event_actions(
        Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "t", "result": "ok"}), resolve
    )
    assert [name for name, _ in finished] == ["show_tool", "tool_finished"]

    assert [name for name, _ in event_actions(Event(kind=EventKind.TURN_STARTED), resolve)] == [
        "turn_started"
    ]
    assert [name for name, _ in event_actions(Event(kind=EventKind.TURN_FINISHED), resolve)] == [
        "turn_finished"
    ]


class TinyFront(FrontHost):
    async def _start(self, ctx: Context) -> None:
        pass

    async def _on_event(self, event: Event) -> None:
        pass

    def _post_to_app(self, method, *args) -> None:
        self._app.call_from_thread(method, *args)


def fake_front(panel) -> tuple[TinyFront, RecordingFront, Context]:
    relay = SimpleNamespace(panels=lambda: [(panel,)])
    ctx = cast(Context, SimpleNamespace(hook=relay))
    ui = TinyFront()
    ui._ctx = ctx
    app = RecordingFront()
    ui._app = app
    ui._ready.set()
    return ui, app, ctx


async def test_front_host_routes_a_panel_open_and_submit_without_textual():
    class Stub:
        name = "stub"

        def open(self, ctx, payload=None):
            return PanelView(kind="bar", title="stub", question=payload or "")

        async def submit(self, ctx, value, host):
            host.send(f"/chosen {value}")
            return

    ui, app, ctx = fake_front(Stub())
    bridge = Bridge()
    await bridge.start()
    # Open resolves on the loop thread and crosses straight to the app.
    assert ui.open_panel("stub") is True
    assert app.log[-1][0] == "show_panel"
    assert app.log[-1][1][0] == "stub"

    await ui._handle(Intent("submit", "stub", "one"), ctx, bridge, app)
    assert app.log[-1] == ("close_panel", ())
    assert list(bridge._pending) == [("line", "/chosen one")]


async def test_front_host_gate_asks_the_approval_panel_and_refuses_when_missing():
    panel = ApprovalPanel()
    ui, app, ctx = fake_front(panel)
    bridge = Bridge()
    await bridge.start()
    ui._bridge = bridge
    bridge.ask_ui = ui._ask_ui
    answers: list[bool] = []

    async def asker() -> None:
        answers.append(await ui.ask("run_command", "run?"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(ui._serve, ctx, bridge, app)
        tg.start_soon(asker)
        await anyio.wait_all_tasks_blocked()
        assert app.log[-1][0] == "show_panel"
        assert app.log[-1][1][0] == APPROVAL
        bridge.intent(Intent("submit", APPROVAL, "allow"))
        while not answers:
            await anyio.sleep(0.01)
        bridge.close()
    assert answers == [True]

    # A profile without the approval panel refuses at once and reports why.
    relay = SimpleNamespace(panels=list)
    bare_ctx = cast(Context, SimpleNamespace(hook=relay))
    bare = TinyFront()
    bare._ctx = bare_ctx
    bare._app = app
    bare._ready.set()
    bare_bridge = Bridge()
    await bare_bridge.start()
    bare._bridge = bare_bridge
    bare_bridge.ask_ui = bare._ask_ui
    assert await bare.ask("t", "q?") is False
    assert app.log[-1][0] == "show_notice"


async def test_front_host_marks_line_mode_non_interactive():
    from coco.agent.chatui import AgentUI, LineUI

    assert AgentUI.interactive is True
    assert LineUI.interactive is False
