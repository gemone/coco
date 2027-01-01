"""The TUI as a generic resource consumer: surfaces, local state and intents."""

from __future__ import annotations

import os
import stat
from types import MappingProxyType
from typing import Any

import pytest

from coco.agent import keymap
from coco.agent.bridge import Bridge
from coco.agent.front import event_actions
from coco.agent.loop import AgentLoop
from coco.agent.tui import ChatApp
from coco.agent.front_kernel import FrontKernel
from coco.agent.presentation import project
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.agent.tui_render import plain_text, render_inline, render_inspector
from coco.api.assembly import PluginSource
from coco.api.front import DefinitionFrame, ResourceSnapshotFrame
from coco.api.models import Event, EventKind
from coco.api.resources import (
    CommandResult,
    IntentReply,
    ObjectMeta,
    Resource,
    ResourceEvent,
    ResourceIntent,
)
from coco.core.resources.definitions import builtin_definitions, load_plugin_resources
from coco.sessions import SessionStore
from textual.widgets import Static, TextArea

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def tui_definitions() -> tuple[Any, ...]:
    loop = load_plugin_resources(PluginSource(key="agent-loop", cls=AgentLoop, version="0.1.0")).definitions
    sessions = load_plugin_resources(
        PluginSource(key="sessions", cls=SessionStore, version="0.1.0")
    ).definitions
    return (*builtin_definitions("0.1.0"), *loop, *sessions)


def _def(tui_definitions: tuple[Any, ...], kind: str) -> Any:
    return next(item for item in tui_definitions if item.kind == kind)


def _resource(
    definition: Any,
    name: str,
    *,
    spec: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    namespace: str = "",
    version: int = 1,
) -> Resource:
    return Resource(
        kind=definition.type,
        metadata=ObjectMeta(namespace=namespace, name=name, resource_version=version, generation=1),
        spec=MappingProxyType(dict(spec or {})),
        status=MappingProxyType(dict(status or {})),
    )


def _models(tui_definitions: tuple[Any, ...]) -> tuple[Resource, ...]:
    model = _def(tui_definitions, "Model")
    return (
        _resource(
            model,
            "local/fast",
            spec={
                "provider": "local",
                "name": "fast",
                "wire_id": "echo-1",
                "label": "local / fast (echo-1)",
                "type": "echo",
                "params": {},
                "meta": {},
            },
        ),
        _resource(
            model,
            "local/slow",
            spec={
                "provider": "local",
                "name": "slow",
                "wire_id": "echo-2",
                "label": "local / slow (echo-2)",
                "type": "echo",
                "params": {"max_tokens": 8},
                "meta": {},
            },
        ),
    )


def test_chat_app_constructs_a_kernel_with_definitions_and_resources(
    tui_definitions,
):
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=_models(tui_definitions),
        resource_version=2,
        action_keys={"approve": "y", "refuse": "n"},
    )
    kernel = app.kernel
    views = kernel.views(runtime="local", surface="overlay", kind=_def(tui_definitions, "Model").type)
    assert len(views) == 1
    assert len(views[0].data["rows"]) == 2
    assert app._ring() == []
    app._remember("hello")
    assert app._ring() == ["hello"]


def test_chat_app_history_ring_adapters_and_dedupe():
    ring = ["older"]
    saved: list[str] = []

    def record(line: str) -> None:
        saved.append(line)
        ring.append(line)

    app = ChatApp(
        Bridge(),
        history_of=lambda: list(ring),
        on_history=record,
    )
    app._remember("x")
    app._remember("x")
    assert saved == ["x"]
    assert app._ring() == ["older", "x"]
    assert app._cursor == 2

    rings = iter([["older"], ["newer"]])
    app2 = ChatApp(Bridge(), history_of=lambda: next(rings))
    app2._history = ["older"]
    app2._cursor = 0
    assert app2._ring() == ["older"]
    assert app2._ring() == ["newer"]
    assert app2._cursor == 1

    app3 = ChatApp(Bridge())
    app3._remember("one")
    app3._remember("two")
    app3._remember("two")
    assert app3._ring() == ["one", "two"]


def test_open_overlay_search_selection_and_form_intents(tui_definitions):
    model = _def(tui_definitions, "Model")
    bridge = Bridge()
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=_models(tui_definitions),
        resource_version=2,
    )
    app._bridge = bridge
    opened = app.open_kind_surface("Model")
    assert opened is not None and opened.kind == model.type
    assert [row.name for row in app.overlay_rows()] == ["local/fast", "local/slow"]
    app.set_overlay_filter("slow")
    assert [row.name for row in app.overlay_rows()] == ["local/slow"]
    app.select_overlay_row(0)
    app.set_overlay_filter("")
    app.select_overlay_row(1)
    assert app.activate_overlay_row() is True
    # select has an input (session) so it opens a generic form.
    assert app._overlay is not None and app._overlay.view.component == "form"
    assert app._form_action == "select"
    assert app.submit_action_args({"session": "s1"}) is True
    # Read the queued intent directly without waiting for a wake token.
    pending = [value for kind, value in bridge._pending if kind == "resource"]
    assert pending and isinstance(pending[0], ResourceIntent)
    intent = pending[0]
    assert intent.op == "action"
    assert intent.kind == model.type
    assert intent.action == "select"
    assert intent.name == "local/slow"
    assert intent.args == {"session": "s1"}


def test_index_actions_submit_directly_or_open_forms(tui_definitions):
    session = _def(tui_definitions, "Session")
    bridge = Bridge()
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(
            _resource(
                session,
                "s1",
                spec={"title": "first"},
                status={
                    "title": "first",
                    "updated": None,
                    "turns": 1,
                    "project": {"key": "", "root": "", "name": ""},
                    "cwd": "",
                    "model": "",
                    "compacting": False,
                },
            ),
        ),
        resource_version=1,
    )
    app._bridge = bridge
    assert app.open_kind_surface("Session") is not None
    app.select_overlay_row(0)
    assert app.activate_overlay_row() is True
    pending = [value for kind, value in bridge._pending if kind == "resource"]
    assert pending[-1].action == "open"
    assert pending[-1].name == "s1"
    assert pending[-1].namespace == ""


def test_intent_reply_rerenders_form_on_error_and_opens_view_ref(tui_definitions):
    model = _def(tui_definitions, "Model")
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=_models(tui_definitions),
        resource_version=2,
    )
    app.open_kind_surface("Model")
    app.select_overlay_row(0)
    app.activate_overlay_row()
    assert app._overlay is not None and app._overlay.view.component == "form"
    app.submit_action_args({"session": "s1"})
    app.show_intent_reply(
        "r1",
        IntentReply(request_id="r1", ok=False, error="session: unknown field"),
        ResourceIntent(op="action", kind=model.type, action="select"),
    )
    assert "unknown field" in app._form_error
    assert app._form_values == {"session": "s1"}

    app.show_intent_reply(
        "r2",
        IntentReply(
            request_id="r2",
            ok=True,
            result=CommandResult(level="info", text="done"),
        ),
        ResourceIntent(op="action", kind=model.type, action="select"),
    )
    assert app._form_error == ""
    assert app._overlay is None


def test_resource_event_updates_the_kernel_and_surfaces(tui_definitions):
    model = _def(tui_definitions, "Model")
    resources = _models(tui_definitions)
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=resources,
        resource_version=2,
    )
    new = _resource(
        model,
        "local/new",
        spec={
            "provider": "local",
            "name": "new",
            "wire_id": "echo-3",
            "label": "local / new (echo-3)",
            "type": "echo",
            "params": {},
            "meta": {},
        },
        version=3,
    )
    app.on_resource_event(ResourceEvent(op="added", resource=new, resource_version=3))
    rows = app.kernel.views(runtime="local", surface="overlay", kind=model.type)[0]
    assert len(rows.data["rows"]) == 3
    assert list(app.kernel.items("overlay")) and all(
        item.runtime == "local" for item in app.kernel.items("overlay")
    )


def test_chat_app_delegates_tree_view_to_inline_rendering(tui_definitions):
    """Conversation rendering and legacy front methods do not keep local
    review/state/model/user status fallbacks."""
    app = ChatApp(Bridge(), definitions=tui_definitions)
    app.show_user("hello")
    app.show_assistant("world")
    app.set_review(True)
    app.show_usage({"input_tokens": 3, "output_tokens": 4})
    app.show_model("local/fast")
    app.set_model_labels({"local/fast": "fast"})
    app.turn_started()
    app.turn_finished()
    for removed in ("_review", "_state", "_selection", "_labels", "_usage_log"):
        assert not hasattr(app, removed)


async def test_mounted_tui_status_bar_is_projection_and_statusitem_driven(
    tui_definitions,
):
    model_resources = _models(tui_definitions)
    session_def = _def(tui_definitions, "Session")
    usage_def = _def(tui_definitions, "SessionUsage")
    turn_def = _def(tui_definitions, "Turn")
    item_def = _def(tui_definitions, "StatusItem")

    def status_item(name: str, label: str, value: str, order: int) -> Resource:
        payload = {
            "id": name,
            "label": label,
            "value": value,
            "tone": "accent",
            "slot": "badge",
            "order": order,
        }
        return _resource(item_def, name, namespace="local", spec=payload, status=payload)

    session = _resource(
        session_def,
        "sess-1",
        spec={"title": "chat"},
        status={
            "title": "chat",
            "updated": None,
            "turns": 1,
            "project": {"key": "", "root": "", "name": ""},
            "cwd": "",
            "model": "local/fast",
            "compacting": False,
        },
    )
    usage = _resource(
        usage_def,
        "usage",
        namespace="sess-1",
        spec={},
        status={
            "session": "sess-1",
            "input_tokens": 40,
            "output_tokens": 6,
            "last_input_tokens": 12,
            "peak_input_tokens": 12,
            "context_window": 100,
            "headroom": 88,
            "calls": 1,
        },
    )
    turn = _resource(
        turn_def,
        "turn-1",
        namespace="sess-1",
        spec={},
        status={
            "session": "sess-1",
            "state": "streaming",
            "model": "local/fast",
            "started_at": 1.0,
            "retry": {"reason": "", "attempt": 0},
            "rounds": 0,
            "model_calls": 1,
            "tool_calls": 0,
            "error": {"category": "", "text": ""},
            "closing": False,
        },
    )
    resources = (
        *model_resources,
        session,
        usage,
        turn,
        status_item("auto-learning", "auto-learning", "on", 12),
        status_item("auto-review", "auto-review", "on", 10),
    )
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=resources,
        resource_version=5,
    )
    # Local front methods must not contribute fallback values to the bar.
    app.set_review(True)
    app.show_usage({"input_tokens": 99, "output_tokens": 99})
    app.show_model("local/ghost")
    app.set_model_labels({"local/ghost": "ghost"})
    app.turn_started()
    async with app.run_test() as pilot:
        await pilot.pause()
        status = str(app.query_one("#status").render())
        assert "model local / fast (echo-1)" in status
        assert "ctx 12/100" in status
        assert "tok 40/6" in status
        assert "state streaming" in status
        assert "auto-review on" in status
        assert "auto-learning on" in status
        assert "review: on" not in status
        assert "state: streaming" not in status
        assert "model: local" not in status
        assert "ghost" not in status
        positions = [
            status.index("model local / fast (echo-1)"),
            status.index("ctx 12/100"),
            status.index("tok 40/6"),
            status.index("state streaming"),
            status.index("auto-review on"),
            status.index("auto-learning on"),
        ]
        assert positions == sorted(positions)
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "state streaming" not in surfaces
        assert "model local / fast" not in surfaces
        assert "ctx 12/100" not in surfaces


async def test_show_session_marks_the_current_session_row_and_its_model(
    tui_definitions,
):
    """The front's session lifecycle lands in the kernel as the active
    session: the /sessions picker marks that row current and the status bar
    names the active session's model instead of an unselected stored one."""
    session = _def(tui_definitions, "Session")
    session_resources = (
        _resource(
            session,
            "sess-a",
            spec={"title": "sess-a"},
            status={"title": "sess-a", "model": "local/fast"},
        ),
        _resource(
            session,
            "sess-b",
            spec={"title": "sess-b"},
            status={"title": "sess-b", "model": "local/slow"},
        ),
    )
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(*session_resources, *_models(tui_definitions)),
        resource_version=3,
    )
    assert app._kernel.context("local").session == ""

    app.show_session("sess-b")
    context = app._kernel.context("local")
    assert context.session == "sess-b"
    assert context.model == "local/slow"
    rows = project(TUI_MANIFEST, session, list(session_resources), context)[0].data[
        "rows"
    ]
    assert {row["name"]: row["current"] for row in rows} == {
        "sess-a": False,
        "sess-b": True,
    }

    async with app.run_test() as pilot:
        await pilot.pause()
        status = str(app.query_one("#status").render())
        assert "local / slow (echo-2)" in status
        assert "local / fast (echo-1)" not in status


async def test_mounted_tui_status_bar_shows_the_selected_model_before_the_first_turn(
    tui_definitions,
):
    """Startup with ``--model`` reports the run's selection before any turn
    lands in a ``Session`` resource; with no selection the model segment is
    absent instead of naming a configured model."""
    selected = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=_models(tui_definitions),
        resource_version=2,
    )
    selected.show_model("local/fast")
    async with selected.run_test() as pilot:
        await pilot.pause()
        status = str(selected.query_one("#status").render())
        assert "model local / fast (echo-1)" in status
        assert "echo-2" not in status

    unselected = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=_models(tui_definitions),
        resource_version=2,
    )
    async with unselected.run_test() as pilot:
        await pilot.pause()
        status = str(unselected.query_one("#status").render())
        assert "model" not in status
        assert "echo-1" not in status
        assert "echo-2" not in status


async def test_mounted_tui_renders_status_bar_overlay_and_notice(tui_definitions):
    profile = _def(tui_definitions, "Profile")
    resources = (
        *_models(tui_definitions),
        _resource(
            profile,
            "default",
            spec={"name": "default", "summary": "tools"},
            status={"current": True},
            version=1,
        ),
    )
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=resources,
        resource_version=3,
        action_keys={"approve": "y", "refuse": "n"},
        notice="welcome",
        status=(("model", "review"), ("ctx", "tok", "state")),
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app._mounted is True
        assert app.query_one("#transcript") is not None
        app.open_kind_surface("Model")
        app.set_overlay_filter("fast")
        assert [row.name for row in app.overlay_rows()] == ["local/fast"]
        app.show_notice("hello")
        await pilot.pause()
        surfaces = app.query_one("#surfaces").render()
        assert surfaces is not None
        status = app.query_one("#status").render()
        assert "model" not in str(status)


async def test_tui_slash_command_uses_command_resource_and_local_builtins(
    tui_definitions,
):
    command = _def(tui_definitions, "Command")
    bridge = Bridge()
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(
            _resource(
                command,
                "demo",
                spec={"name": "demo", "summary": "demo", "source": "plugin"},
            ),
        ),
        resource_version=1,
    )
    app._bridge = bridge
    async with app.run_test() as pilot:
        from textual.widgets import TextArea

        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "/demo hi there"
        app.action_submit_prompt()
        await pilot.pause()
    pending = [value for kind, value in bridge._pending if kind == "resource"]
    assert pending[-1].op == "action"
    assert pending[-1].kind == command.type
    assert pending[-1].name == "demo"
    assert pending[-1].action == "invoke"
    assert pending[-1].args == {"arguments": "hi there"}


def test_renderer_reads_plain_tool_body_and_its_format(tui_definitions):
    tool_call = _def(tui_definitions, "ToolCall")
    resource = _resource(
        tool_call,
        "c1",
        namespace="s1",
        spec={"session": "s1", "call": "c1", "tool": "edit", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "edit a.py",
            "meta": "+1",
            "detail": "",
            "body": "--- a\n+++ b\n+new",
            "failed": False,
            "duration": 0.2,
            "syntax": "diff",
        },
    )
    kernel = FrontKernel()
    kernel.apply_definitions(DefinitionFrame(runtime="r", definitions=tui_definitions))
    kernel.apply_snapshot(ResourceSnapshotFrame(runtime="r", resources=(resource,), resource_version=1))
    projected = kernel.views(runtime="r", surface="inline", kind=tool_call.type)[0]
    assert projected.view.data["body"] == "--- a\n+++ b\n+new"
    assert projected.view.data["format"] == "code"
    assert projected.view.data["syntax"] == "diff"
    assert projected.view.data["body"] == "--- a\n+++ b\n+new"


def test_turn_cancel_action_is_sent_through_the_resource_channel(tui_definitions):
    turn = _def(tui_definitions, "Turn")
    bridge = Bridge()
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(
            _resource(
                turn,
                "turn-1",
                namespace="s1",
                spec={},
                status={
                    "session": "s1",
                    "state": "streaming",
                    "model": "local/fast",
                    "started_at": 1.0,
                    "retry": {"reason": "", "attempt": 0},
                    "rounds": 0,
                    "model_calls": 1,
                    "tool_calls": 0,
                    "error": {"category": "", "text": ""},
                    "closing": False,
                },
            ),
        ),
        resource_version=1,
    )
    app._bridge = bridge
    assert app.submit_turn_cancel() is True
    pending = [value for kind, value in bridge._pending if kind == "resource"]
    assert pending[-1].op == "action"
    assert pending[-1].action == "cancel"
    assert pending[-1].kind == turn.type
    assert pending[-1].namespace == "s1"
    assert pending[-1].name == "turn-1"


async def test_tui_accumulates_streamed_reasoning_in_one_folded_block(
    tui_definitions,
):
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        app.show_reasoning("The")
        app.show_reasoning(" user")
        app.show_reasoning(" asked")
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "thinking · 14 chars" in text
        assert "The user asked" not in text
        app.action_toggle_detail()
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "The user asked" in text
        app.action_toggle_detail()
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "The user asked" not in text
        app.show_delta("Hello")
        app.show_delta(" world")
        app.finish_assistant("Hello world")
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert text.count("Hello world") == 1


async def test_tui_finish_assistant_replaces_the_live_block_by_identity(
    tui_definitions,
):
    """A notice or inline row landing between the last delta and the finish
    event must not be overwritten by the reply, and the stale partial live
    block must not stay behind in the transcript."""
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        app.show_delta("partial answer ")
        app.show_notice("a notice that lands mid-stream")
        app.finish_assistant("full final answer")
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "full final answer" in text
        assert "a notice that lands mid-stream" in text
        assert "partial answer" not in text

    empty = ChatApp(Bridge(), definitions=tui_definitions)
    async with empty.run_test() as pilot:
        empty.show_delta("partial ")
        empty.show_notice("notice two")
        empty.finish_assistant("")
        await pilot.pause()
        text = plain_text(empty.query_one("#transcript", Static).content, width=200)
        assert "notice two" in text
        assert "partial" not in text


async def test_overlay_keyboard_path_navigates_filters_activates_and_closes(tui_definitions):
    """An open overlay takes focus, walks rows, filters on typed text,
    activates the selected row and returns focus on escape."""
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=tui_definitions,
        resources=_models(tui_definitions),
        resource_version=2,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert app.focused is not None and app.focused.id == "prompt-editor"
        app.open_kind_surface("Model")
        await pilot.pause()
        assert app.focused is not None and app.focused.id == "overlay"
        assert app._overlay_selected == 0
        await pilot.press("down")
        await pilot.pause()
        assert app._overlay_selected == 1
        await pilot.press("up")
        await pilot.pause()
        assert app._overlay_selected == 0
        await pilot.press(*"slow")
        await pilot.pause()
        assert app._overlay_filter == "slow"
        assert [row.name for row in app.overlay_rows()] == ["local/slow"]
        rendered = plain_text(app.query_one("#overlay-text", Static).content, width=100)
        assert rendered.count("●") == 1
        assert "● local / slow (echo-2)" in rendered
        await pilot.press("enter")
        await pilot.pause()
        assert app._overlay is not None and app._overlay.view.component == "form"
        assert app.focused is not None and app.focused.id != "prompt-editor"
        await pilot.press(*"s1")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        pending = [value for kind, value in bridge._pending if kind == "resource"]
        assert pending and pending[-1].action == "select"
        assert pending[-1].name == "local/slow"
        assert pending[-1].args == {"session": "s1"}
        await pilot.press("escape")
        await pilot.pause()
        assert app._overlay is None
        assert app.focused is not None and app.focused.id == "prompt-editor"


async def test_approval_keys_answer_a_pending_bar_but_type_into_the_prompt(tui_definitions):
    """y answers a pending approval while the prompt editor is focused and is
    ordinary prompt text when no approval bar is up."""
    approval = _def(tui_definitions, "Approval")
    pending_bar = _resource(
        approval,
        "a1",
        namespace="s1",
        spec={
            "session": "s1",
            "call": "c1",
            "tool": "write_file",
            "preview": "write a.py",
            "facts": {"cwd": "/w", "read_only": False},
            "question": "write a.py?",
        },
        status={"decision": "pending"},
    )
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=tui_definitions,
        resources=(pending_bar,),
        resource_version=1,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.focused is not None and app.focused.id == "prompt-editor"
        await pilot.press("y")
        await pilot.pause()
        pending = [value for kind, value in bridge._pending if kind == "resource"]
        assert pending and pending[-1].action == "allow"
        assert pending[-1].kind == approval.type
        assert pending[-1].name == "a1"
        assert app.query_one("#prompt-editor", TextArea).text == ""

    quiet_bridge = Bridge()
    quiet = ChatApp.configured(keymap.default_bindings())(
        quiet_bridge, definitions=tui_definitions
    )
    async with quiet.run_test() as pilot:
        await pilot.pause()
        await pilot.press("y", "n", "a")
        await pilot.pause()
        assert quiet.query_one("#prompt-editor", TextArea).text == "yna"
        assert not [value for kind, value in quiet_bridge._pending if kind == "resource"]


async def test_approval_refusal_with_note_opens_a_form_while_n_submits_bare_deny(
    tui_definitions,
):
    """``n`` submits ``deny`` with no arguments; ``N`` opens the deny form and
    submits it with the typed note."""
    approval = _def(tui_definitions, "Approval")
    pending_bar = _resource(
        approval,
        "a1",
        namespace="s1",
        spec={
            "session": "s1",
            "call": "c1",
            "tool": "write_file",
            "preview": "write a.py",
            "facts": {"cwd": "/w", "read_only": False},
            "question": "write a.py?",
        },
        status={"decision": "pending"},
    )
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=tui_definitions,
        resources=(pending_bar,),
        resource_version=1,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        pending = [value for kind, value in bridge._pending if kind == "resource"]
        assert pending and (pending[-1].action, pending[-1].args) == ("deny", {})
        assert app._overlay is None

    note_bridge = Bridge()
    noted = ChatApp.configured(keymap.default_bindings())(
        note_bridge,
        definitions=tui_definitions,
        resources=(pending_bar,),
        resource_version=1,
    )
    async with noted.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("N")
        await pilot.pause()
        assert noted._overlay is not None
        assert noted._overlay.view.component == "form"
        assert noted._form_action == "deny"
        assert noted._form_target == ("s1", "a1")
        await _type(pilot, "use the read_file tool")
        await pilot.press("enter")
        await pilot.pause()
        pending = [value for kind, value in note_bridge._pending if kind == "resource"]
        assert pending and (pending[-1].action, pending[-1].args) == (
            "deny",
            {"note": "use the read_file tool"},
        )


async def test_pending_approval_renders_one_surface_with_one_preview_and_hints(
    tui_definitions,
):
    """A pending approval is owned by the docked bar: the preview and action
    hints appear there once, and no inbox card duplicates them."""
    approval = _def(tui_definitions, "Approval")
    pending = _resource(
        approval,
        "a1",
        namespace="s1",
        spec={
            "session": "s1",
            "call": "c1",
            "tool": "run_command",
            "preview": "run_command · rm -rf build/",
            "facts": {"cwd": "/w", "read_only": False},
            "question": "run_command · rm -rf build/",
        },
        status={"decision": "pending"},
    )
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(pending,),
        resource_version=1,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert surfaces.count("rm -rf build/") == 1
        assert surfaces.count("allow (y)") == 1
        assert surfaces.count("deny (n)") == 1
        assert surfaces.count("always (a)") == 1
        assert "decision:" not in surfaces
        assert "run_command" in surfaces


async def test_settled_approval_leaves_the_bar_and_shows_no_duplicate_surface(
    tui_definitions,
):
    """Once the decision is recorded the bar is gone; no inbox card or
    transcript line repeats the approval question."""
    approval = _def(tui_definitions, "Approval")
    settled = _resource(
        approval,
        "a1",
        namespace="s1",
        spec={
            "session": "s1",
            "call": "c1",
            "tool": "write_file",
            "preview": "write_file · a.py",
            "facts": {"cwd": "/w", "read_only": False},
            "question": "write_file · a.py",
        },
        status={"decision": "allowed"},
    )
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(settled,),
        resource_version=1,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "a.py" not in surfaces
        assert "allow (y)" not in surfaces


async def test_tui_hides_inspector_until_opened_and_closes_overlays(tui_definitions):
    usage_def = _def(tui_definitions, "SessionUsage")
    usage = _resource(
        usage_def,
        "usage",
        namespace="s1",
        status={
            "session": "s1",
            "input_tokens": 40,
            "output_tokens": 6,
            "last_input_tokens": 12,
            "peak_input_tokens": 12,
            "context_window": 100,
            "headroom": 88,
            "calls": 1,
        },
    )
    app = ChatApp(
        Bridge(),
        definitions=tui_definitions,
        resources=(usage,),
        resource_version=1,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "peak input" not in surfaces
        app.action_open_detail()
        await pilot.pause()
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "peak input" in surfaces
        app.open_kind_surface("SessionUsage")
        app.action_close_commands()
        await pilot.pause()
        assert app._overlay is None


def test_inline_tool_body_is_hidden_and_inspector_keeps_full_body(
    tui_definitions,
):
    tool_call = _def(tui_definitions, "ToolCall")
    resource = _resource(
        tool_call,
        "c1",
        namespace="s1",
        spec={"session": "s1", "call": "c1", "tool": "read_file", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "read README.md",
            "meta": "3 lines",
            "detail": "",
            "body": "first line\nsecond line\nthird line",
            "failed": False,
            "duration": 0.1,
            "syntax": "plain",
        },
    )
    kernel = FrontKernel()
    kernel.apply_definitions(
        DefinitionFrame(runtime="r", definitions=tui_definitions)
    )
    kernel.apply_snapshot(
        ResourceSnapshotFrame(runtime="r", resources=(resource,), resource_version=1)
    )
    inline = kernel.views(runtime="r", surface="inline", kind=tool_call.type)[0]
    preview = plain_text(render_inline(inline.view), width=200)
    assert "read README.md" in preview
    assert "3 lines" in preview
    assert "first line" not in preview
    assert "third line" not in preview
    inspector = kernel.views(runtime="r", surface="inspector", kind=tool_call.type)[0]
    full = plain_text(render_inspector(inspector.view), width=200)
    assert "second line" in full
    assert "third line" in full


async def test_inline_resources_flow_into_transcript_and_update_in_place(
    tui_definitions,
):
    tool_call = _def(tui_definitions, "ToolCall")
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        app.show_assistant("before the tool")
        running = _resource(
            tool_call,
            "c1",
            namespace="s1",
            spec={"session": "s1", "call": "c1", "tool": "read_file", "args": {}},
            status={
                "phase": "running",
                "headline": "read README.md",
                "meta": "running",
                "detail": "",
                "body": "first\nsecond",
                "failed": False,
                "duration": 0.1,
                "syntax": "plain",
            },
            version=2,
        )
        app.on_resource_event(
            ResourceEvent(op="added", resource=running, resource_version=2)
        )
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "before the tool" in text
        assert text.index("before the tool") < text.index("tool read README.md")
        assert "tool read README.md" not in surfaces
        done = _resource(
            tool_call,
            "c1",
            namespace="s1",
            spec={"session": "s1", "call": "c1", "tool": "read_file", "args": {}},
            status={
                "phase": "succeeded",
                "headline": "read README.md",
                "meta": "1 line",
                "detail": "",
                "body": "first\nsecond",
                "failed": False,
                "duration": 0.2,
                "syntax": "plain",
            },
            version=3,
        )
        app.on_resource_event(
            ResourceEvent(op="modified", resource=done, resource_version=3)
        )
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert text.count("tool read README.md") == 1
        assert "1 line" in text
        assert "running" not in text


async def test_tui_restart_assistant_removes_the_discarded_live_block(tui_definitions):
    """A retry after a discarded attempt drops the live block that attempt
    grew, so the accepted reply's block stands alone."""
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        app.show_delta("old attempt ")
        app.show_delta("<tool_call>x</tool_call>")
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "<tool_call>x</tool_call>" in text

        app.restart_assistant()
        await pilot.pause()
        assert app._live_text == ""
        assert app._live_block is None
        assert app._transcript_blocks == []
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "<tool_call>" not in text

        app.show_delta("done")
        app.finish_assistant("done")
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert text.count("done") == 1
        assert "old attempt" not in text
        assert "<tool_call>" not in text


async def test_tui_restart_assistant_removes_the_discarded_reasoning(tui_definitions):
    """A retry drops the discarded attempt's reasoning blocks and export
    entries too, while a committed reply keeps its reasoning."""
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        app.show_reasoning("committed thinking")
        app.show_delta("kept answer")
        app.finish_assistant("kept answer")

        app.show_reasoning("refused thinking")
        app.show_delta("refused body ")
        app.show_reasoning("refused again")
        app.restart_assistant()

        app.show_reasoning("reasoning only")
        app.restart_assistant()
        await pilot.pause()

        reasoning = [
            entry["text"]
            for entry in app._export_entries
            if entry["role"] == "reasoning"
        ]
        assert reasoning == ["committed thinking"]
        assert app._reasoning_entries[-1]["text"] == "committed thinking"
        app.action_toggle_detail()
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "committed thinking" in text
        assert "refused" not in text
        assert "reasoning only" not in text

        app.show_reasoning("retry thinking")
        app.show_delta("retry answer")
        app.finish_assistant("retry answer")
        assert [entry["text"] for entry in app._export_entries if entry["role"] == "reasoning"] == [
            "committed thinking",
            "retry thinking",
        ]


def _dispatch(app: ChatApp, event: Event) -> None:
    """Deliver one loop event through the shared mapping, as ChatUI does."""
    for name, args in event_actions(event):
        getattr(app, name)(*args)


async def test_tui_live_block_discards_unparsed_tool_call_attempt(tui_definitions):
    """The RETRY boundary drops the discarded attempt's live block, so the
    accepted reply's block stands alone in the transcript."""
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        _dispatch(
            app,
            Event(kind=EventKind.TURN_STARTED, detail={"session": "s", "model": "m"}),
        )
        _dispatch(
            app,
            Event(
                kind=EventKind.ASSISTANT_DELTA,
                detail={"text": "Let me read the file: "},
            ),
        )
        _dispatch(
            app,
            Event(
                kind=EventKind.ASSISTANT_DELTA,
                detail={"text": "<tool_call>read_file</tool_call>"},
            ),
        )
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "<tool_call>read_file</tool_call>" in text

        _dispatch(
            app,
            Event(
                kind=EventKind.RETRY,
                detail={"reason": "unparsed_tool_call", "attempt": "1"},
            ),
        )
        _dispatch(
            app,
            Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "done"}),
        )
        _dispatch(
            app,
            Event(
                kind=EventKind.ASSISTANT_FINISHED,
                detail={"reply": "done", "model": "m"},
            ),
        )
        _dispatch(
            app,
            Event(kind=EventKind.TURN_FINISHED, detail={"reply": "done"}),
        )
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert text.count("done") == 1
        assert "<tool_call>" not in text
        assert "Let me read the file" not in text


async def test_tui_live_block_discards_finish_gate_rejection(tui_definitions):
    """A finish-gate retry's rejected candidate is dropped from the live
    block; the accepted reply never merges with it."""
    app = ChatApp(Bridge(), definitions=tui_definitions)
    async with app.run_test() as pilot:
        _dispatch(
            app,
            Event(kind=EventKind.TURN_STARTED, detail={"session": "s", "model": "m"}),
        )
        _dispatch(
            app,
            Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "an answer"}),
        )
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "an answer" in text

        _dispatch(
            app,
            Event(
                kind=EventKind.RETRY,
                detail={"reason": "finish_gate", "attempt": "1"},
            ),
        )
        _dispatch(
            app,
            Event(
                kind=EventKind.ASSISTANT_DELTA,
                detail={"text": "an answer with a source"},
            ),
        )
        _dispatch(
            app,
            Event(
                kind=EventKind.ASSISTANT_FINISHED,
                detail={"reply": "an answer with a source", "model": "m"},
            ),
        )
        _dispatch(
            app,
            Event(
                kind=EventKind.TURN_FINISHED,
                detail={"reply": "an answer with a source"},
            ),
        )
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert text.count("an answer with a source") == 1
        assert "an answer" not in text.replace("an answer with a source", "")


async def _type(pilot, text: str) -> None:
    for char in text:
        await pilot.press("space" if char == " " else char)
    await pilot.pause()


async def test_slash_completion_filters_and_tab_completes(tui_definitions):
    """Typing ``/mo`` opens the command completion list from the ``Command``
    catalogue and Tab accepts the selected ``/model`` entry."""
    command = _def(tui_definitions, "Command")
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=tui_definitions,
        resources=(
            _resource(
                command,
                "model",
                spec={"name": "model", "summary": "switch the model", "source": "runtime"},
            ),
            _resource(
                command,
                "compact",
                spec={"name": "compact", "summary": "fold old turns", "source": "runtime"},
            ),
        ),
        resource_version=1,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _type(pilot, "/mo")
        completion = plain_text(app.query_one("#completion", Static).content, width=120)
        assert "/model" in completion
        assert "/compact" not in completion
        await pilot.press("tab")
        await pilot.pause()
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.text == "/model "
        assert plain_text(app.query_one("#completion", Static).content, width=120).strip() == ""
        assert not [value for kind, value in bridge._pending if kind == "line"]


async def test_multiline_prompt_ctrl_j_newline_then_enter_submits(tui_definitions):
    """``ctrl+j`` inserts a newline in the prompt without submitting, and
    Enter sends the whole multi-line text once."""
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge, definitions=tui_definitions
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _type(pilot, "first")
        await pilot.press("ctrl+j")
        await _type(pilot, "second")
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.text == "first\nsecond"
        assert not [value for kind, value in bridge._pending if kind == "line"]
        await pilot.press("enter")
        await pilot.pause()
        assert editor.text == ""
        assert [value for kind, value in bridge._pending if kind == "line"] == [
            "first\nsecond"
        ]


async def test_export_command_writes_transcript_markdown(tui_definitions, tmp_path):
    """``/export <path>`` writes the transcript as Markdown and confirms it
    without forwarding the line to the driver."""
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge, definitions=tui_definitions
    )
    target = tmp_path / "exported.md"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.show_user("hello export")
        app.show_assistant("**reply**")
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = f"/export {target}"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        transcript = plain_text(app.query_one("#transcript", Static).content, width=200)
        assert "exported transcript to" in transcript
    written = target.read_text(encoding="utf-8")
    assert "hello export" in written
    assert "**reply**" in written
    assert not [value for kind, value in bridge._pending if kind == "line"]


@pytest.mark.posix_only
def test_export_transcript_creates_a_private_file(tmp_path):
    """Transcripts carry operator messages: the file is created 0600 despite the
    umask, and a pre-existing group/world-readable file is tightened."""
    umask = os.umask(0o022)
    try:
        app = ChatApp(Bridge())
        app.show_user("secret question")
        app.show_assistant("secret answer")
        path = tmp_path / "exported.md"
        written, _message = app.export_transcript(str(path))
        assert written == path
        assert path.read_text(encoding="utf-8")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

        path.chmod(0o644)
        app.export_transcript(str(path))
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    finally:
        os.umask(umask)


async def test_changes_command_and_ctrl_g_open_change_review(tui_definitions):
    """``/changes`` and ``ctrl+g`` open the change review listing the projected
    ``Change`` items with the selected diff below; ``alt+down`` selects the
    next inspector item."""
    change = _def(tui_definitions, "Change")
    resources = (
        _resource(
            change,
            "change-1",
            namespace="s1",
            spec={
                "session": "s1",
                "path": "a.py",
                "verb": "edited",
                "added": 1,
                "removed": 1,
                "patch": "--- a/a.py\n+++ b/a.py\n-old\n+new",
                "order": 1,
            },
            status={"turn": "1"},
        ),
        _resource(
            change,
            "change-2",
            namespace="s1",
            spec={
                "session": "s1",
                "path": "b.py",
                "verb": "created",
                "added": 2,
                "removed": 0,
                "patch": "--- a/b.py\n+++ b/b.py\n+x\n+y",
                "order": 2,
            },
            status={"turn": "1"},
        ),
    )
    app = ChatApp.configured(keymap.default_bindings())(
        Bridge(),
        definitions=tui_definitions,
        resources=resources,
        resource_version=2,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "/changes"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._inspector_open is True
        assert app._inspector_kind is not None
        assert app._inspector_kind.rsplit("/", 1)[-1] == "Change"
        assert app._detail_target == 0
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "a.py" in surfaces and "+new" in surfaces
        await pilot.press("alt+down")
        await pilot.pause()
        assert app._detail_target == 1
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "b.py" in surfaces and "+x" in surfaces
        app.action_open_detail()
        await pilot.pause()
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert app._inspector_open is True
        assert app._inspector_kind is not None
        assert app._inspector_kind.rsplit("/", 1)[-1] == "Change"
        assert "a.py" in plain_text(app.query_one("#surfaces", Static).content, width=200)


# --- workflow surfaces and status feedback -------------------------------------


async def _flow_defs(tui_definitions, *extras):
    out = list(tui_definitions)
    for key, cls in extras:
        out.extend(
            load_plugin_resources(PluginSource(key=key, cls=cls, version="0.1.0")).definitions
        )
    return tuple(out)


def _by_kind(defs):
    return {item.kind: item for item in defs}


def _intents(bridge: Bridge):
    return [value for kind, value in bridge._pending if kind == "resource"]


def _lines(bridge: Bridge):
    return [value for kind, value in bridge._pending if kind == "line"]


def test_manifest_projection_turn_retry_compacting_and_result_level(
    tui_definitions,
):
    from coco.agent.presentation import (
        ProjectionContext,
        project,
        result_message,
        result_tone,
    )

    by_kind = _by_kind(tui_definitions)
    retrying = _resource(
        by_kind["Turn"],
        "turn-1",
        namespace="s1",
        status={
            "session": "s1",
            "state": "retrying",
            "model": "local/fast",
            "started_at": 1.0,
            "retry": {"reason": "rate_limit", "attempt": 2},
            "rounds": 0,
            "model_calls": 1,
            "tool_calls": 0,
            "error": {"category": "", "text": ""},
            "closing": False,
        },
    )
    retry_view = next(
        view
        for view in project(TUI_MANIFEST, by_kind["Turn"], [retrying], ProjectionContext())
        if view.view == "retrying"
    )
    assert retry_view.surface == "status"
    assert retry_view.data["value"] == "retrying · rate_limit · #2"
    assert retry_view.data["tone"] == "warning"

    failed = _resource(
        by_kind["Turn"],
        "turn-2",
        namespace="s1",
        status={
            "session": "s1",
            "state": "error",
            "model": "local/fast",
            "started_at": 1.0,
            "retry": {"reason": "", "attempt": 0},
            "rounds": 0,
            "model_calls": 1,
            "tool_calls": 0,
            "error": {"category": "provider", "text": "boom"},
            "closing": False,
        },
    )
    failed_view = next(
        view
        for view in project(TUI_MANIFEST, by_kind["Turn"], [failed], ProjectionContext())
        if view.view == "failed"
    )
    assert failed_view.data["value"] == "error · provider"
    assert failed_view.data["tone"] == "error"

    session = _resource(
        by_kind["Session"],
        "s1",
        spec={"title": "chat"},
        status={
            "title": "chat",
            "updated": None,
            "turns": 1,
            "project": {"key": "", "root": "", "name": ""},
            "cwd": "",
            "model": "local/fast",
            "compacting": True,
        },
    )
    session_views = project(
        TUI_MANIFEST, by_kind["Session"], [session], ProjectionContext()
    )
    compacting = next(view for view in session_views if view.view == "compacting")
    assert compacting.surface == "status"
    assert compacting.data["label"] == "compacting"
    assert compacting.data["tone"] == "warning"
    overlay = next(view for view in session_views if view.view == "list")
    assert [action["name"] for action in overlay.data["row_actions"]] == [
        "open",
        "rename",
        "delete",
    ]

    for active, tone in ((True, "accent"), (False, "muted")):
        item = _resource(
            by_kind["StatusItem"],
            "auto-review",
            spec={"id": "auto-review", "value": "on" if active else "off", "active": active},
            status={"id": "auto-review", "value": "on" if active else "off", "active": active},
        )
        status = project(TUI_MANIFEST, by_kind["StatusItem"], [item], ProjectionContext())[0]
        assert status.data["tone"] == tone

    assert result_message(CommandResult(level="warning", text="careful")) == "careful"
    assert result_tone(CommandResult(level="warning", text="careful")) == "warning"
    assert result_tone(CommandResult(level="error", text="bad")) == "error"
    assert result_tone(CommandResult(level="info", text="ok")) == "accent"


async def test_session_overlay_rename_new_and_active_delete_lifecycle(tui_definitions):
    by_kind = _by_kind(tui_definitions)
    active = _resource(
        by_kind["Session"],
        "s1",
        spec={"title": "first"},
        status={
            "title": "first",
            "updated": None,
            "turns": 1,
            "project": {"key": "", "root": "", "name": ""},
            "cwd": "",
            "model": "local/fast",
            "compacting": False,
            "current": True,
        },
    )
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=tui_definitions,
        resources=(active,),
        resource_version=2,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.open_kind_surface("Session")
        await pilot.pause()
        assert [a["name"] for a in app.overlay_actions()] == [
            "open",
            "rename",
            "delete",
            "new",
        ]
        # Tab twice selects rename; Enter opens the form.
        await pilot.press("tab", "tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._overlay is not None
        assert app._overlay.view.component == "form"
        assert app._form_action == "rename"
        assert app._form_target == ("", "s1")
        await _type(pilot, "renamed")
        await pilot.press("enter")
        await pilot.pause()
        rename = _intents(bridge)[-1]
        assert (rename.action, rename.name, rename.args) == (
            "rename",
            "s1",
            {"title": "renamed"},
        )
        app.show_intent_reply("r1", IntentReply(request_id="r1", ok=True), rename)
        await pilot.pause()

        # New is a kind-level action reachable from the overlay action bar.
        app.open_kind_surface("Session")
        await pilot.pause()
        for _ in range(4):
            await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        created = _intents(bridge)[-1]
        assert (created.action, created.namespace, created.name) == ("new", "", "")
        app.show_intent_reply("r2", IntentReply(request_id="r2", ok=True), created)
        await pilot.pause()

        # Deleting the active session follows the /new lifecycle.
        app.open_kind_surface("Session")
        await pilot.pause()
        for _ in range(3):
            await pilot.press("tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        delete = _intents(bridge)[-1]
        assert (delete.action, delete.name) == ("delete", "s1")
        app.show_intent_reply("r3", IntentReply(request_id="r3", ok=True), delete)
        await pilot.pause()
        assert _lines(bridge)[-1] == "/new"


async def test_model_set_effort_provider_overlay_and_skill_check_paths(
    tui_definitions,
):
    from coco.skill import Skills
    from coco.tools.builtin import CodingTools

    defs = await _flow_defs(tui_definitions, ("tools", CodingTools), ("skill", Skills))
    by_kind = _by_kind(defs)
    model = _resource(
        by_kind["Model"],
        "local/fast",
        spec={
            "provider": "local",
            "name": "fast",
            "wire_id": "echo-1",
            "type": "echo",
            "params": {},
            "meta": {},
        },
    )
    provider = _resource(
        by_kind["Provider"],
        "local",
        spec={
            "name": "local",
            "type": "echo",
            "url": "",
            "secret_name": "",
            "timeout": None,
            "extra_body": {},
            "models": [],
            "layer": "user",
        },
    )
    skill = _resource(
        by_kind["Skill"],
        "pdf",
        spec={
            "name": "pdf",
            "description": "PDF",
            "path": "/s/pdf",
            "source_dir": "/s",
            "warnings": [],
            "unchecked": False,
        },
        status={
            "name": "pdf",
            "description": "PDF",
            "path": "/s/pdf",
            "source_dir": "/s",
            "warnings": [],
            "unchecked": False,
        },
    )
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=defs,
        resources=(model, provider, skill),
        resource_version=3,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # Model overlay: Tab selects set-effort, which opens a form whose
        # required level is validated locally.
        app.open_kind_surface("Model")
        await pilot.pause()
        assert [a["name"] for a in app.overlay_actions()] == ["select", "set-effort"]
        await pilot.press("tab", "tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._form_action == "set-effort"
        await pilot.press("enter")
        await pilot.pause()
        assert app._form_field_error == "level"
        assert _intents(bridge) == []
        await _type(pilot, "high")
        await pilot.press("enter")
        await pilot.pause()
        effort = _intents(bridge)[-1]
        assert (effort.action, effort.name, effort.args) == (
            "set-effort",
            "local/fast",
            {"level": "high"},
        )
        app.close_surface()
        await pilot.pause()

        # Provider overlay opens from a slash command; add-provider is kind-level.
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "/providers"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._overlay is not None
        assert app._overlay.view.kind == by_kind["Provider"].type
        assert [a["name"] for a in app.overlay_actions()] == [
            "add-model",
            "add-provider",
        ]
        await pilot.press("tab", "tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._form_action == "add-provider"
        assert app._form_target == ("", "")
        await pilot.press("escape")
        await pilot.pause()

        # Skill overlay: check is the kind-level action.
        editor.text = "/skills"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._overlay is not None
        assert app._overlay.view.kind == by_kind["Skill"].type
        assert [a["name"] for a in app.overlay_actions()] == ["load", "check"]
        await pilot.press("tab", "tab")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        check = _intents(bridge)[-1]
        assert (check.action, check.namespace, check.name) == ("check", "", "")


async def test_task_stop_key_and_status_retry_compacting_feedback(tui_definitions):
    from coco.tools.builtin import CodingTools

    defs = await _flow_defs(tui_definitions, ("tools", CodingTools))
    by_kind = _by_kind(defs)
    task = _resource(
        by_kind["Task"],
        "t1",
        spec={"command": "sleep 1", "cwd": "/w", "session": "s1"},
        status={
            "state": "running",
            "exit_code": None,
            "started_at": 1.0,
            "finished_at": None,
            "log_tail": "task-log-tail",
        },
    )
    session = _resource(
        by_kind["Session"],
        "s1",
        spec={"title": "chat"},
        status={
            "title": "chat",
            "updated": None,
            "turns": 1,
            "project": {"key": "", "root": "", "name": ""},
            "cwd": "",
            "model": "local/fast",
            "compacting": True,
        },
    )
    turn = _resource(
        by_kind["Turn"],
        "turn-1",
        namespace="s1",
        status={
            "session": "s1",
            "state": "retrying",
            "model": "local/fast",
            "started_at": 1.0,
            "retry": {"reason": "rate_limit", "attempt": 2},
            "rounds": 0,
            "model_calls": 1,
            "tool_calls": 0,
            "error": {"category": "", "text": ""},
            "closing": False,
        },
    )
    bridge = Bridge()
    app = ChatApp.configured(keymap.default_bindings())(
        bridge,
        definitions=defs,
        resources=(task, session, turn),
        resource_version=3,
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        status = plain_text(app.query_one("#status", Static).content, width=200)
        assert "state retrying · rate_limit · #2" in status
        assert "compacting on" in status
        surfaces = plain_text(app.query_one("#surfaces", Static).content, width=200)
        assert "stop (ctrl+x)" in surfaces
        # ctrl+x stops the running task through the resource action channel.
        await pilot.press("ctrl+x")
        await pilot.pause()
        stop = _intents(bridge)[-1]
        assert (stop.action, stop.kind, stop.name) == (
            "stop",
            by_kind["Task"].type,
            "t1",
        )
        # An error result is styled by its CommandResult level.
        app.show_intent_reply(
            "r",
            IntentReply(
                request_id="r",
                ok=True,
                result=CommandResult(level="warning", text="careful"),
            ),
            ResourceIntent(op="action", kind="p/K", action="a"),
        )
        await pilot.pause()
        assert app._transcript_blocks[-1].renderable.style == "yellow"
