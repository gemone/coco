"""Session and runtime resource kinds: definitions, controllers and projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

import anyio
import coco.sessions as sessions_module
import msgspec
import pytest
from conftest import TEST_PROFILE, assembly, entry, set_up

from coco.agent.capabilities import Loop
from coco.agent.loop import AgentLoop
from coco.api.assembly import PluginSource
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.errors import ActionRejected
from coco.api.hooks import hookimpl
from coco.api.models import Event, EventKind, Message, Provenance, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import Delta, DeltaKind, ModelSpec
from coco.compaction import Compaction
from coco.agent.presentation import ProjectionContext, project
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.api.resources import (
    ActionResult,
    IntentReply,
    ObjectMeta,
    Resource,
    ResourceDefinition,
    ResourceIntent,
)
from coco.api.sessions import Sessions
from coco.api.tasks import (
    TASK_FINISHED,
    TASK_STARTED,
    TASK_UPDATED,
    TaskInfo,
)
from coco.api.tools import Tool, ToolPlugin
from coco.core.bus import EventBus
from coco.core.resolve import solve
from coco.core.resources.definitions import load_plugin_resources
from coco.sessions import SessionStore
from coco.tools.builtin import CodingTools
from coco.tools.views import ToolDisplay, ToolDisplaySpec
from coco.tools.resources import TaskController

pytestmark = pytest.mark.anyio


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """Every coco home relocated under the test's tmp directory."""
    for name, key in (
        ("config", "COCO_CONFIG_HOME"),
        ("state", "COCO_STATE_HOME"),
        ("data", "COCO_DATA_HOME"),
    ):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    return tmp_path


async def wait_until(predicate: Any, *, timeout: float = 3.0) -> Any:
    """Poll until ``predicate`` is truthy or the deadline expires."""
    with anyio.fail_after(timeout):
        while True:
            value = predicate()
            if value:
                return value
            await anyio.sleep(0.01)


def definitions_of(key: str, cls: type) -> dict[str, ResourceDefinition]:
    loaded = load_plugin_resources(
        PluginSource(key=key, cls=cls, version="0.1.0")
    )
    return {definition.kind: definition for definition in loaded.definitions}


def all_definitions() -> dict[str, ResourceDefinition]:
    merged: dict[str, ResourceDefinition] = {}
    merged.update(definitions_of("sessions", SessionStore))
    merged.update(definitions_of("agent-loop", AgentLoop))
    merged.update(definitions_of("tools", CodingTools))
    return merged


# --- definitions and projection -----------------------------------------------


def test_catalog_definitions_declare_scope_retention_views_and_actions():
    defs = all_definitions()
    assert {
        "Session",
        "Turn",
        "Approval",
        "ToolCall",
        "Change",
        "Task",
        "SessionUsage",
        "UsageRecord",
    } <= set(defs)
    expected_scope = {
        "Session": ("assembly", "ephemeral"),
        "Turn": ("session", "ephemeral"),
        "Approval": ("session", "ephemeral"),
        "ToolCall": ("session", "ephemeral"),
        "Change": ("session", "ephemeral"),
        "Task": ("assembly", "ephemeral"),
        "SessionUsage": ("session", "ephemeral"),
        "UsageRecord": ("session", "ephemeral"),
    }
    for kind, pair in expected_scope.items():
        assert (defs[kind].scope, defs[kind].retention) == pair, kind
    assert {a.name for a in defs["Session"].actions} == {
        "open",
        "new",
        "rename",
        "delete",
        "fork",
    }
    new = defs["Session"].action("new")
    assert new is not None and new.kind_level
    assert {a.name for a in defs["Turn"].actions} == {"cancel"}
    assert {a.name for a in defs["Approval"].actions} == {
        "allow",
        "deny",
        "always",
    }
    assert {a.name for a in defs["Task"].actions} == {"stop"}
    assert defs["ToolCall"].actions == ()
    # Definitions are field-only; UI manifests own the inbox declarations.
    for kind in defs:
        assert not hasattr(defs[kind], "views")
    assert any(
        view.surface == "inbox"
        for view in TUI_MANIFEST.views_for(defs["Task"].type)
    )
    assert not any(
        view.surface == "inbox"
        for view in TUI_MANIFEST.views_for(defs["Approval"].type)
    ), "the approval bar owns a pending decision; no inbox duplicate"
    turn_inbox = [
        view
        for view in TUI_MANIFEST.views_for(defs["Turn"].type)
        if view.surface == "inbox"
    ]
    assert len(turn_inbox) == 1
    condition = turn_inbox[0].when
    assert condition is not None
    assert condition.path == "status.state"
    assert condition.equals == "error"
    # Turn carries active state only; streaming prose never enters its schema.
    turn_spec = {field.name for field in defs["Turn"].schema.spec}
    turn_status = {field.name for field in defs["Turn"].schema.status}
    assert turn_spec == set()
    assert {
        "session",
        "state",
        "model",
        "started_at",
        "retry",
        "rounds",
        "model_calls",
        "tool_calls",
        "error",
        "closing",
    } <= turn_status
    assert "text" not in turn_spec and "reply" not in turn_status
    # Scope/retention pairs the loader enforces are the PRD's table.
    assert "compacting" in {
        field.name for field in defs["Session"].schema.status
    }
    assert {"command", "cwd", "session"} <= {
        field.name for field in defs["Task"].schema.spec
    }
    assert {"state", "exit_code", "started_at", "finished_at", "log_tail"} <= {
        field.name for field in defs["Task"].schema.status
    }


def test_projection_of_tool_call_view():
    defs = all_definitions()
    tool_call = Resource(
        kind=defs["ToolCall"].type,
        metadata=ObjectMeta(namespace="s1", name="c1", resource_version=2),
        spec={"session": "s1", "call": "c1", "tool": "edit_file", "args": {"path": "a.py"}},
        status={
            "phase": "succeeded",
            "headline": "edit a.py",
            "meta": "+1 -1",
            "detail": "one change",
            "body": "--- a\n+++ b\n+new",
            "failed": False,
            "duration": 0.25,
            "syntax": "diff",
        },
    )
    context = ProjectionContext(session="s1", model="m", profile="p")
    view = project(TUI_MANIFEST, defs["ToolCall"], [tool_call], context)[0]
    assert view.surface == "inline"
    assert view.data["headline"] == "edit a.py"
    assert view.data["body"] == "--- a\n+++ b\n+new"
    assert view.data["format"] == "code"
    assert view.data["syntax"] == "diff"
    assert view.data["failed"] is False
    assert view.data["duration"] == 0.25


def test_session_list_marks_only_the_active_session_current():
    defs = all_definitions()
    sessions = [
        Resource(
            kind=defs["Session"].type,
            metadata=ObjectMeta(namespace="sessions", name=name, resource_version=1),
            spec={"title": name},
            status={"title": name, "model": model},
        )
        for name, model in (
            ("sess-a", "local/fast"),
            ("sess-b", "local/slow"),
            ("sess-c", "local/fast"),
        )
    ]
    context = ProjectionContext(session="sess-b", model="local/fast")
    rows = project(TUI_MANIFEST, defs["Session"], sessions, context)[0].data["rows"]
    assert {row["name"]: row["current"] for row in rows} == {
        "sess-a": False,
        "sess-b": True,
        "sess-c": False,
    }

    catalog = {
        definition.kind: definition
        for definition in load_plugin_resources(
            PluginSource(key="agent-loop", cls=AgentLoop, version="0.1.0")
        ).definitions
    }
    model = Resource(
        kind=catalog["Model"].type,
        metadata=ObjectMeta(name="local/fast", resource_version=1),
        spec={"provider": "local", "name": "fast", "wire_id": "echo-1", "type": "echo"},
    )
    profiles = [
        Resource(
            kind=catalog["Profile"].type,
            metadata=ObjectMeta(name=name, resource_version=1),
            spec={"name": name, "summary": ""},
            status={"current": name == "code"},
        )
        for name in ("default", "code")
    ]
    model_rows = project(
        TUI_MANIFEST, catalog["Model"], [model], context
    )[0].data["rows"]
    assert [row["current"] for row in model_rows] == [True]
    profile_rows = project(
        TUI_MANIFEST,
        catalog["Profile"],
        profiles,
        ProjectionContext(profile="code"),
    )[0].data["rows"]
    assert {row["name"]: row["current"] for row in profile_rows} == {
        "code": True,
        "default": False,
    }


def test_task_and_approval_inbox_views_project_the_declared_surface():
    defs = all_definitions()
    approval = Resource(
        kind=defs["Approval"].type,
        metadata=ObjectMeta(namespace="s1", name="a1", resource_version=1),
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
    views = project(TUI_MANIFEST, defs["Approval"], [approval], ProjectionContext())
    surfaces = {view.surface: view for view in views}
    assert set(surfaces) == {"bar", "inspector"}
    assert [action["name"] for action in surfaces["bar"].data["actions"]] == [
        "allow",
        "deny",
        "always",
    ]
    resolved = Resource(
        kind=approval.kind,
        metadata=approval.metadata,
        spec=approval.spec,
        status={"decision": "allowed"},
    )
    surfaces = {
        view.surface: view
        for view in project(
            TUI_MANIFEST, defs["Approval"], [resolved], ProjectionContext()
        )
    }
    assert "bar" not in surfaces, "resolved approvals leave the bar"
    assert surfaces["inspector"].surface == "inspector"
    task = Resource(
        kind=defs["Task"].type,
        metadata=ObjectMeta(namespace="", name="t1", resource_version=1),
        spec={"command": "pytest -q", "cwd": "/w", "session": "s1"},
        status={
            "state": "failed",
            "exit_code": 1,
            "started_at": 10.0,
            "finished_at": 12.0,
            "log_tail": "boom",
        },
    )
    task_views = project(TUI_MANIFEST, defs["Task"], [task], ProjectionContext())
    incoming = [view for view in task_views if view.surface == "inbox"]
    assert len(incoming) == 1
    assert incoming[0].data["category"] == "failed"


# --- session controller --------------------------------------------------------


async def test_session_resources_project_store_and_actions(homes):
    seen: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx: Context) -> None:
            async def handler(event: Event) -> None:
                seen.append(event)

            ctx.subscribe(handler, name="audit-session-resources")

    found = {"sessions": entry("sessions", SessionStore), "audit": entry("audit", Audit)}
    app = AppConfig()
    plan = solve(list(found), found, app, TEST_PROFILE)
    bus = EventBus()

    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        store = ctx.select(Sessions)
        session = Session(id="cli", cwd="/w/proj", model="p/m")
        store.begin(session)
        session.append(Message.human("first question"))
        store.turn_done(session)

        resources = await wait_until(
            lambda: list(ctx.list_resources("sessions/Session")[0]) or None
        )
        assert [item.metadata.name for item in resources] == [session.id]
        resource = resources[0]
        assert resource.spec["title"] == "first question"
        await wait_until(
            lambda: ctx.list_resources("sessions/Session")[0][0].status["updated"]
        )
        [resource] = ctx.list_resources("sessions/Session")[0]
        assert resource.status["title"] == "first question"
        assert resource.status["turns"] == 1
        assert resource.status["cwd"] == "/w/proj"
        assert resource.status["model"] == "p/m"
        assert resource.status["project"] == {"key": "", "root": "/w/proj", "name": "proj"}
        assert resource.status["compacting"] is False
        namespace = resource.metadata.namespace

        # Views project from the definition and capabilities.
        definition = ctx.resource_definition("sessions/Session")
        assert definition is not None
        views = project(TUI_MANIFEST, definition, [resource], ProjectionContext())
        assert views[0].surface == "overlay"
        assert views[0].data["rows"][0]["values"]["title"] == "first question"
        assert views[0].data["search"] is True

        # open emits the driver-facing event and reports success.
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name=session.id,
                action="open",
            )
        )
        assert reply.ok and reply.result["opened"] is True
        # rename persists a title line and updates the projection.
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name=session.id,
                action="rename",
                args={"title": "renamed chat"},
            )
        )
        assert reply.ok
        await wait_until(
            lambda: ctx.list_resources("sessions/Session")[0][0].status["title"]
            == "renamed chat"
        )
        assert store.list_sessions()[0].title == "renamed chat"
        assert ctx.list_resources("sessions/Session")[0][0].spec["title"] == "renamed chat"

        # Invalid action input is rejected readably and changes nothing.
        before = ctx.list_resources("sessions/Session")[0][0]
        for args, needle in (({}, "title"), ({"title": ""}, "title")):
            bad = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="action",
                    kind=resource.kind,
                    namespace=namespace,
                    name=session.id,
                    action="rename",
                    args=args,
                )
            )
            assert not bad.ok and needle in bad.error
        unknown = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name=session.id,
                action="explode",
            )
        )
        assert not unknown.ok and "unknown action" in unknown.error
        missing = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name="missing",
                action="open",
            )
        )
        assert not missing.ok and "not found" in missing.error
        after = ctx.list_resources("sessions/Session")[0][0]
        assert after.status["title"] == before.status["title"]

        # Compaction marker rides the status, not a spec change, and the
        # store announces a namespaced lifecycle event for it.
        cast(Any, store).set_compacting(session.id, True)
        await wait_until(
            lambda: ctx.list_resources("sessions/Session")[0][0].status["compacting"]
            is True
        )
        await wait_until(
            lambda: any(
                event.kind == "sessions.compacting"
                and event.detail == {"id": session.id, "active": True}
                for event in seen
            )
        )

        # new is a kind-level action: it reserves a stored session and projects it.
        created = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                action="new",
            )
        )
        assert created.ok and created.result["created"] is True
        new_id = created.result["session"]
        await wait_until(
            lambda: ctx.resources.get(resource.kind, namespace, new_id) is not None
        )

        # fork branches the stored conversation: a new resource, a new stored
        # session with the copied history, and one sessions.forked event.
        forked = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name=session.id,
                action="fork",
                args={"until_turn": 1},
            )
        )
        assert forked.ok, forked.error
        new_id = forked.result["session"]
        assert new_id != session.id and forked.result["source"] == session.id
        await wait_until(
            lambda: ctx.resources.get(resource.kind, namespace, new_id) is not None
        )
        assert [m.content for m in store.load(new_id).messages] == ["first question"]
        await wait_until(
            lambda: any(
                event.kind == "sessions.forked"
                and event.detail == {"id": new_id, "source": session.id}
                for event in seen
            )
        )
        bad = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name=session.id,
                action="fork",
                args={"until_turn": 5},
            )
        )
        assert not bad.ok and "until_turn" in bad.error

        # delete drops the stored session and its resource.
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=namespace,
                name=session.id,
                action="delete",
            )
        )
        assert reply.ok
        await wait_until(
            lambda: ctx.resources.get(resource.kind, namespace, session.id) is None
        )
        assert all(info.id != session.id for info in store.list_sessions())
        await bus.drain()
        kinds = {event.kind for event in seen}
        assert {"sessions.open", "sessions.renamed", "sessions.deleted"} <= kinds
        # Domain events remain separate from resource lifecycle events.
        assert EventKind.RESOURCE_ADDED in kinds


async def test_a_landed_turn_refreshes_the_session_resource_without_folding(homes, monkeypatch):
    """The resource sync that SESSIONS_CHANGED triggers answers from the store's
    incremental summary: a landed turn updates the resource with no full
    transcript fold."""
    found = {"sessions": entry("sessions", SessionStore)}
    app = AppConfig()
    plan = solve(list(found), found, app, TEST_PROFILE)
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        store = ctx.select(Sessions)
        session = Session(id="cli")
        store.begin(session)
        session.append(Message.human("first question"))
        store.turn_done(session)

        def status() -> Mapping[str, Any] | None:
            resources = ctx.list_resources("sessions/Session")[0]
            return resources[0].status if resources else None

        await wait_until(lambda: (status() or {}).get("turns") == 1)
        await bus.drain()

        folded: list[str] = []
        real = sessions_module._fold

        def counting(path):
            folded.append(path.name)
            return real(path)

        monkeypatch.setattr(sessions_module, "_fold", counting)
        session.append(Message.human("second question"))
        store.turn_done(session)
        await wait_until(lambda: (status() or {}).get("turns") == 2)
        await bus.drain()
        assert folded == []


async def test_session_delete_purges_session_namespace_resources(homes, tmp_path):
    """Deleting a session clears its session-scoped resources: persisted
    session rows and ephemeral cache go away with deletion broadcasts, while
    user-scoped durable rows stay."""
    import importlib.util
    import sys

    from coco.core.paths import state_home
    from coco.core.resources.store import SQLiteStore

    package = tmp_path / "lifecycle_pkg"
    resources_dir = package / "resources"
    resources_dir.mkdir(parents=True)
    kinds = (
        ("Ephemeral", "session", "ephemeral"),
        ("Persistent", "session", "session"),
        ("Durable", "user", "durable"),
    )
    for kind, scope, retention in kinds:
        (resources_dir / f"{kind.lower()}.yaml").write_text(
            f"""kind: {kind}
scope: {scope}
retention: {retention}
spec:
  note: {{type: text, default: ""}}
status:
  note: {{type: text, default: ""}}
actions: {{}}
""",
            encoding="utf-8",
        )
    module_file = package / "lifecycle_plugin.py"
    module_file.write_text(
        """from coco.api.plugin import Plugin


class LifecyclePlugin(Plugin):
    provides = ()
    resource_files = ("resources/*.yaml",)

    async def setup(self, ctx):
        class Controller:
            async def reconcile(self, resource, api):
                await api.status({"note": str(resource.spec.get("note", ""))})

            async def on_action(self, resource, action, args, api):
                return None

            async def on_deleted(self, resource):
                pass

        for kind in ("Ephemeral", "Persistent", "Durable"):
            ctx.register_resource_controller(kind, Controller())
""",
        encoding="utf-8",
    )
    module_name = f"lifecycle_plugin_{id(tmp_path)}"
    spec = importlib.util.spec_from_file_location(module_name, module_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    seen: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx: Context) -> None:
            async def handler(event: Event) -> None:
                seen.append(event)

            ctx.subscribe(handler, name="audit-purge")

    found = {
        "sessions": entry("sessions", SessionStore),
        "lifecycle": entry("lifecycle", module.LifecyclePlugin),
        "audit": entry("audit", Audit),
    }
    app = AppConfig()
    plan = solve(list(found), found, app, TEST_PROFILE)
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        watch_events: list[Any] = []
        watch = ctx.watch_resources(lambda event: watch_events.append(event))
        store = ctx.select(Sessions)
        session = Session(id="sess-del")
        store.begin(session)
        session.append(Message.human("delete me"))
        store.turn_done(session)
        session_resource = await wait_until(
            lambda: next(
                (
                    item
                    for item in ctx.list_resources("sessions/Session")[0]
                    if item.metadata.name == session.id
                ),
                None,
            )
        )
        await ctx.set_resource_session(session.id)
        for kind, name, note in (
            ("lifecycle/Ephemeral", "e1", "ephemeral"),
            ("lifecycle/Persistent", "s1", "persist"),
            ("lifecycle/Durable", "d1", "durable"),
        ):
            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="create", kind=kind, name=name, spec={"note": note}
                )
            )
            assert reply.ok, reply.error
        assert ctx.resources.get("lifecycle/Ephemeral", session.id, "e1") is not None
        assert ctx.resources.get("lifecycle/Persistent", session.id, "s1") is not None
        assert ctx.resources.get("lifecycle/Durable", "", "d1") is not None
        db_path = state_home() / "resources" / "resources.db"
        check = SQLiteStore(db_path)
        try:
            assert check.get_row("lifecycle/Persistent", session.id, "s1") is not None
            assert check.get_row("lifecycle/Durable", "", "d1") is not None
        finally:
            check.close()

        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=session_resource.kind,
                namespace=session_resource.metadata.namespace,
                name=session.id,
                action="delete",
            )
        )
        assert reply.ok, reply.error
        await wait_until(
            lambda: ctx.resources.get("sessions/Session", session_resource.metadata.namespace, session.id)
            is None
        )
        await bus.drain()
        watch.cancel()

        assert ctx.resources.get("lifecycle/Ephemeral", session.id, "e1") is None
        assert ctx.resources.get("lifecycle/Persistent", session.id, "s1") is None
        assert ctx.list_resources("lifecycle/Ephemeral", session.id)[0] == ()
        assert ctx.list_resources("lifecycle/Persistent", session.id)[0] == ()
        durable = ctx.resources.get("lifecycle/Durable", "", "d1")
        assert durable is not None and durable.spec["note"] == "durable"

        check = SQLiteStore(db_path)
        try:
            assert check.get_row("lifecycle/Persistent", session.id, "s1") is None
            assert check.get_row("lifecycle/Ephemeral", session.id, "e1") is None
            assert check.get_row("lifecycle/Durable", "", "d1") is not None
        finally:
            check.close()

        deleted_watch = {
            (event.resource.kind, event.resource.metadata.namespace, event.resource.metadata.name)
            for event in watch_events
            if event.op == "deleted"
        }
        assert {"lifecycle/Ephemeral", "lifecycle/Persistent"} <= {
            kind for kind, _, _ in deleted_watch
        }
        assert ("lifecycle/Ephemeral", session.id, "e1") in deleted_watch
        assert ("lifecycle/Persistent", session.id, "s1") in deleted_watch
        assert not any(kind == "lifecycle/Durable" for kind, _, _ in deleted_watch)
        broadcast = {
            (event.detail or {}).get("kind")
            for event in seen
            if event.kind is EventKind.RESOURCE_DELETED
        }
        assert {"lifecycle/Ephemeral", "lifecycle/Persistent"} <= broadcast
        assert "lifecycle/Durable" not in broadcast
        assert all(info.id != session.id for info in store.list_sessions())


# --- agent loop projections ----------------------------------------------------


class PeekTool:
    name = "peek"
    description = "reads one file's preview"
    parameters: Mapping[str, Any] = MappingProxyType(
        {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "path to read"}},
            "required": ["path"],
        }
    )
    read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        return f"content of {arguments['path']}"


class PeekTools(ToolPlugin):
    @hookimpl
    def tools(self) -> list[Tool]:
        return [PeekTool()]


class WriteThing:
    name = "write_file"
    description = "writes one file"
    parameters: Mapping[str, Any] = MappingProxyType(
        {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "target path"}},
            "required": ["path"],
        }
    )
    read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        return f"created {arguments['path']}"


class WriteThings(ToolPlugin):
    @hookimpl
    def tools(self) -> list[Tool]:
        return [WriteThing()]


class ToolDisplayPlugin(Plugin):
    provides = ()

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(ToolDisplaySpec)
        ctx.register_hooks(self)

    @hookimpl
    def tool_view(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
    ) -> ToolDisplay | None:
        if tool != "peek":
            return None
        headline = f"peek {arguments.get('path', '')}"
        if result is None:
            return ToolDisplay(headline=headline, duration=duration)
        return ToolDisplay(
            headline=headline,
            meta="read",
            detail="1 line",
            body=result,
            failed=False,
            duration=duration,
            syntax="text",
        )


class ScriptedModel:
    def __init__(self, replies: Sequence[Message]) -> None:
        self._replies = list(replies)

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: Any = None,
    ) -> Message:
        del messages, spec, tools
        reply = self._replies.pop(0)
        if on_delta is not None and reply.text:
            on_delta(Delta(kind=DeltaKind.TEXT, text=reply.text))
        return reply


def _assistant_with_usage(text: str, inp: int, out: int, calls: Sequence[ToolCall] = ()) -> Message:
    return msgspec.structs.replace(
        Message.agent(text, tuple(calls)),
        usage={"input_tokens": inp, "output_tokens": out},
    )


async def _agent_assembly(*extra: tuple[str, type], bus: EventBus | None = None):
    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        **{key: entry(key, cls) for key, cls in extra},
    }
    app = AppConfig()
    plan = solve(list(found), found, app, TEST_PROFILE)
    return plan, app


async def test_agent_loop_projects_turn_tool_call_change_and_usage(homes):
    plan, app = await _agent_assembly(
        ("tool-display", ToolDisplayPlugin), ("tools-stub", PeekTools)
    )
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(__import__("coco.agent.capabilities", fromlist=["Loop"]).Loop)
        session = Session(id="s1")
        session.append(Message.human("look at a.txt"))
        await ctx.set_resource_session(session.id)
        call = ToolCall(id="c1", name="peek", arguments='{"path": "a.txt"}')
        model = ScriptedModel(
            [
                _assistant_with_usage("", 10, 2, (call,)),
                _assistant_with_usage("done", 30, 4),
            ]
        )
        await loop.run_turn(ctx, session, model=model, spec=ModelSpec(id="fake-model"))
        await bus.drain()

        turn = await wait_until(
            lambda: (
                lambda items: items[0] if items and items[0].status["state"] == "done" else None
            )(ctx.resources.list("agent-loop/Turn", session.id)[0])
        )
        assert turn.status["session"] == "s1"
        assert turn.status["model"] == "fake-model"
        assert turn.status["rounds"] == 1
        assert turn.status["model_calls"] == 2
        assert turn.status["tool_calls"] == 1
        assert turn.status["closing"] is False
        assert turn.status["error"] == {"category": "", "text": ""}
        assert turn.status["retry"] == {"reason": "", "attempt": 0}
        assert turn.status["started_at"] is not None

        tool = await wait_until(
            lambda: (
                lambda items: items[0] if items and items[0].status["phase"] == "succeeded" else None
            )(ctx.resources.list("agent-loop/ToolCall", session.id)[0])
        )
        assert tool.spec == {
            "session": "s1",
            "call": "c1",
            "tool": "peek",
            "args": {"path": "a.txt"},
        }
        assert tool.status["headline"] == "peek a.txt"
        assert tool.status["meta"] == "read"
        assert tool.status["body"] == "content of a.txt"
        assert tool.status["failed"] is False
        assert tool.status["duration"] is not None
        assert tool.metadata.generation == 1, "status writes never advance generation"

        # Usage: one summary per session and one record per reported call.
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items and items[0].status["calls"] == 2
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", session.id)[0])
        )
        assert usage.status["session"] == "s1"
        assert usage.status["input_tokens"] == 40
        assert usage.status["output_tokens"] == 6
        assert usage.status["last_input_tokens"] == 30
        assert usage.status["peak_input_tokens"] == 30
        assert usage.status["calls"] == 2
        assert usage.status["context_window"] == 0
        assert usage.status["headroom"] == 0
        records = ctx.resources.list("agent-loop/UsageRecord", session.id)[0]
        await wait_until(
            lambda: len(ctx.resources.list("agent-loop/UsageRecord", session.id)[0]) == 2
        )
        records = ctx.resources.list("agent-loop/UsageRecord", session.id)[0]
        assert [record.spec["call"] for record in records] == [1, 2]
        assert [record.spec["input_tokens"] for record in records] == [10, 30]
        assert [record.spec["model"] for record in records] == [
            "fake-model",
            "fake-model",
        ]

        # An invalid intent leaves the resource unchanged.
        bad = await ctx.apply_resource_intent(
            ResourceIntent(
                op="patch",
                kind="agent-loop/ToolCall",
                namespace=session.id,
                name="c1",
                spec={"session": "other"},
            )
        )
        assert not bad.ok and "immutable" in bad.error
        bad = await ctx.apply_resource_intent(
            ResourceIntent(
                op="patch",
                kind="agent-loop/ToolCall",
                namespace=session.id,
                name="c1",
                spec={"bogus": 1},
            )
        )
        assert not bad.ok and "unknown field" in bad.error
        unchanged = ctx.resources.get("agent-loop/ToolCall", session.id, "c1")
        assert unchanged is not None and unchanged.spec["session"] == "s1"

        # Turn.cancel rejects a turn that already finished.
        cancel = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Turn",
                namespace=session.id,
                name=turn.metadata.name,
                action="cancel",
            )
        )
        assert not cancel.ok and "already done" in cancel.error



async def test_session_usage_context_window_and_headroom_from_model_resource(homes):
    """A projected Model's meta.context_window drives SessionUsage context and
    peak-based headroom; the ctx view formats last/window."""
    plan, app = await _agent_assembly(("tools-stub", PeekTools))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        created = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind="agent-loop/Model",
                name="local/fast",
                spec={
                    "provider": "local",
                    "name": "fast",
                    "wire_id": "wire-fast",
                    "type": "echo",
                    "params": {},
                    "meta": {"context_window": 100},
                },
            )
        )
        assert created.ok, created.error
        loop = ctx.select(Loop)
        session = Session(id="usage-window", model="local/fast")
        session.append(Message.human("look"))
        await ctx.set_resource_session(session.id)
        call = ToolCall(id="u1", name="peek", arguments='{"path": "a.txt"}')
        model = ScriptedModel(
            [
                _assistant_with_usage("", 40, 2, (call,)),
                _assistant_with_usage("done", 10, 3),
            ]
        )
        await loop.run_turn(
            ctx, session, model=model, spec=ModelSpec(id="wire-fast")
        )
        await bus.drain()
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items
                and items[0].status["calls"] == 2
                and items[0].status["context_window"] == 100
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", session.id)[0])
        )
        assert usage.status["input_tokens"] == 50
        assert usage.status["output_tokens"] == 5
        assert usage.status["last_input_tokens"] == 10
        assert usage.status["peak_input_tokens"] == 40
        assert usage.status["context_window"] == 100
        assert usage.status["headroom"] == 60
        definition = ctx.resource_definition("agent-loop/SessionUsage")
        assert definition is not None
        views = project(
            TUI_MANIFEST,
            definition,
            [usage],
            ProjectionContext(session=session.id),
        )
        context_view = next(view for view in views if view.view == "context")
        assert context_view.data["value"] == "10/100"
        inspector = next(view for view in views if view.view == "inspector")
        fields = {
            field["label"]: field["value"]
            for section in inspector.data["sections"]
            for field in section["fields"]
        }
        assert fields["context window"] == 100
        assert fields["headroom"] == 60


async def test_session_usage_context_switch_leave_and_call_sequence_reset(homes):
    """Switching models updates the window and peak-based headroom; leaving
    and purging a session resets usage totals and UsageRecord call numbering."""
    plan, app = await _agent_assembly(("tools-stub", PeekTools))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        for name, wire, window in (
            ("local/fast", "wire-fast", 100),
            ("local/slow", "wire-slow", 50),
        ):
            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind="agent-loop/Model",
                    name=name,
                    spec={
                        "provider": "local",
                        "name": name.split("/", 1)[1],
                        "wire_id": wire,
                        "type": "echo",
                        "params": {},
                        "meta": {"context_window": window},
                    },
                )
            )
            assert reply.ok, reply.error
        loop = ctx.select(Loop)
        session = Session(id="usage-switch", model="local/fast")
        session.append(Message.human("first"))
        await ctx.set_resource_session(session.id)
        await loop.run_turn(
            ctx,
            session,
            model=ScriptedModel([_assistant_with_usage("one", 40, 1)]),
            spec=ModelSpec(id="wire-fast"),
        )
        await bus.drain()
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items
                and items[0].status["context_window"] == 100
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", session.id)[0])
        )
        assert (usage.status["peak_input_tokens"], usage.status["headroom"]) == (40, 60)

        session.model = "local/slow"
        session.append(Message.human("second"))
        await loop.run_turn(
            ctx,
            session,
            model=ScriptedModel([_assistant_with_usage("two", 10, 1)]),
            spec=ModelSpec(id="wire-slow"),
        )
        await bus.drain()
        await wait_until(
            lambda: ctx.resources.list("agent-loop/SessionUsage", session.id)[0][0].status[
                "context_window"
            ]
            == 50
        )
        [usage] = ctx.resources.list("agent-loop/SessionUsage", session.id)[0]
        assert usage.status["calls"] == 2
        assert usage.status["input_tokens"] == 50
        assert usage.status["last_input_tokens"] == 10
        assert usage.status["peak_input_tokens"] == 40
        assert usage.status["headroom"] == 10
        records = ctx.resources.list("agent-loop/UsageRecord", session.id)[0]
        assert [record.spec["call"] for record in records] == [1, 2]

        # A selection change before the next turn updates the live snapshot.
        cast(Any, loop).set_usage_context(session.id, 200)
        await wait_until(
            lambda: ctx.resources.list("agent-loop/SessionUsage", session.id)[0][0].status[
                "context_window"
            ]
            == 200
        )
        [usage] = ctx.resources.list("agent-loop/SessionUsage", session.id)[0]
        assert usage.status["headroom"] == 160

        # Leave the session and purge its namespace; a same-id recreation
        # starts with fresh usage totals and call numbering.
        await ctx.set_resource_session(None)
        await ctx.purge_resource_namespace(session.id)
        await ctx.set_resource_session(session.id)
        session.append(Message.human("fresh"))
        await cast(Any, loop).run_turn(
            ctx,
            session,
            model=ScriptedModel([_assistant_with_usage("new", 20, 1)]),
            spec=ModelSpec(id="wire-slow"),
            context_window=80,
        )
        await bus.drain()
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items and items[0].status["calls"] == 1
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", session.id)[0])
        )
        assert usage.status["input_tokens"] == 20
        assert usage.status["last_input_tokens"] == 20
        assert usage.status["peak_input_tokens"] == 20
        assert usage.status["context_window"] == 80
        assert usage.status["headroom"] == 60
        records = ctx.resources.list("agent-loop/UsageRecord", session.id)[0]
        assert [(record.spec["call"], record.spec["input_tokens"]) for record in records] == [
            (1, 20)
        ]


async def test_write_tool_change_is_projected_with_nodes(homes):
    """A finished write/edit result becomes a Change resource carrying the patch text."""
    plan, app = await _agent_assembly(("tools-stub", WriteThings))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop_obj = ctx.select(__import__("coco.agent.capabilities", fromlist=["Loop"]).Loop)
        session = Session(id="s2")
        session.append(Message.human("edit"))
        await ctx.set_resource_session(session.id)
        call = ToolCall(id="w1", name="write_file", arguments='{"path": "x.py"}')
        fake_result = "created x.py\n--- a/x.py\n+++ b/x.py\n@@ -0,0 +1 @@\n+print(1)\n"
        original_run = WriteThing.run

        async def patched_run(self: WriteThing, arguments: Mapping[str, Any]) -> str:
            del self, arguments
            return fake_result

        WriteThing.run = patched_run
        try:
            # Allow the non-read-only tool without using the approval flow.
            # The config snapshot is immutable here, so the approval path is
            # exercised separately; this turn installs a permissive policy.
            loop_obj._permissions["write_file"] = "allow"
            model = ScriptedModel([_assistant_with_usage("", 5, 1, (call,)), _assistant_with_usage("ok", 6, 2)])
            await loop_obj.run_turn(
                ctx, session, model=model, spec=ModelSpec(id="fake-model")
            )
        finally:
            WriteThing.run = original_run
        await bus.drain()

        change = await wait_until(
            lambda: (
                lambda items: items[0] if items else None
            )(ctx.resources.list("agent-loop/Change", session.id)[0])
        )
        assert change.spec["path"] == "x.py"
        assert change.spec["verb"] == "created"
        assert change.spec["added"] == 1
        assert change.spec["removed"] == 0
        assert change.spec["patch"] == "--- a/x.py\n+++ b/x.py\n@@ -0,0 +1 @@\n+print(1)"
        assert change.spec["order"] == 1
        await wait_until(
            lambda: ctx.resources.list("agent-loop/Change", session.id)[0][0].status["turn"] == "2"
        )
        assert ctx.resources.list("agent-loop/Change", session.id)[0][0].status["turn"] == "2"


async def test_turn_names_survive_a_compaction_fold(homes):
    """A fold drops old human turns; the next turn still gets a fresh Turn name."""
    plan, app = await _agent_assembly(
        ("tools-stub", PeekTools), ("compaction", Compaction)
    )
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        session = Session(id="folded")
        await ctx.set_resource_session(session.id)

        async def run_tool_turn(index: int, input_tokens: int, output_tokens: int) -> None:
            session.append(Message.human(f"turn {index}"))
            call = ToolCall(
                id=f"c{index}", name="peek", arguments=f'{{"path": "f{index}.txt"}}'
            )
            model = ScriptedModel(
                [
                    _assistant_with_usage(
                        "", input_tokens, output_tokens, (call,)
                    ),
                    _assistant_with_usage("done", input_tokens, output_tokens),
                ]
            )
            await loop.run_turn(
                ctx, session, model=model, spec=ModelSpec(id="fake-model")
            )
            await bus.drain()
            await wait_until(
                lambda: (
                    lambda turns: len(turns) == index
                    and all(item.status["state"] == "done" for item in turns)
                )(ctx.resources.list("agent-loop/Turn", session.id)[0])
            )

        for turn in (1, 2, 3):
            await run_tool_turn(turn, turn * 10, 1)

        before = {
            resource.metadata.name: (
                resource.metadata.resource_version,
                dict(resource.status),
            )
            for resource in ctx.resources.list("agent-loop/Turn", session.id)[0]
        }
        assert len(before) == 3

        fold_model = ScriptedModel([Message.agent("summary of the earlier turns")])
        folded = None
        for answer in ctx.hook.session_context(
            messages=list(session.messages),
            model=fold_model,
            spec=ModelSpec(id="fake-model"),
            trigger="manual",
            budget=None,
            anchor_from=session.usage_anchor_from,
        ):
            folded = await answer
            if folded is not None:
                break
        assert folded is not None
        assert (
            sum(
                1
                for message in folded
                if message.role == "user"
                and message.provenance is Provenance.HUMAN
            )
            == 2
        )
        session.messages[:] = folded
        await bus.drain()

        await run_tool_turn(4, 999, 9)

        turns = ctx.resources.list("agent-loop/Turn", session.id)[0]
        await wait_until(
            lambda: len(ctx.resources.list("agent-loop/ToolCall", session.id)[0]) == 4
        )
        await wait_until(
            lambda: len(ctx.resources.list("agent-loop/UsageRecord", session.id)[0]) == 8
        )
        await wait_until(
            lambda: ctx.resources.list("agent-loop/SessionUsage", session.id)[0][0].status[
                "calls"
            ]
            == 8
        )

        after = {
            resource.metadata.name: (
                resource.metadata.resource_version,
                dict(resource.status),
            )
            for resource in turns
        }
        assert len(after) == 4
        new_names = set(after) - set(before)
        assert len(new_names) == 1
        for name, snapshot in before.items():
            assert after[name] == snapshot
        new_turn = ctx.resources.get("agent-loop/Turn", session.id, new_names.pop())
        assert new_turn is not None
        assert new_turn.status["state"] == "done"
        assert new_turn.status["model_calls"] == 2
        assert new_turn.status["tool_calls"] == 1

        tools = ctx.resources.list("agent-loop/ToolCall", session.id)[0]
        assert {tool.spec["call"] for tool in tools} == {"c1", "c2", "c3", "c4"}
        fourth_tool = next(tool for tool in tools if tool.spec["call"] == "c4")
        assert fourth_tool.status["phase"] == "succeeded"

        usage = ctx.resources.list("agent-loop/SessionUsage", session.id)[0][0]
        assert usage.status["calls"] == 8
        assert usage.status["input_tokens"] == 2118
        assert usage.status["output_tokens"] == 24
        assert usage.status["last_input_tokens"] == 999
        records = ctx.resources.list("agent-loop/UsageRecord", session.id)[0]
        assert [record.spec["call"] for record in records] == list(range(1, 9))
        assert [record.spec["input_tokens"] for record in records[-2:]] == [999, 999]
        assert [record.spec["output_tokens"] for record in records[-2:]] == [9, 9]


async def test_turn_name_advances_past_an_existing_resource(homes):
    """An occupied turn name is skipped instead of disabling projection."""
    plan, app = await _agent_assembly(("tools-stub", PeekTools))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        session = Session(id="collision")
        await ctx.set_resource_session(session.id)
        occupied = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind="agent-loop/Turn",
                name="turn-2",
                spec={},
            )
        )
        assert occupied.ok

        session.append(Message.human("first"))
        call = ToolCall(id="c1", name="peek", arguments='{"path": "a.txt"}')
        model = ScriptedModel(
            [
                _assistant_with_usage("", 10, 2, (call,)),
                _assistant_with_usage("done", 20, 4),
            ]
        )
        await loop.run_turn(
            ctx, session, model=model, spec=ModelSpec(id="fake-model")
        )
        await bus.drain()
        await wait_until(
            lambda: (
                lambda turns: any(
                    turn.metadata.name != "turn-2"
                    and turn.status["state"] == "done"
                    for turn in turns
                )
            )(ctx.resources.list("agent-loop/Turn", session.id)[0])
        )

        turns = ctx.resources.list("agent-loop/Turn", session.id)[0]
        assert len(turns) == 2
        new_turn = next(turn for turn in turns if turn.metadata.name != "turn-2")
        assert new_turn.metadata.name == "turn-3"
        assert new_turn.status["tool_calls"] == 1

        await wait_until(
            lambda: (
                lambda tools: len(tools) == 1
                and tools[0].status["phase"] == "succeeded"
            )(ctx.resources.list("agent-loop/ToolCall", session.id)[0])
        )
        await wait_until(
            lambda: ctx.resources.list("agent-loop/SessionUsage", session.id)[0][0].status[
                "calls"
            ]
            == 2
        )
        records = ctx.resources.list("agent-loop/UsageRecord", session.id)[0]
        assert [record.spec["call"] for record in records] == [1, 2]


async def test_approval_resource_waits_for_action_and_records_decision(homes):
    plan, app = await _agent_assembly(("tools-stub", WriteThings))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(__import__("coco.agent.capabilities", fromlist=["Loop"]).Loop)
        session = Session(id="s3")
        session.append(Message.human("write"))
        await ctx.set_resource_session(session.id)
        call = ToolCall(id="a1", name="write_file", arguments='{"path": "b.py"}')
        model = ScriptedModel(
            [
                _assistant_with_usage("", 4, 1, (call,)),
                _assistant_with_usage("done", 8, 2),
            ]
        )

        async def drive_turn() -> None:
            await loop.run_turn(
                ctx, session, model=model, spec=ModelSpec(id="fake-model")
            )

        approval: Any = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(drive_turn)
            approval = await wait_until(
                lambda: (
                    lambda items: items[0] if items else None
                )(ctx.resources.list("agent-loop/Approval", session.id)[0])
            )
            assert approval.spec["call"] == "a1"
            assert approval.spec["tool"] == "write_file"
            assert approval.spec["session"] == "s3"
            assert approval.spec["facts"]["read_only"] is False
            assert approval.spec["question"]
            assert approval.status["decision"] == "pending"
            assert approval.metadata.generation == 1

            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="action",
                    kind="agent-loop/Approval",
                    namespace=session.id,
                    name=approval.metadata.name,
                    action="allow",
                )
            )
            assert reply.ok
            await wait_until(
                lambda: ctx.resources.get(
                    "agent-loop/Approval", session.id, approval.metadata.name
                ).status["decision"]
                == "allowed"
            )
            await wait_until(
                lambda: any(
                    item.status["state"] == "done"
                    for item in ctx.resources.list("agent-loop/Turn", session.id)[0]
                )
            )

        assert approval is not None
        # Resolving an approved record again is a readable error.
        again = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Approval",
                namespace=session.id,
                name=approval.metadata.name,
                action="deny",
            )
        )
        assert not again.ok and "already allowed" in again.error
        unknown = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Approval",
                namespace=session.id,
                name=approval.metadata.name,
                action="maybe",
            )
        )
        assert not unknown.ok and "unknown action" in unknown.error


async def test_approval_deny_action_passes_its_note_to_the_loop(homes):
    """A ``deny`` with a ``note`` argument reaches the loop's tool result; a
    bare ``deny`` keeps the fixed ``(denied by operator)`` text."""
    plan, app = await _agent_assembly(("tools-stub", WriteThings))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(__import__("coco.agent.capabilities", fromlist=["Loop"]).Loop)
        session = Session(id="s4")
        session.append(Message.human("write"))
        await ctx.set_resource_session(session.id)
        calls = (
            ToolCall(id="n1", name="write_file", arguments='{"path": "c.py"}'),
            ToolCall(id="n2", name="write_file", arguments='{"path": "d.py"}'),
        )
        model = ScriptedModel(
            [
                _assistant_with_usage("", 4, 1, calls),
                _assistant_with_usage("done", 8, 2),
            ]
        )

        async def drive_turn() -> None:
            await loop.run_turn(
                ctx, session, model=model, spec=ModelSpec(id="fake-model")
            )

        async with anyio.create_task_group() as tg:
            tg.start_soon(drive_turn)
            decided: set[str] = set()
            while len(decided) < 2:
                items = ctx.resources.list("agent-loop/Approval", session.id)[0]
                pending = [
                    item
                    for item in items
                    if item.status["decision"] == "pending"
                    and item.metadata.name not in decided
                ]
                if not pending:
                    await anyio.sleep(0.01)
                    continue
                item = pending[0]
                decided.add(item.metadata.name)
                args = (
                    {"note": "use the read_file tool"}
                    if item.spec["call"] == "n1"
                    else {}
                )
                reply = await ctx.apply_resource_intent(
                    ResourceIntent(
                        op="action",
                        kind="agent-loop/Approval",
                        namespace=session.id,
                        name=item.metadata.name,
                        action="deny",
                        args=args,
                    )
                )
                assert reply.ok
            await wait_until(
                lambda: any(
                    item.status["state"] == "done"
                    for item in ctx.resources.list("agent-loop/Turn", session.id)[0]
                )
            )
        await bus.drain()

    results = {
        message.tool_call_id: message.content
        for message in session.messages
        if message.role == "tool"
    }
    assert results["n1"] == "(denied by operator: use the read_file tool)"
    assert results["n2"] == "(denied by operator)"


async def test_turn_cancel_marks_a_running_resource_stopped(homes):
    plan, app = await _agent_assembly()
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        await ctx.set_resource_session("s9")
        created = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind="agent-loop/Turn",
                name="turn-1",
                spec={},
            )
        )
        assert created.ok
        resource = ctx.resources.get("agent-loop/Turn", "s9", "turn-1")
        assert resource is not None
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Turn",
                namespace="s9",
                name="turn-1",
                action="cancel",
            )
        )
        assert reply.ok
        await wait_until(
            lambda: ctx.resources.get("agent-loop/Turn", "s9", "turn-1").status["state"]
            == "stopped"
        )
        again = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Turn",
                namespace="s9",
                name="turn-1",
                action="cancel",
            )
        )
        assert not again.ok and "already stopped" in again.error


# --- task resource -------------------------------------------------------------


async def test_task_events_project_into_resources_and_inbox_views(homes):
    plan, app = await _agent_assembly(("tools", CodingTools))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        info = TaskInfo(
            id="t1",
            command="pytest -q",
            cwd="/w",
            state="running",
            started_at=100.0,
            session="s1",
        )
        ctx.emit(Event(kind=TASK_STARTED, detail={"task": msgspec.to_builtins(info)}))
        await bus.drain()
        task = await wait_until(
            lambda: (
                lambda items: items[0] if items else None
            )(ctx.resources.list("tools/Task")[0])
        )
        assert task.spec == {"command": "pytest -q", "cwd": "/w", "session": "s1"}
        await wait_until(
            lambda: ctx.resources.list("tools/Task")[0][0].status["state"] == "running"
        )
        definition = ctx.resource_definition("tools/Task")
        assert definition is not None
        running_views = project(TUI_MANIFEST, definition, [task], ProjectionContext())
        inbox = [view for view in running_views if view.surface == "inbox"]
        assert len(inbox) == 1
        assert inbox[0].data["actions"][0]["name"] == "stop"

        finished = TaskInfo(
            id="t1",
            command="pytest -q",
            cwd="/w",
            state="failed",
            exit_code=1,
            started_at=100.0,
            finished_at=101.5,
            session="s1",
        )
        ctx.emit(
            Event(kind=TASK_FINISHED, detail={"task": msgspec.to_builtins(finished)})
        )
        await bus.drain()
        await wait_until(
            lambda: ctx.resources.list("tools/Task")[0][0].status["state"] == "failed"
        )
        [task] = ctx.resources.list("tools/Task")[0]
        assert task.status["exit_code"] == 1
        assert task.status["finished_at"] == 101.5
        assert task.status["started_at"] == 100.0

        failed_views = project(TUI_MANIFEST, definition, [task], ProjectionContext())
        inbox = [view for view in failed_views if view.surface == "inbox"]
        assert len(inbox) == 1
        assert inbox[0].data["category"] == "failed"

        stop = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="tools/Task",
                namespace=task.metadata.namespace,
                name="t1",
                action="stop",
            )
        )
        assert not stop.ok and "not running" in stop.error
        updated = TaskInfo(
            id="t1",
            command="pytest -q",
            cwd="/w",
            state="stopped",
            exit_code=1,
            started_at=100.0,
            finished_at=101.5,
            session="s1",
        )
        ctx.emit(Event(kind=TASK_UPDATED, detail={"task": msgspec.to_builtins(updated)}))
        await bus.drain()
        await wait_until(
            lambda: ctx.resources.list("tools/Task")[0][0].status["state"] == "stopped"
        )


async def test_task_reconcile_refreshes_log_tail_from_source():
    class FakeSource:
        def __init__(self) -> None:
            self.lines = ["boot"]
            self.known = True

        def get(self, task_id: str) -> TaskInfo | None:
            if task_id != "t1" or not self.known:
                return None
            return TaskInfo(
                id="t1",
                command="pytest -q",
                state="running",
                started_at=100.0,
            )

        def logs(self, task_id: str, tail: int | None = None) -> str:
            del task_id, tail
            return "\n".join(self.lines)

        def stop(self, task_id: str) -> bool:
            del task_id
            return False

    class FakeCtx:
        def request_resource_reconcile(
            self, kind: str, namespace: str = "", name: str = ""
        ) -> None:
            del kind, namespace, name

        async def apply_resource_intent(self, intent: Any) -> IntentReply:
            return IntentReply(request_id=intent.request_id, ok=True)

    class FakeApi:
        def __init__(self, resource: Resource) -> None:
            self.resource = resource
            self.written: list[Mapping[str, Any]] = []

        async def status(self, status: Mapping[str, Any]) -> Resource:
            self.written.append(dict(status))
            return self.resource

        async def apply(self, intent: ResourceIntent) -> IntentReply:
            return IntentReply(request_id=intent.request_id, ok=True)

    source = FakeSource()
    controller = TaskController(cast(Context, FakeCtx()), "tools/Task", source)
    resource = Resource(
        kind="tools/Task",
        metadata=ObjectMeta(namespace="rt", name="t1", resource_version=1),
        spec={"command": "pytest -q", "cwd": "", "session": ""},
    )
    api = FakeApi(resource)
    started = source.get("t1")
    assert started is not None
    await controller.handle_event(started)

    source.lines += ["step 1", "step 2"]
    await controller.reconcile(resource, api)
    assert api.written[-1]["log_tail"] == "boot\nstep 1\nstep 2"

    source.known = False
    await controller.reconcile(resource, api)
    assert api.written[-1]["log_tail"] == "boot\nstep 1\nstep 2"


async def test_task_controller_stop_success_and_unknown_action():
    class FakeSource:
        stopped = False

        def get(self, task_id: str) -> TaskInfo | None:
            if task_id != "t1":
                return None
            return TaskInfo(
                id="t1",
                command="sleep 9",
                state="running" if not self.stopped else "stopped",
                exit_code=None if not self.stopped else -15,
            )

        def logs(self, task_id: str, tail: int | None = None) -> str:
            del task_id, tail
            return "log"

        def stop(self, task_id: str) -> bool:
            if task_id != "t1" or self.stopped:
                return False
            self.stopped = True
            return True

    class FakeCtx:
        def request_resource_reconcile(
            self, kind: str, namespace: str = "", name: str = ""
        ) -> None:
            del kind, namespace, name

        async def apply_resource_intent(self, intent: Any) -> IntentReply:
            return IntentReply(request_id=intent.request_id, ok=True)

    class FakeApi:
        def __init__(self, resource: Resource) -> None:
            self.resource = resource
            self.written: list[Mapping[str, Any]] = []

        async def status(self, status: Mapping[str, Any]) -> Resource:
            self.written.append(dict(status))
            return self.resource

        async def apply(self, intent: ResourceIntent) -> IntentReply:
            return IntentReply(request_id=intent.request_id, ok=True)

    source = FakeSource()
    controller = TaskController(cast(Context, FakeCtx()), "tools/Task", source)
    resource = Resource(
        kind="tools/Task",
        metadata=ObjectMeta(namespace="rt", name="t1", resource_version=1),
        spec={"command": "sleep 9", "cwd": "", "session": ""},
        status={
            "state": "running",
            "exit_code": None,
            "started_at": None,
            "finished_at": None,
            "log_tail": "",
        },
    )
    api = FakeApi(resource)
    reply = await controller.on_action(resource, "stop", {}, api)
    assert isinstance(reply, ActionResult)
    assert reply.result == {"task": "t1", "stopped": True}
    assert reply.resources[0].name == "t1"
    assert api.written and api.written[-1]["state"] == "stopped"
    with pytest.raises(ActionRejected, match="not running"):
        await controller.on_action(resource, "stop", {}, api)
    with pytest.raises(ActionRejected, match="unknown action"):
        await controller.on_action(resource, "explode", {}, api)


async def test_resumed_session_seeds_usage_and_continues_call_numbering(homes):
    """A stored session's usage-bearing replies seed the projection when the
    session is activated in a fresh assembly: totals, cache fields, last/peak
    input, call count and headroom reflect the transcript, and one further turn
    extends them with ``call-3``."""
    seeded = Session(id="usage-resume", model="local/cached")
    seeded.append(Message.human("first"))
    seeded.append(
        msgspec.structs.replace(
            _assistant_with_usage("one", 10, 2),
            usage={
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 10,
            },
        )
    )
    seeded.append(
        msgspec.structs.replace(
            _assistant_with_usage("two", 20, 3),
            usage={
                "input_tokens": 20,
                "output_tokens": 3,
                "cache_read_input_tokens": 30,
                "cache_creation_input_tokens": 10,
            },
        )
    )
    store = SessionStore()
    await set_up(store, "sessions")
    store.turn_done(seeded)

    plan, app = await _agent_assembly(
        ("tools-stub", PeekTools), ("sessions", SessionStore)
    )
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        created = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind="agent-loop/Model",
                name="local/cached",
                spec={
                    "provider": "local",
                    "name": "cached",
                    "wire_id": "wire-cached",
                    "type": "echo",
                    "params": {},
                    "meta": {"context_window": 200},
                },
            )
        )
        assert created.ok, created.error
        loop = ctx.select(Loop)
        resumed = ctx.select(Sessions).load("usage-resume")
        await ctx.set_resource_session(resumed.id)
        await cast(Any, loop).seed_usage(resumed)
        cast(Any, loop).set_usage_context(resumed.id, 200)
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items and items[0].status["context_window"] == 200
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", resumed.id)[0])
        )
        assert usage.status["input_tokens"] == 100
        assert usage.status["output_tokens"] == 5
        assert usage.status["cache_read_input_tokens"] == 50
        assert usage.status["cache_creation_input_tokens"] == 20
        assert usage.status["last_input_tokens"] == 60
        assert usage.status["peak_input_tokens"] == 60
        assert usage.status["calls"] == 2
        assert usage.status["headroom"] == 140

        resumed.append(Message.human("next"))
        await cast(Any, loop).run_turn(
            ctx,
            resumed,
            model=ScriptedModel([_assistant_with_usage("three", 30, 4)]),
            spec=ModelSpec(id="wire-cached"),
            context_window=200,
        )
        await bus.drain()
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items and items[0].status["calls"] == 3
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", resumed.id)[0])
        )
        assert usage.status["input_tokens"] == 130
        assert usage.status["output_tokens"] == 9
        assert usage.status["last_input_tokens"] == 30
        assert usage.status["peak_input_tokens"] == 60
        assert usage.status["headroom"] == 140
        records = await wait_until(
            lambda: (
                lambda items: items if len(items) == 1 else None
            )(ctx.resources.list("agent-loop/UsageRecord", resumed.id)[0])
        )
        assert [(record.spec["call"], record.spec["input_tokens"]) for record in records] == [
            (3, 30)
        ]


async def test_cached_prompt_tokens_count_toward_session_usage_and_headroom(homes):
    """Cached tokens are part of the full prompt: SessionUsage totals, peak,
    headroom and per-call UsageRecord rows all include cache reads/writes."""
    plan, app = await _agent_assembly(("tools-stub", PeekTools))
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        created = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind="agent-loop/Model",
                name="local/cached",
                spec={
                    "provider": "local",
                    "name": "cached",
                    "wire_id": "wire-cached",
                    "type": "echo",
                    "params": {},
                    "meta": {"context_window": 200},
                },
            )
        )
        assert created.ok, created.error
        loop = ctx.select(Loop)
        session = Session(id="usage-cache", model="local/cached")
        session.append(Message.human("look"))
        await ctx.set_resource_session(session.id)
        call = ToolCall(id="c1", name="peek", arguments='{"path": "a.txt"}')
        first = msgspec.structs.replace(
            _assistant_with_usage("", 10, 2, (call,)),
            usage={
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 20,
            },
        )
        second = msgspec.structs.replace(
            _assistant_with_usage("done", 5, 1),
            usage={
                "input_tokens": 5,
                "output_tokens": 1,
                "cache_read_input_tokens": 150,
                "cache_creation_input_tokens": 0,
            },
        )
        await loop.run_turn(
            ctx,
            session,
            model=ScriptedModel([first, second]),
            spec=ModelSpec(id="wire-cached"),
        )
        await bus.drain()
        usage = await wait_until(
            lambda: (
                lambda items: items[0]
                if items
                and items[0].status["calls"] == 2
                and items[0].status["context_window"] == 200
                else None
            )(ctx.resources.list("agent-loop/SessionUsage", session.id)[0])
        )
        assert usage.status["input_tokens"] == 285
        assert usage.status["output_tokens"] == 3
        assert usage.status["last_input_tokens"] == 155
        assert usage.status["peak_input_tokens"] == 155
        assert usage.status["cache_read_input_tokens"] == 250
        assert usage.status["cache_creation_input_tokens"] == 20
        assert usage.status["headroom"] == 45
        records = await wait_until(
            lambda: (
                lambda items: items if len(items) == 2 else None
            )(ctx.resources.list("agent-loop/UsageRecord", session.id)[0])
        )
        assert [record.spec["input_tokens"] for record in records] == [130, 155]
        assert [
            (
                record.spec["cache_read_input_tokens"],
                record.spec["cache_creation_input_tokens"],
            )
            for record in records
        ] == [(100, 20), (150, 0)]


def test_auto_review_wrappers_are_tool_errors_and_not_file_changes():
    """The resource projection classifies the auto-review wrappers as tool
    errors: a refused ToolCall fails, and a refused write is never a Change."""
    from coco.agent.resources import _error_result, _file_change

    for wrapper in ("denied", "escalated", "unavailable"):
        result = f"(auto-review {wrapper}: reason)"
        assert _error_result(result) is True
        assert _file_change("write_file", {"path": "f.txt"}, f"{result}\n+hello") is None
        assert _file_change("edit_file", {"path": "f.txt"}, f"{result}\n+hello") is None
    assert _error_result("(unknown task: deadbeef)") is True
    change = _file_change(
        "write_file", {"path": "f.txt"}, "created f.txt (1 lines, 5 bytes)\n+hello"
    )
    assert change is not None and change[:3] == ("f.txt", "created", "+hello")
