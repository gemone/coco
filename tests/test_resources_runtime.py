"""Core resource runtime: transactions, watch, session scope, ownership, queue."""

from __future__ import annotations

import importlib.util
import sys
import threading
import uuid
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, cast

import anyio
import pytest

import coco.core.constants as constants
from coco.api.config import AppConfig
from coco.api.errors import (
    ContractViolation,
    ResourceConflict,
    ResourceCursorExpired,
    ResourceValidationError,
)
from coco.api.models import Event, EventKind
from coco.api.resources import (
    ActionResult,
    CommandResult,
    Resource,
    ResourceController,
    ResourceIntent,
    ResourceRef,
)
from coco.core.context import RealContext
from coco.core.discovery import PluginSource
from coco.core.resolve import solve
from coco.core.resources.definitions import load_plugin_resources
from coco.core.resources.runtime import ResourceRuntime
from coco.core.resources.store import MemoryStore, SQLiteStore

pytestmark = pytest.mark.anyio

NOTE_YAML = """
kind: Note
scope: session
retention: ephemeral
spec:
  text: {type: text, default: ""}
  fixed: {type: text, default: "f"}
status:
  seen: {type: text, default: ""}
immutable: [fixed]
actions:
  poke:
    input:
      value: {type: int, default: 1}
  touch:
    kind_level: true
"""

DRAFT_YAML = """
kind: Draft
scope: session
retention: session
spec:
  text: {type: text, required: true}
status:
  ready: {type: bool, default: false}
actions: {}
"""

DOC_YAML = """
kind: Doc
scope: user
retention: durable
spec:
  title: {type: text, required: true}
status:
  seen: {type: text, default: ""}
actions:
  touch:
    input:
      note: {type: text, default: "n"}
"""

TASK_YAML = """
kind: Task
scope: assembly
retention: ephemeral
spec:
  label: {type: text, default: ""}
status:
  done: {type: bool, default: false}
actions: {}
"""


def loaded_resources(
    tmp_path: Path,
    *,
    key: str = "p",
    version: str = "0.2.0",
    files: dict[str, str] | None = None,
    migrations: dict[str, str] | None = None,
) -> Any:
    root = tmp_path / f"pkg_{uuid.uuid4().hex[:8]}"
    (root / "resources").mkdir(parents=True)
    chosen = {
        "note.yaml": NOTE_YAML,
        "draft.yaml": DRAFT_YAML,
        "doc.yaml": DOC_YAML,
        "task.yaml": TASK_YAML,
    } if files is None else files
    for name, content in chosen.items():
        (root / "resources" / name).write_text(content, encoding="utf-8")
    for rel, content in (migrations or {}).items():
        path = root / "migrations" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    module_name = f"runtime_test_plugin_{uuid.uuid4().hex[:8]}"
    module_file = root / f"{module_name}.py"
    module_file.write_text(
        "from coco.api.plugin import Plugin\n"
        "class TestPlugin(Plugin):\n"
        "    resource_files = ('resources/*.yaml',)\n"
        "    migration_dir = 'migrations'\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location(module_name, module_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    source = PluginSource(
        key=key,
        cls=module.TestPlugin,
        dist=f"coco-{key}",
        version=version,
    )
    return load_plugin_resources(source)


class RecordingController(ResourceController):
    """Controller whose reconcile/action/deletion calls are observable."""

    def __init__(
        self,
        *,
        status_fn: Callable[[Resource], dict[str, Any]] | None = None,
    ) -> None:
        self.reconciles: list[Resource] = []
        self.actions: list[tuple[Resource | None, str, dict[str, Any]]] = []
        self.deleted: list[Resource] = []
        self.apis: list[Any] = []
        self.status_fn = status_fn
        self.fail_times = 0
        self.delay = 0.0
        self.action_result: ActionResult | CommandResult | str | None = None
        self.on_reconcile: Callable[[Resource, Any], Awaitable[None]] | None = None

    async def reconcile(self, resource: Resource, api: Any) -> None:
        self.reconciles.append(resource)
        self.apis.append(api)
        if self.delay:
            await anyio.sleep(self.delay)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("reconcile boom")
        if self.on_reconcile is not None:
            await self.on_reconcile(resource, api)
            return
        if self.status_fn is not None:
            await api.status(self.status_fn(resource))

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: Any,
    ) -> ActionResult | CommandResult | str | None:
        del api
        self.actions.append((resource, action, dict(args)))
        return self.action_result

    async def on_deleted(self, resource: Resource) -> None:
        self.deleted.append(resource)


def status_for(kind: str) -> Callable[[Resource], dict[str, Any]]:
    def build(resource: Resource) -> dict[str, Any]:
        if resource.kind.endswith("/Doc"):
            return {"seen": str(resource.spec.get("title", ""))}
        if resource.kind.endswith("/Draft"):
            return {"ready": True}
        if resource.kind.endswith("/Note"):
            return {"seen": str(resource.spec.get("text", ""))}
        return {"done": True}

    return build


def make_runtime(
    tmp_path: Path,
    *,
    store: Any = None,
    task_group: Any = None,
    emit: Callable[[Event], None] | None = None,
) -> tuple[ResourceRuntime, dict[str, RecordingController]]:
    loaded = loaded_resources(tmp_path)
    runtime = ResourceRuntime(
        resources=(loaded,),
        store=store if store is not None else MemoryStore(),
        task_group=task_group,
        emit=emit,
    )
    controllers = {
        "p/Note": RecordingController(status_fn=status_for("Note")),
        "p/Draft": RecordingController(status_fn=status_for("Draft")),
        "p/Doc": RecordingController(status_fn=status_for("Doc")),
        "p/Task": RecordingController(status_fn=status_for("Task")),
    }
    for kind, controller in controllers.items():
        runtime.register_controller("p", kind, controller)
    return runtime, controllers


async def create(runtime: ResourceRuntime, kind: str, name: str, spec: dict[str, Any], **kw: Any):
    return await runtime.apply(
        ResourceIntent(
            op="create",
            kind=kind,
            name=name,
            spec=spec,
            request_id=kw.pop("request_id", f"create-{name}"),
            **kw,
        )
    )


async def patch(
    runtime: ResourceRuntime,
    kind: str,
    name: str,
    spec: dict[str, Any],
    *,
    resource_version: int | None = None,
) -> Any:
    return await runtime.apply(
        ResourceIntent(
            op="patch",
            kind=kind,
            name=name,
            spec=spec,
            resource_version=resource_version,
            request_id="patch",
        )
    )


async def delete(
    runtime: ResourceRuntime,
    kind: str,
    name: str,
    *,
    resource_version: int | None = None,
) -> Any:
    return await runtime.apply(
        ResourceIntent(
            op="delete",
            kind=kind,
            name=name,
            resource_version=resource_version,
            request_id="delete",
        )
    )


def get_one(runtime: ResourceRuntime, kind: str, name: str, namespace: str = "") -> Resource:
    value = runtime.get(kind, namespace, name)
    assert value is not None
    return value


def raw_store(runtime: ResourceRuntime) -> Any:
    return runtime._store


async def test_definitions_controllers_and_ownership_errors(tmp_path):
    runtime, controllers = make_runtime(tmp_path)
    del controllers
    definitions = runtime.definitions()
    assert [item.type for item in definitions[:2]] == ["core/Notice", "core/StatusItem"]
    assert [item.type for item in definitions[2:]] == [
        "p/Doc",
        "p/Draft",
        "p/Note",
        "p/Task",
    ]
    assert runtime.definition("p/Note") is not None
    assert runtime.definition("p/Missing") is None
    notice = runtime.definition("core/Notice")
    assert notice is not None and notice.action("dismiss") is not None

    with pytest.raises(ContractViolation, match="undeclared"):
        runtime.register_controller("p", "Missing", RecordingController())
    with pytest.raises(ContractViolation, match="owned by"):
        runtime.register_controller("p", "q/Note", RecordingController())
    with pytest.raises(ContractViolation, match="already has a controller"):
        runtime.register_controller("p", "Note", RecordingController())
    with pytest.raises(ContractViolation, match="undeclared"):
        runtime.register_controller("other", "Note", RecordingController())


async def test_create_patch_update_delete_versions_generation_and_events(tmp_path):
    bus_events: list[Event] = []
    runtime, controllers = make_runtime(tmp_path, emit=bus_events.append)
    doc_controller = controllers["p/Doc"]
    watch_events: list[Any] = []
    watch = runtime.watch(lambda event: watch_events.append(event))

    # Unknown kind / invalid intents leave storage untouched.
    unknown = await create(runtime, "p/Ghost", "a", {})
    assert not unknown.ok and "unknown resource kind" in unknown.error and unknown.request_id
    invalid = await create(runtime, "p/Doc", "a", {})
    assert not invalid.ok and "spec.title: required" in invalid.error
    assert runtime.list("p/Doc")[0] == ()

    created = await create(runtime, "p/Doc", "a", {"title": "one"}, request_id="r1")
    assert created.ok and created.request_id == "r1"
    resource = get_one(runtime, "p/Doc", "a")
    assert resource.metadata.generation == 1
    assert resource.metadata.schema_version == "0.2.0"
    assert len(resource.metadata.schema_hash) == 64
    assert resource.metadata.uid
    assert dict(resource.status) == {"seen": "one"}
    # Reconcile ran once; status write advanced resourceVersion without generation.
    assert len(doc_controller.reconciles) == 1
    assert resource.metadata.resource_version == 2

    # Spec change advances generation and enqueues reconcile (inline without tg).
    patched = await patch(runtime, "p/Doc", "a", {"title": "two"})
    assert patched.ok
    resource = get_one(runtime, "p/Doc", "a")
    assert resource.metadata.generation == 2
    assert len(doc_controller.reconciles) == 2
    assert dict(resource.status) == {"seen": "two"}

    # Identical rewrite is a no-op: no generation/version bump, no event.
    version_before = resource.metadata.resource_version
    events_before = len(watch_events)
    same = await patch(runtime, "p/Doc", "a", {"title": "two"})
    assert same.ok
    assert get_one(runtime, "p/Doc", "a").metadata.resource_version == version_before
    assert len(watch_events) == events_before

    # Full update validates the complete schema and checks version.
    stale = await runtime.apply(
        ResourceIntent(
            op="update",
            kind="p/Doc",
            name="a",
            spec={"title": "three"},
            resource_version=1,
            request_id="stale",
        )
    )
    assert not stale.ok and "version conflict" in stale.error
    full = await runtime.apply(
        ResourceIntent(
            op="update",
            kind="p/Doc",
            name="a",
            spec={"title": "three", "extra": 1},
            resource_version=version_before,
        )
    )
    assert not full.ok and "spec.extra: unknown field" in full.error
    full = await runtime.apply(
        ResourceIntent(
            op="update",
            kind="p/Doc",
            name="a",
            spec={"title": 5},
            resource_version=version_before,
        )
    )
    assert not full.ok and "expected text" in full.error
    assert get_one(runtime, "p/Doc", "a").metadata.generation == 2

    # Actions: validation, execution and UI-agnostic domain results.
    doc_controller.action_result = "done"
    acted = await runtime.apply(
        ResourceIntent(op="action", kind="p/Doc", name="a", action="touch", args={"note": "hi"})
    )
    assert acted.ok and acted.result == "done"
    assert doc_controller.actions[-1][1:] == ("touch", {"note": "hi"})
    ref = ResourceRef(kind="p/Doc", name="a")
    doc_controller.action_result = ActionResult(
        result=CommandResult(level="warning", text="careful"), resources=(ref,)
    )
    acted = await runtime.apply(
        ResourceIntent(op="action", kind="p/Doc", name="a", action="touch")
    )
    assert acted.ok
    assert acted.result == CommandResult(level="warning", text="careful")
    assert acted.resources == (ref,)
    cast(Any, doc_controller).action_result = object()
    invalid = await runtime.apply(
        ResourceIntent(op="action", kind="p/Doc", name="a", action="touch")
    )
    assert not invalid.ok and invalid.error_code == "invalid_result"
    bad_action = await runtime.apply(
        ResourceIntent(op="action", kind="p/Doc", name="a", action="nope")
    )
    assert not bad_action.ok and "unknown action" in bad_action.error
    bad_args = await runtime.apply(
        ResourceIntent(
            op="action", kind="p/Doc", name="a", action="touch", args={"note": 9, "x": 1}
        )
    )
    assert not bad_args.ok and "args" in bad_args.error
    missing = await runtime.apply(
        ResourceIntent(op="action", kind="p/Doc", name="missing", action="touch")
    )
    assert not missing.ok and "not found" in missing.error
    doc_controller.action_result = None

    # Delete: single step, version checked, on_deleted notified, event deleted.
    wrong = await delete(runtime, "p/Doc", "a", resource_version=1)
    assert not wrong.ok and "version conflict" in wrong.error
    removed = await delete(runtime, "p/Doc", "a")
    assert removed.ok
    assert runtime.get("p/Doc", "", "a") is None
    assert len(doc_controller.deleted) == 1 and doc_controller.deleted[0].metadata.name == "a"
    again = await delete(runtime, "p/Doc", "a")
    assert not again.ok and "not found" in again.error

    # Watch stream saw ordered deltas for this resource; bus events carry only
    # the four detail keys with the resource vocabulary.
    ops = [(event.op, event.resource.metadata.name) for event in watch_events]
    assert ops[0] == ("added", "a") and ops[-1] == ("deleted", "a")
    versions = [event.resource_version for event in watch_events]
    assert versions == sorted(versions)
    resource_bus = [event for event in bus_events if event.kind.startswith("resource.")]
    assert resource_bus and all(
        set(event.detail or {}) == {"kind", "namespace", "name", "resource_version"}
        for event in resource_bus
    )
    assert resource_bus[0].kind == EventKind.RESOURCE_ADDED
    assert resource_bus[-1].kind == EventKind.RESOURCE_DELETED
    watch.cancel()
    assert watch.cancelled


async def test_immutable_fields_are_enforced_on_patch_and_update(tmp_path):
    runtime, _ = make_runtime(tmp_path)
    await runtime.set_session("s1")
    created = await create(runtime, "p/Note", "n", {"text": "a", "fixed": "keep"})
    assert created.ok
    bad = await patch(runtime, "p/Note", "n", {"fixed": "changed"})
    assert not bad.ok and "immutable" in bad.error
    still = runtime.get("p/Note", "s1", "n")
    assert still is not None and still.metadata.generation == 1 and still.spec["fixed"] == "keep"
    good = await patch(runtime, "p/Note", "n", {"fixed": "keep", "text": "b"})
    assert good.ok
    assert get_one(runtime, "p/Note", "n", "s1").spec["text"] == "b"


async def test_spec_status_separation_stale_status_and_broadcast(tmp_path):
    runtime, controllers = make_runtime(tmp_path)
    doc_controller = controllers["p/Doc"]
    watch_events: list[Any] = []
    bus_events: list[Event] = []
    runtime._emit = bus_events.append
    runtime.watch(lambda event: watch_events.append(event))

    await create(runtime, "p/Doc", "a", {"title": "one"})
    first = get_one(runtime, "p/Doc", "a")
    assert first.metadata.generation == 1
    stale_api = doc_controller.apis[-1]
    # Captured reconcile snapshot version was before the status write itself.
    with pytest.raises(ResourceConflict, match="version conflict"):
        await stale_api.status({"seen": "stale"})
    assert get_one(runtime, "p/Doc", "a").metadata.generation == 1

    # A status write through a fresh snapshot only broadcasts; no generation or
    # reconcile enqueue.
    reconcile_count = len(doc_controller.reconciles)
    fresh = get_one(runtime, "p/Doc", "a")
    definition = runtime.definition("p/Doc")
    assert definition is not None
    api = type(stale_api)(runtime, fresh, definition)
    events_before = len(watch_events)
    updated = await api.status({"seen": "forced"})
    assert updated.metadata.generation == 1
    assert updated.metadata.resource_version == fresh.metadata.resource_version + 1
    assert dict(updated.status) == {"seen": "forced"}
    assert len(doc_controller.reconciles) == reconcile_count
    assert len(watch_events) == events_before + 1
    assert watch_events[-1].op == "modified"
    assert bus_events[-1].kind == EventKind.RESOURCE_MODIFIED
    with pytest.raises(ResourceValidationError, match="status"):
        await api.status({"bogus": True})


async def test_status_conflict_triggers_reconcile_when_controller_keeps_going(tmp_path):
    runtime, controllers = make_runtime(tmp_path)
    doc_controller = controllers["p/Doc"]
    observed: list[int] = []

    async def on_reconcile(resource: Resource, api: Any) -> None:
        observed.append(resource.metadata.generation)
        if len(observed) == 1:
            # Simulate a concurrent spec update landing before this reconcile writes.
            key = (resource.kind, resource.metadata.namespace, resource.metadata.name)
            row = raw_store(runtime).get_row(*key)
            assert row is not None
            stored = raw_store(runtime).update_row(
                *key,
                row.resource_version,
                spec=dict(row.spec),
                status=dict(row.status),
                generation=row.generation + 1,
                schema_version=row.schema_version,
                schema_hash=row.schema_hash,
            )
            runtime._cache[key] = stored.to_resource()
            try:
                await api.status({"seen": "stale"})
            except ResourceConflict:
                return
            raise AssertionError("stale status write should conflict")
        await api.status({"seen": "written"})

    doc_controller.on_reconcile = on_reconcile
    await create(runtime, "p/Doc", "a", {"title": "one"})
    assert len(doc_controller.reconciles) >= 2
    assert len(observed) == 2 and observed[0] == 1 and observed[1] == 2
    assert get_one(runtime, "p/Doc", "a").status["seen"] == "written"


async def test_list_watch_filters_since_and_replay(tmp_path):
    runtime, _ = make_runtime(tmp_path)
    events: list[Any] = []
    one = runtime.watch(lambda event: events.append(event))
    await create(runtime, "p/Doc", "d1", {"title": "d1"})
    events_after_doc = list(events)
    await runtime.set_session("s1")
    await create(runtime, "p/Note", "n1", {"text": "n1"})
    await create(runtime, "p/Task", "t1", {"label": "t1"})

    rows, version = runtime.list()
    assert {(row.kind, row.metadata.name) for row in rows} == {
        ("p/Doc", "d1"),
        ("p/Note", "n1"),
        ("p/Task", "t1"),
    }
    assert version == raw_store(runtime).current_version()
    rows, _ = runtime.list(kind="p/Note")
    assert [row.metadata.name for row in rows] == ["n1"]
    rows, _ = runtime.list(namespace="s1")
    assert {row.metadata.name for row in rows} == {"n1"}
    cursor = rows[0].metadata.resource_version
    rows, _ = runtime.list(since=version)
    assert rows == ()
    rows, _ = runtime.list(kind="p/Doc", since=0)
    assert [row.metadata.name for row in rows] == ["d1"]

    kind_filtered: list[Any] = []
    ns_filtered: list[Any] = []
    k_watch = runtime.watch(lambda event: kind_filtered.append(event), kind="p/Task")
    n_watch = runtime.watch(
        lambda event: ns_filtered.append(event), namespace="s1"
    )
    await patch(runtime, "p/Doc", "d1", {"title": "d2"})
    await patch(runtime, "p/Note", "n1", {"text": "n2"})
    assert all(event.resource.kind == "p/Task" for event in kind_filtered)
    assert ns_filtered and all(
        event.resource.metadata.namespace == "s1" for event in ns_filtered
    )

    # Replay from a cursor returns only newer events, in resource-version order.
    replayed: list[Any] = []
    replay_watch = runtime.watch(
        lambda event: replayed.append(event), since=cursor
    )
    assert replayed == sorted(replayed, key=lambda event: event.resource_version)
    assert all(event.resource_version > cursor for event in replayed)
    assert replayed
    replay_watch.cancel()
    k_watch.cancel()
    n_watch.cancel()
    one.cancel()
    # Cancelled watchers receive nothing more and handler failures don't break writes.
    before = len(events_after_doc)
    await patch(runtime, "p/Doc", "d1", {"title": "d3"})
    assert len(events_after_doc) == before

    failing = runtime.watch(lambda event: (_ for _ in ()).throw(RuntimeError("bad")))
    ok = await patch(runtime, "p/Doc", "d1", {"title": "d4"})
    assert ok.ok
    failing.cancel()


async def test_history_is_bounded_and_replays_within_retained_window(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(constants, "RESOURCE_HISTORY_LIMIT", 4)
    runtime, controllers = make_runtime(tmp_path)
    controllers["p/Doc"].status_fn = None
    await create(runtime, "p/Doc", "d", {"title": "0"})
    for index in range(1, 9):
        assert (await patch(runtime, "p/Doc", "d", {"title": str(index)})).ok

    retained = list(runtime._history)
    assert len(retained) == 4
    versions = [event.resource_version for event in retained]
    assert versions == sorted(versions) and versions[0] > 1
    assert versions == list(range(versions[0], versions[0] + 4))

    cursor = retained[0].resource_version
    replayed: list[Any] = []
    watch = runtime.watch(lambda event: replayed.append(event), since=cursor)
    assert [event.resource_version for event in replayed] == versions[1:]
    assert all(event.op == "modified" for event in replayed)
    watch.cancel()

    boundary: list[Any] = []
    watch = runtime.watch(
        lambda event: boundary.append(event), since=versions[0] - 1
    )
    assert [event.resource_version for event in boundary] == versions
    watch.cancel()

    with pytest.raises(ResourceCursorExpired, match="re-list the resource snapshot"):
        runtime.watch(lambda event: None, since=versions[0] - 2)
    await runtime.shutdown()


async def test_in_window_replay_delivers_retained_deletion(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "RESOURCE_HISTORY_LIMIT", 6)
    runtime, controllers = make_runtime(tmp_path)
    controllers["p/Doc"].status_fn = None
    controllers["p/Task"].status_fn = None
    await create(runtime, "p/Doc", "a", {"title": "one"})
    await create(runtime, "p/Task", "b", {"label": "x"})
    await patch(runtime, "p/Task", "b", {"label": "y"})
    assert (await delete(runtime, "p/Doc", "a")).ok
    for index in range(5):
        assert (
            await patch(runtime, "p/Task", "b", {"label": f"y{index}"})
        ).ok

    # Versions 1..3 were evicted; a deletion at 4 and changes 5..9 remain.
    replayed: list[Any] = []
    watch = runtime.watch(lambda event: replayed.append(event), since=3)
    assert [event.resource_version for event in replayed] == [4, 5, 6, 7, 8, 9]
    assert [
        (event.op, event.resource.metadata.name) for event in replayed
    ] == [
        ("deleted", "a"),
        ("modified", "b"),
        ("modified", "b"),
        ("modified", "b"),
        ("modified", "b"),
        ("modified", "b"),
    ]
    watch.cancel()
    await runtime.shutdown()


async def test_watch_rejects_expired_cursor_instead_of_partial_replay(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(constants, "RESOURCE_HISTORY_LIMIT", 3)
    runtime, controllers = make_runtime(tmp_path)
    controllers["p/Doc"].status_fn = None
    controllers["p/Task"].status_fn = None
    await create(runtime, "p/Doc", "a", {"title": "one"})
    await create(runtime, "p/Task", "b", {"label": "x"})
    await patch(runtime, "p/Task", "b", {"label": "y"})
    assert (await delete(runtime, "p/Doc", "a")).ok
    for index in range(5):
        assert (
            await patch(runtime, "p/Task", "b", {"label": f"y{index}"})
        ).ok

    # History retains 7..9; creation of b (2) and deletion of a (4) are gone,
    # so replaying from 1 would leave a phantom and never register b.
    events: list[Any] = []
    with pytest.raises(ResourceCursorExpired, match="floor 6"):
        runtime.watch(events.append, since=1)
    assert events == []

    replayed: list[Any] = []
    watch = runtime.watch(lambda event: replayed.append(event), since=6)
    assert [event.resource_version for event in replayed] == [7, 8, 9]
    assert all(event.op == "modified" for event in replayed)
    watch.cancel()

    rows, version = runtime.list()
    assert version == 9
    assert [row.metadata.resource_version for row in rows] == [9]
    resumed: list[Any] = []
    watch = runtime.watch(lambda event: resumed.append(event), since=version)
    assert resumed == []
    watch.cancel()

    assert (await patch(runtime, "p/Task", "b", {"label": "after"})).ok
    assert events == []
    await runtime.shutdown()


async def test_history_pruned_on_leave_purge_and_cleared_on_shutdown(tmp_path):
    runtime, controllers = make_runtime(tmp_path)
    controllers["p/Doc"].status_fn = None
    controllers["p/Draft"].status_fn = None
    controllers["p/Note"].status_fn = None
    await create(runtime, "p/Doc", "doc", {"title": "keep"})
    await runtime.set_session("s1")
    await create(runtime, "p/Note", "n1", {"text": "one"})
    await patch(runtime, "p/Note", "n1", {"text": "two"})
    await create(runtime, "p/Draft", "d1", {"text": "draft"})
    assert any(
        event.resource.metadata.namespace == "s1" for event in runtime._history
    )

    await runtime.leave_session("s1")
    assert [event.resource_version for event in runtime._history] == [1]
    with pytest.raises(ResourceCursorExpired):
        runtime.watch(lambda event: None, since=3)

    await runtime.set_session("s1")
    await patch(runtime, "p/Draft", "d1", {"text": "again"})
    assert any(
        event.resource.metadata.namespace == "s1" for event in runtime._history
    )
    await runtime.purge_namespace("s1")
    history = list(runtime._history)
    assert [event.resource_version for event in history] == [1, 6]
    assert history[-1].op == "deleted"
    assert history[-1].resource.metadata.name == "d1"

    # A cursor at the last pre-purge version replays the purge deletion; an
    # older cursor must re-list because prior session churn was pruned.
    replayed: list[Any] = []
    watch = runtime.watch(lambda event: replayed.append(event), since=5)
    assert [
        (event.resource_version, event.op, event.resource.metadata.name)
        for event in replayed
    ] == [(6, "deleted", "d1")]
    watch.cancel()
    with pytest.raises(ResourceCursorExpired):
        runtime.watch(lambda event: None, since=1)

    await runtime.shutdown()
    assert runtime._history == []


async def test_restarted_runtime_rejects_cursor_older_than_loaded_history(tmp_path):
    path = tmp_path / "resources.db"
    store = SQLiteStore(path)
    runtime, controllers = make_runtime(tmp_path, store=store)
    controllers["p/Doc"].status_fn = None
    await create(runtime, "p/Doc", "d", {"title": "one"})
    await patch(runtime, "p/Doc", "d", {"title": "two"})
    await runtime.shutdown()

    runtime2, controllers2 = make_runtime(tmp_path, store=SQLiteStore(path))
    controllers2["p/Doc"].status_fn = None
    with pytest.raises(ResourceCursorExpired):
        runtime2.watch(lambda event: None, since=1)
    replayed: list[Any] = []
    watch = runtime2.watch(lambda event: replayed.append(event), since=2)
    assert replayed == []
    watch.cancel()
    await runtime2.shutdown()


async def test_session_scope_activation_unload_purge_and_restart(tmp_path):
    path = tmp_path / "resources.db"
    store = SQLiteStore(path)
    black_box: list[Event] = []
    runtime, controllers = make_runtime(
        tmp_path, store=store, emit=black_box.append
    )
    doc_ctrl = controllers["p/Doc"]
    # Session resources need an active session or an explicit namespace.
    denied = await create(runtime, "p/Draft", "d1", {"text": "x"})
    assert not denied.ok and "active session" in denied.error

    created_doc = await create(runtime, "p/Doc", "doc", {"title": "durable"})
    assert created_doc.ok
    await runtime.set_session("s1")
    assert runtime.active_session == "s1"
    draft = await create(runtime, "p/Draft", "d1", {"text": "draft"})
    note = await create(runtime, "p/Note", "n1", {"text": "note"})
    assert draft.ok and note.ok
    rows, _ = runtime.list()
    assert {row.metadata.name for row in rows} == {"doc", "d1", "n1"}
    assert runtime.get("p/Draft", "s1", "d1") is not None
    assert runtime.get("p/Note", "s1", "n1") is not None
    # Persisted session row is in SQLite; ephemeral Note is memory only.
    assert store.get_row("p/Draft", "s1", "d1") is not None
    assert store.get_row("p/Note", "s1", "n1") is None

    # Leaving unloads the session's cache without deleting the persisted row.
    await runtime.set_session(None)
    assert runtime.active_session is None
    rows, _ = runtime.list()
    assert [row.metadata.name for row in rows] == ["doc"]
    assert store.get_row("p/Draft", "s1", "d1") is not None

    # Re-entering reloads the persisted session row (ephemeral is gone).
    await runtime.set_session("s1")
    rows, _ = runtime.list(namespace="s1")
    assert [row.metadata.name for row in rows] == ["d1"]
    assert runtime.get("p/Note", "s1", "n1") is None

    # Purge deletes the namespace's session rows, broadcasts, and clears state.
    watch_events: list[Any] = []
    watch = runtime.watch(lambda event: watch_events.append(event))
    await runtime.purge_namespace("s1")
    assert runtime.active_session is None
    assert runtime.get("p/Draft", "s1", "d1") is None
    assert store.get_row("p/Draft", "s1", "d1") is None
    assert runtime.list("p/Draft")[0] == ()
    assert runtime.get("p/Doc", "", "doc") is not None
    assert watch_events and watch_events[-1].op == "deleted"
    assert any(event.kind == EventKind.RESOURCE_DELETED for event in black_box)
    watch.cancel()

    # Persisted ephemeral-free state survives a restart; schema stamps stay.
    await runtime.shutdown()
    store2 = SQLiteStore(path)
    runtime2, _ = make_runtime(tmp_path, store=store2)
    loaded_rows, _ = runtime2.list("p/Doc")
    assert [row.metadata.name for row in loaded_rows] == ["doc"]
    loaded = loaded_rows[0]
    assert loaded.metadata.schema_version == "0.2.0"
    assert len(loaded.metadata.schema_hash) == 64
    assert loaded.metadata.generation == 1
    assert dict(loaded.spec) == {"title": "durable"}
    assert runtime2.list("p/Note")[0] == ()
    assert runtime2.list("p/Draft")[0] == ()
    assert doc_ctrl.deleted == []
    await runtime2.shutdown()


async def test_dispose_owner_revokes_ledger_and_drops_cache_but_keeps_persisted_rows(tmp_path):
    store = MemoryStore()
    bus_events: list[Event] = []
    runtime, controllers = make_runtime(tmp_path, store=store, emit=bus_events.append)
    await create(runtime, "p/Doc", "doc", {"title": "durable"})
    await create(runtime, "p/Task", "task", {"label": "ephemeral"})
    owner_events: list[Any] = []
    other_events: list[Any] = []
    owner_watch = runtime.watch(lambda event: owner_events.append(event), owner="p")
    other_watch = runtime.watch(lambda event: other_events.append(event), owner="front")

    await runtime.dispose_owner("p")
    assert [item.type for item in runtime.definitions()] == [
        "core/Notice",
        "core/StatusItem",
    ]
    assert runtime.list()[0] == ()
    assert runtime.get("p/Doc", "", "doc") is None
    # Persisted row retained; ephemeral Task never entered the store.
    assert store.get_row("p/Doc", "", "doc") is not None
    assert store.get_row("p/Task", "", "task") is None
    assert owner_watch.cancelled
    assert any(event.op == "deleted" and event.resource.kind == "p/Task" for event in other_events)
    assert any(event.kind == EventKind.RESOURCE_DELETED for event in bus_events)
    assert not owner_events or all(event.resource.kind != "core/Notice" for event in owner_events)
    # Disposed controller is gone: actions and intents for the kind are rejected.
    reply = await create(runtime, "p/Doc", "again", {"title": "x"})
    assert not reply.ok and "unknown resource kind" in reply.error
    assert controllers["p/Doc"].reconciles
    other_watch.cancel()


async def test_reload_and_shutdown_lifecycle_with_task_group(tmp_path):
    path = tmp_path / "resources.db"
    store = SQLiteStore(path)
    bus_events: list[Event] = []
    async with anyio.create_task_group() as tg:
        runtime, controllers = make_runtime(
            tmp_path, store=store, task_group=tg, emit=bus_events.append
        )
        doc_ctrl = controllers["p/Doc"]
        watch = runtime.watch(lambda event: None)
        reply = await create(runtime, "p/Doc", "a", {"title": "one"})
        assert reply.ok
        await anyio.sleep(0.05)
        assert len(doc_ctrl.reconciles) == 1

        # Reload keeps instances and cursors while re-reconciling active resources.
        before_version = runtime.list()[1]
        await runtime.reload()
        await anyio.sleep(0.05)
        assert len(doc_ctrl.reconciles) == 2
        assert runtime.get("p/Doc", "", "a") is not None
        assert runtime.list()[1] >= before_version

        await runtime.shutdown()
        assert watch.cancelled
        after = await create(runtime, "p/Doc", "b", {"title": "no"})
        assert not after.ok and "shutting down" in after.error
        assert runtime.list() == ((), 0)
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_cross_runtime_conflict_and_data_version_synchronisation(tmp_path):
    path = tmp_path / "resources.db"
    store_a = SQLiteStore(path)
    store_b = SQLiteStore(path)
    runtime_a, _ = make_runtime(tmp_path, store=store_a)
    runtime_b, _ = make_runtime(tmp_path, store=store_b)
    try:
        created = await create(runtime_a, "p/Doc", "a", {"title": "one"})
        assert created.ok
        # B sees A's committed row through its data_version check even without
        # an explicit list from A.
        assert runtime_b.list("p/Doc")[0][0].metadata.name == "a"
        loaded_b = runtime_b.get("p/Doc", "", "a")
        assert loaded_b is not None
        stale_version = loaded_b.metadata.resource_version
        assert (
            await patch(runtime_a, "p/Doc", "a", {"title": "two"}, resource_version=stale_version)
        ).ok
        conflict = await patch(
            runtime_b, "p/Doc", "a", {"title": "lost"}, resource_version=stale_version
        )
        assert not conflict.ok and "version conflict" in conflict.error
        assert get_one(runtime_b, "p/Doc", "a").spec["title"] == "two"
    finally:
        await runtime_a.shutdown()
        await runtime_b.shutdown()


async def test_concurrent_deletions_sharing_snapshot_version_reach_watchers(tmp_path):
    path = tmp_path / "resources.db"
    store_a = SQLiteStore(path)
    store_b = SQLiteStore(path)
    runtime_a, controllers_a = make_runtime(tmp_path, store=store_a)
    runtime_b, controllers_b = make_runtime(tmp_path, store=store_b)
    controllers_a["p/Doc"].status_fn = None
    controllers_b["p/Doc"].status_fn = None
    try:
        assert (await create(runtime_a, "p/Doc", "one", {"title": "one"})).ok
        assert (await create(runtime_a, "p/Doc", "two", {"title": "two"})).ok
        rows, cursor = runtime_b.list("p/Doc")
        assert [row.metadata.name for row in rows] == ["one", "two"]
        assert cursor == 2
        live: list[Any] = []
        watch = runtime_b.watch(live.append, kind="p/Doc")
        assert (await delete(runtime_a, "p/Doc", "one")).ok
        assert (await delete(runtime_a, "p/Doc", "two")).ok
        assert runtime_b.list("p/Doc")[0] == ()
        assert sorted(
            (event.op, event.resource.metadata.name, event.resource_version)
            for event in live
        ) == [("deleted", "one", 4), ("deleted", "two", 4)]
        replay: list[Any] = []
        replay_watch = runtime_b.watch(replay.append, kind="p/Doc", since=cursor)
        assert sorted(
            (event.op, event.resource.metadata.name, event.resource_version)
            for event in replay
        ) == [("deleted", "one", 4), ("deleted", "two", 4)]
        watch.cancel()
        replay_watch.cancel()
    finally:
        await runtime_a.shutdown()
        await runtime_b.shutdown()


async def test_cross_runtime_commit_during_list_cursor_read_is_not_skipped(tmp_path, monkeypatch):
    path = tmp_path / "resources.db"
    store_a = SQLiteStore(path)
    store_b = SQLiteStore(path)
    runtime_a, controllers_a = make_runtime(tmp_path, store=store_a)
    runtime_b, controllers_b = make_runtime(tmp_path, store=store_b)
    controllers_a["p/Doc"].status_fn = None
    controllers_b["p/Doc"].status_fn = None
    try:
        assert (await create(runtime_a, "p/Doc", "first", {"title": "first"})).ok
        runtime_b.definitions()  # start B with the first row loaded
        assert (await create(runtime_a, "p/Doc", "trigger", {"title": "trigger"})).ok

        # Commit through runtime A's store right after runtime B's cache sync,
        # where the old list() read its cursor from the store.
        original = runtime_b._reload_external_locked
        fired = False

        def reload_then_commit() -> list[Any]:
            nonlocal fired
            events = original()
            if not fired:
                fired = True
                commit = runtime_a._commit_intent(
                    ResourceIntent(
                        op="create",
                        kind="p/Doc",
                        name="raced",
                        spec={"title": "raced"},
                        request_id="raced",
                    )
                )
                assert commit is not None
            return events

        monkeypatch.setattr(runtime_b, "_reload_external_locked", reload_then_commit)
        rows, cursor = runtime_b.list()
        assert fired
        assert [row.metadata.name for row in rows] == ["first", "trigger"]
        assert cursor == max(row.metadata.resource_version for row in rows)
        rows, _ = runtime_b.list(since=cursor)
        assert [row.metadata.name for row in rows] == ["raced"]
        events: list[Any] = []
        watch = runtime_b.watch(events.append, since=cursor)
        assert [
            (event.op, event.resource.metadata.name)
            for event in events
        ] == [("added", "raced")]
        assert events[0].resource_version == cursor + 1
        watch.cancel()
    finally:
        await runtime_a.shutdown()
        await runtime_b.shutdown()


async def test_durable_cross_process_watch_polling(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "RESOURCE_POLL_INTERVAL", 0.01)
    path = tmp_path / "resources.db"
    store_a = SQLiteStore(path)
    store_b = SQLiteStore(path)
    async with anyio.create_task_group() as tg:
        runtime_a, _ = make_runtime(tmp_path, store=store_a)
        runtime_b, _ = make_runtime(tmp_path, store=store_b, task_group=tg)
        seen: list[Any] = []
        watch = runtime_b.watch(lambda event: seen.append(event), kind="p/Doc")
        await anyio.sleep(0.03)
        assert (await create(runtime_a, "p/Doc", "a", {"title": "one"})).ok
        with anyio.fail_after(2.0):
            while not any(event.resource.metadata.name == "a" for event in seen):
                await anyio.sleep(0.02)
        assert seen[-1].op == "added"
        watch.cancel()
        await runtime_a.shutdown()
        await runtime_b.shutdown()
        tg.cancel_scope.cancel()


async def test_builtin_notice_and_status_item_data_and_actions(tmp_path):
    runtime = ResourceRuntime(resources=(), store=MemoryStore())
    created = await runtime.apply(
        ResourceIntent(
            op="create",
            kind="core/Notice",
            name="n1",
            spec={"level": "warning", "text": "careful", "source": "core"},
            request_id="n1",
        )
    )
    assert created.ok
    notice = runtime.get("core/Notice", "", "n1")
    assert notice is not None
    assert notice.metadata.generation == 1
    assert dict(notice.status)["text"] == "careful"
    assert dict(notice.status)["level"] == "warning"
    assert dict(notice.status)["dismissed"] is False

    dismissed = await runtime.apply(
        ResourceIntent(
            op="action", kind="core/Notice", name="n1", action="dismiss"
        )
    )
    assert dismissed.ok
    notice = runtime.get("core/Notice", "", "n1")
    assert notice is not None
    assert notice.metadata.generation == 2
    assert dict(notice.spec)["dismissed"] is True
    assert dict(notice.status)["dismissed"] is True

    item = await runtime.apply(
        ResourceIntent(
            op="create",
            kind="core/StatusItem",
            name="model",
            spec={"id": "model", "value": "gpt", "active": True},
        )
    )
    assert item.ok
    status = runtime.get("core/StatusItem", "", "model")
    assert status is not None
    assert dict(status.status) == {"id": "model", "value": "gpt", "active": True}


async def test_request_reconcile_triggers_controller_without_state_changes(tmp_path):
    async with anyio.create_task_group() as tg:
        runtime, controller = make_runtime(tmp_path, task_group=tg)
        doc_controller = controller["p/Doc"]
        assert (await create(runtime, "p/Doc", "a", {"title": "one"})).ok
        await anyio.sleep(0.05)
        assert len(doc_controller.reconciles) == 1
        before = get_one(runtime, "p/Doc", "a")

        # Unknown kind, unknown resource, missing name and absent controllers
        # are all silent no-ops.
        runtime.request_reconcile("p/Ghost", "", "a")
        runtime.request_reconcile("p/Doc", "", "missing")
        runtime.request_reconcile("p/Doc", "", "")
        runtime.request_reconcile("core/StatusItem", "", "none")
        await anyio.sleep(0.05)
        assert len(doc_controller.reconciles) == 1

        runtime.request_reconcile("p/Doc", "", "a")
        with anyio.fail_after(2):
            while len(doc_controller.reconciles) < 2:
                await anyio.sleep(0.01)
        after = get_one(runtime, "p/Doc", "a")
        assert after.metadata.generation == before.metadata.generation == 1
        assert after.metadata.resource_version == before.metadata.resource_version
        assert dict(after.spec) == dict(before.spec) == {"title": "one"}
        assert dict(after.status) == dict(before.status) == {"seen": "one"}

        # A closed runtime ignores the trigger too.
        await runtime.shutdown()
        runtime.request_reconcile("p/Doc", "", "a")
        assert len(doc_controller.reconciles) == 2
        tg.cancel_scope.cancel()


async def test_request_reconcile_ignored_before_start(tmp_path):
    loaded = loaded_resources(tmp_path)
    runtime = ResourceRuntime(resources=(loaded,), store=MemoryStore())
    runtime.request_reconcile("p/Doc", "", "a")
    assert runtime._started is False
    assert runtime.definitions()[0].type == "core/Notice"


async def test_real_context_exposes_resource_methods_and_ownership(tmp_path, monkeypatch):
    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path / "state"))
    loaded = loaded_resources(tmp_path)
    module = None
    for item in sys.modules.values():
        item_file = getattr(item, "__file__", None)
        if isinstance(item_file, str) and Path(item_file).resolve().parent == loaded.package_dir:
            module = item
            break
    assert module is not None
    source = PluginSource(
        key=loaded.owner, cls=module.TestPlugin, dist="p", version="0.2.0"
    )
    plan = solve([loaded.owner], {loaded.owner: source}, AppConfig(), "default")
    async with anyio.create_task_group() as tg:
        ctx = RealContext(plan=plan, config=AppConfig(), task_group=tg)
        controller = RecordingController(status_fn=status_for("Note"))
        with ctx.installing("p"):
            ctx.register_resource_controller("Note", controller)
            watch = ctx.watch_resources(lambda event: None)
        assert [d.type for d in ctx.resource_definitions()][:2] == [
            "core/Notice",
            "core/StatusItem",
        ]
        assert ctx.resource_definition("p/Note") is not None
        await ctx.set_resource_session("s1")
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create", kind="p/Note", name="n1", spec={"text": "hi"}, request_id="c"
            )
        )
        assert reply.ok
        with anyio.fail_after(2):
            while len(controller.reconciles) < 1:
                await anyio.sleep(0.01)
        await anyio.sleep(0.02)
        rows, version = ctx.list_resources("p/Note", "s1")
        assert [row.metadata.name for row in rows] == ["n1"]
        assert version >= rows[0].metadata.resource_version
        assert ctx.resources.definition("p/Note") is not None
        before = rows[0]
        ctx.request_resource_reconcile("p/Note", "s1", "n1")
        with anyio.fail_after(2):
            while len(controller.reconciles) < 2:
                await anyio.sleep(0.01)
        after = ctx.resources.get("p/Note", "s1", "n1")
        assert after is not None
        assert after.metadata.generation == before.metadata.generation == 1
        assert after.metadata.resource_version == before.metadata.resource_version
        await ctx.purge_resource_namespace("s1")
        assert ctx.list_resources("p/Note", "s1")[0] == ()
        problems = await ctx.dispose("p")
        assert problems == []
        assert watch.cancelled
        assert ctx.resource_definition("p/Note") is None
        await ctx.shutdown_resources()
        tg.cancel_scope.cancel()

async def test_assembly_runtime_namespace_defaults_apply_to_get_and_reconcile(tmp_path):
    async with anyio.create_task_group() as tg:
        loaded = loaded_resources(tmp_path)
        runtime = ResourceRuntime(
            resources=(loaded,), store=MemoryStore(), task_group=tg, runtime_id="rt-1"
        )
        controller = RecordingController(status_fn=status_for("Task"))
        runtime.register_controller("p", "Task", controller)
        reply = await runtime.apply(
            ResourceIntent(
                op="create", kind="p/Task", name="t1", spec={"label": "x"}
            )
        )
        assert reply.ok
        created = runtime.list("p/Task")[0][0]
        assert created.metadata.namespace == "rt-1"
        with anyio.fail_after(2):
            while len(controller.reconciles) < 1:
                await anyio.sleep(0.01)
        await anyio.sleep(0.02)
        # Callers that omit the namespace address the runtime's assembly scope.
        assert runtime.get("p/Task", "", "t1") is not None
        runtime.request_reconcile("p/Task", "", "t1")
        with anyio.fail_after(2):
            while len(controller.reconciles) < 2:
                await anyio.sleep(0.01)
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_watch_buffers_live_events_during_replay_and_delivers_in_order(
    tmp_path,
):
    # Regression for #88: live commits landing while the attach-time replay
    # loop is delivering (a slow handler) must not overtake or interleave
    # with the replayed events, and the handler must never run concurrently.
    runtime, controllers = make_runtime(tmp_path)
    controllers["p/Doc"].status_fn = None
    try:
        assert (await create(runtime, "p/Doc", "one", {"title": "one"})).ok
        assert (await create(runtime, "p/Doc", "two", {"title": "two"})).ok

        order: list[int] = []
        state = {"active": 0, "max_active": 0}
        lock = threading.Lock()
        in_replay = threading.Event()
        gate = threading.Event()

        def handler(event: Any) -> None:
            with lock:
                order.append(event.resource_version)
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            if event.resource_version == 2:
                in_replay.set()
                gate.wait(5)
            with lock:
                state["active"] -= 1

        done = threading.Event()

        def run_watch() -> None:
            runtime.watch(handler, since=1)
            done.set()

        thread = threading.Thread(target=run_watch)
        thread.start()
        assert in_replay.wait(5)

        # Live commits land while the replayed event's handler is blocked.
        for name in ("one", "two"):
            assert (
                await patch(runtime, "p/Doc", name, {"title": f"{name}-x"})
            ).ok
        gate.set()
        thread.join(5)
        assert done.is_set()

        # Replayed version 2 first, then the buffered live events in order.
        assert order == [2, 3, 4]
        assert state["max_active"] == 1
    finally:
        await runtime.shutdown()
