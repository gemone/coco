"""Upgrade and migration orchestration: ordering, rollback, quarantine, SQL isolation."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import anyio
import pytest

from coco.api.errors import MigrationError, ResourceConflict
from coco.api.models import Event, EventKind
from coco.api.resources import (
    Resource,
    ResourceController,
    ResourceIntent,
    ViewRef,
)
from coco.core.discovery import PluginSource
from coco.core.resources.definitions import (
    MigrationDirSpec,
    MigrationFileSpec,
    load_plugin_resources,
)
from coco.core.resources.migrations import (
    apply_migration_group,
    pending_down_files,
    pending_files,
)
from coco.core.resources.runtime import ResourceRuntime
from coco.core.resources.store import (
    MemoryStore,
    SQLiteStore,
    StoredRow,
)

pytestmark = pytest.mark.anyio

DOC_YAML = """
kind: Doc
scope: user
retention: durable
spec:
  stage: {type: text, default: ""}
status:
  ok: {type: bool, default: false}
views: {}
actions: {}
"""

DOC_OLD_YAML = """
kind: Doc
scope: user
retention: durable
spec:
  old_stage: {type: text, default: ""}
status: {}
views: {}
actions: {}
"""


def make_plugin(
    tmp_path: Path,
    *,
    version: str,
    definition: str = DOC_YAML,
    migrations: dict[str, str] | None = None,
) -> PluginSource:
    root = tmp_path / f"pkg_{uuid.uuid4().hex[:8]}"
    (root / "resources").mkdir(parents=True)
    (root / "resources" / "doc.yaml").write_text(definition, encoding="utf-8")
    for rel, content in (migrations or {}).items():
        path = root / "migrations" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    module_name = f"migration_test_{uuid.uuid4().hex[:8]}"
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
    return PluginSource(
        key="p",
        cls=module.TestPlugin,
        dist="coco-p",
        version=version,
    )


def row(
    name: str = "a",
    *,
    spec: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    schema_version: str = "0.1.0",
    schema_hash: str = "old-hash",
    uid: str = "uid-1",
    labels: dict[str, str] | None = None,
    annotations: dict[str, str] | None = None,
    generation: int = 1,
    namespace: str = "",
) -> StoredRow:
    return StoredRow(
        kind="p/Doc",
        namespace=namespace,
        name=name,
        uid=uid,
        schema_version=schema_version,
        schema_hash=schema_hash,
        labels=labels if labels is not None else {"l": "1"},
        annotations=annotations if annotations is not None else {"a": "2"},
        resource_version=0,
        generation=generation,
        created_at=10.0,
        spec=spec if spec is not None else {},
        status=status if status is not None else {},
    )


def first_definition(loaded: Any, kind: str = "Doc") -> Any:
    return next(item for item in loaded.definitions if item.kind == kind)


async def test_migrations_run_in_pep440_and_filename_order_and_record_checksums(tmp_path):
    migrations = {
        "0.9.0/0001-step.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: set, path: spec.stage, value: a}\n"
            "  - {op: remove, path: spec.legacy_id}\n"
        ),
        "0.9.0/0002-step.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: map-values, path: spec.stage, mapping: {a: b}}\n"
        ),
        "0.10.0/0001-step.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: set, path: spec.stage, value: c}\n"
        ),
        "0.10.0/0002-step.sql": (
            "UPDATE resources SET spec = json_set(spec, '$.stage', 'd') "
            "WHERE kind = 'Doc';"
        ),
        "0.10.0/0003-step.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: map-values, path: spec.stage, mapping: {d: e}}\n"
        ),
    }
    source = make_plugin(tmp_path, version="0.10.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    original = store.create_row(
        row(
            spec={"stage": "old", "legacy_id": "L"},
            labels={"keep": "yes"},
            annotations={"note": "n"},
            generation=1,
        )
    )
    errors: list[Event] = []
    runtime = ResourceRuntime(
        resources=(loaded,), store=store, emit=errors.append
    )
    await runtime.start()
    migrated = runtime.get("p/Doc", "", "a")
    assert migrated is not None
    assert dict(migrated.spec) == {"stage": "e"}
    assert dict(migrated.status) == {"ok": False}
    assert migrated.metadata.uid == "uid-1"
    assert migrated.metadata.labels == {"keep": "yes"}
    assert migrated.metadata.annotations == {"note": "n"}
    assert migrated.metadata.schema_version == "0.10.0"
    assert migrated.metadata.schema_hash == definition.schema_hash
    assert migrated.metadata.generation == 2
    assert migrated.metadata.resource_version > original.resource_version
    assert not [event for event in errors if event.kind == EventKind.ERROR]

    stored = store.get_row("p/Doc", "", "a")
    assert stored is not None
    assert stored.schema_version == "0.10.0"
    assert stored.schema_hash == definition.schema_hash
    assert dict(stored.spec) == {"stage": "e"}
    assert stored.generation == 2
    for directory in loaded.migrations:
        for file in directory.files:
            assert (
                store.migration_checksum("p", file.target_version, file.name)
                == file.checksum
            )
    # Restarting with the same schema version keeps the row and does not re-run.
    await runtime.shutdown()
    again = ResourceRuntime(resources=(loaded,), store=store, emit=errors.append)
    await again.start()
    reloaded = again.get("p/Doc", "", "a")
    assert reloaded is not None and dict(reloaded.spec) == {"stage": "e"}
    assert reloaded.metadata.resource_version == migrated.metadata.resource_version
    assert not [event for event in errors if event.kind == EventKind.ERROR]
    await again.shutdown()


async def test_schema_hash_restamp_without_migrations(tmp_path):
    source = make_plugin(tmp_path, version="0.2.0")
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    same_hash = row(
        "a",
        schema_version="0.1.0",
        schema_hash=definition.schema_hash,
        spec={"stage": "x"},
        status={"ok": True},
    )
    old_hash = row(
        "b",
        schema_version="0.1.0",
        schema_hash="stale-hash",
        spec={"stage": "y"},
        status={"ok": False},
    )
    store.create_row(same_hash)
    store.create_row(old_hash)
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    first = runtime.get("p/Doc", "", "a")
    second = runtime.get("p/Doc", "", "b")
    assert first is not None and second is not None
    assert first.metadata.schema_version == "0.2.0"
    assert first.metadata.schema_hash == definition.schema_hash
    assert second.metadata.schema_version == "0.2.0"
    assert second.metadata.schema_hash == definition.schema_hash
    assert first.metadata.generation == 1 and second.metadata.generation == 1
    stored_a = store.get_row("p/Doc", "", "a")
    stored_b = store.get_row("p/Doc", "", "b")
    assert stored_a is not None and stored_a.schema_version == "0.2.0"
    assert stored_b is not None and stored_b.schema_hash == definition.schema_hash
    await runtime.shutdown()


async def test_migration_failure_rolls_back_group_and_quarantines(tmp_path):
    migrations = {
        "0.2.0/0001-move.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: move, from: spec.legacy, to: spec.stage}\n"
        ),
        "0.2.0/0002-break.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: convert, path: spec.stage, to: int}\n"
        ),
    }
    source = make_plugin(tmp_path, version="0.2.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    one = store.create_row(row("a", spec={"legacy": "alpha"}))
    two = store.create_row(row("b", spec={"legacy": "beta"}))
    errors: list[Event] = []
    runtime = ResourceRuntime(
        resources=(loaded,), store=store, emit=errors.append
    )
    await runtime.start()
    assert runtime.list("p/Doc")[0] == ()
    # Original rows are untouched in the store: the whole group rolled back.
    for name, original, spec in (
        ("a", one, {"legacy": "alpha"}),
        ("b", two, {"legacy": "beta"}),
    ):
        stored = store.get_row("p/Doc", "", name)
        assert stored is not None
        assert stored.resource_version == original.resource_version
        assert stored.schema_version == "0.1.0"
        assert stored.schema_hash == "old-hash"
        assert dict(stored.spec) == spec
    quarantine_errors = [
        event
        for event in errors
        if event.kind == EventKind.ERROR
        and (event.detail or {}).get("category") == "resource"
        and "quarantined" in str((event.detail or {}).get("text", ""))
    ]
    assert len(quarantine_errors) == 1
    # No migration was recorded as applied for the failed group.
    for directory in loaded.migrations:
        for file in directory.files:
            assert store.migration_checksum("p", file.target_version, file.name) is None
    assert definition.version == "0.2.0"
    await runtime.shutdown()


async def test_quarantine_row_can_be_repaired_or_deleted_by_controller_migrate(tmp_path):
    migrations = {
        "0.2.0/0001-bad.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: convert, path: spec.stage, to: int}\n"
        )
    }
    source = make_plugin(tmp_path, version="0.2.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)

    class RepairController(ResourceController):
        def __init__(self, result: Callable[[Resource], Any]) -> None:
            self.result = result
            self.seen: list[str] = []

        async def reconcile(self, resource: Resource, api: Any) -> None:
            del resource, api

        async def on_action(
            self,
            resource: Resource | None,
            action: str,
            args: Mapping[str, Any],
            api: Any,
        ) -> str | ViewRef | None:
            del resource, action, args, api
            return None

        async def on_deleted(self, resource: Resource) -> None:
            del resource

        async def migrate(self, resource: Resource, api: Any) -> Any:
            del api
            self.seen.append(resource.metadata.name)
            return self.result(resource)

    # 1. migrate returns a repaired spec/status -> written back and stamped.
    store = MemoryStore()
    store.create_row(row("a", spec={"legacy": 1}))
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    controller = RepairController(
        lambda resource: {"spec": {"stage": "repaired"}, "status": {"ok": True}}
    )
    runtime.register_controller("p", "Doc", controller)
    await runtime.start()
    repaired = runtime.get("p/Doc", "", "a")
    assert repaired is not None
    assert repaired.metadata.schema_version == "0.2.0"
    assert repaired.metadata.schema_hash == definition.schema_hash
    assert dict(repaired.spec) == {"stage": "repaired"}
    assert dict(repaired.status) == {"ok": True}
    assert repaired.metadata.generation == 2
    assert controller.seen == ["a"]
    await runtime.shutdown()

    # 2. migrate returns None -> row stays quarantined and untouched.
    store = MemoryStore()
    original = store.create_row(row("a", spec={"legacy": 1}))
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    controller = RepairController(lambda resource: None)
    runtime.register_controller("p", "Doc", controller)
    await runtime.start()
    assert runtime.list("p/Doc")[0] == ()
    assert store.get_row("p/Doc", "", "a") == original
    assert controller.seen == ["a"]
    await runtime.shutdown()

    # 3. migrate uses api.apply to delete the quarantined row.
    store = MemoryStore()
    store.create_row(row("a", spec={"legacy": 1}))
    runtime = ResourceRuntime(resources=(loaded,), store=store)

    async def delete_via_api(resource: Resource, api: Any) -> None:
        reply = await api.apply(
            ResourceIntent(
                op="delete",
                kind=resource.kind,
                namespace=resource.metadata.namespace,
                name=resource.metadata.name,
            )
        )
        assert reply.ok

    class DeletingController(RepairController):
        async def migrate(self, resource: Resource, api: Any) -> Any:
            self.seen.append(resource.metadata.name)
            await delete_via_api(resource, api)
            return None

    controller = DeletingController(lambda resource: None)
    runtime.register_controller("p", "Doc", controller)
    await runtime.start()
    assert runtime.list("p/Doc")[0] == ()
    assert store.get_row("p/Doc", "", "a") is None
    await runtime.shutdown()


async def test_modified_applied_migration_file_errors_and_is_skipped(tmp_path):
    original_migration = (
        "kind: Doc\noperations:\n"
        "  - {op: move, from: spec.legacy, to: spec.stage}\n"
    )
    source = make_plugin(
        tmp_path,
        version="0.2.0",
        migrations={"0.2.0/0001-migrate.yaml": original_migration},
    )
    loaded = load_plugin_resources(source)
    store = MemoryStore()
    store.create_row(row("a", spec={"legacy": "x"}, schema_version="0.1.0"))
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    migrated = runtime.get("p/Doc", "", "a")
    assert migrated is not None and migrated.spec["stage"] == "x"
    recorded = store.migration_checksum("p", "0.2.0", "0001-migrate.yaml")
    assert recorded is not None
    await runtime.shutdown()

    # Edit the already-applied file; a new old-version row would need it.
    migration_file = loaded.package_dir / "migrations" / "0.2.0" / "0001-migrate.yaml"
    migration_file.write_text(
        original_migration + "  - {op: set, path: spec.stage, value: tampered}\n",
        encoding="utf-8",
    )
    reloaded = load_plugin_resources(source)
    assert reloaded.migrations[0].files[0].checksum != recorded
    store.create_row(row("b", spec={"legacy": "y"}, schema_version="0.1.0"))
    errors: list[Event] = []
    second = ResourceRuntime(resources=(reloaded,), store=store, emit=errors.append)
    await second.start()
    checksum_errors = [
        event
        for event in errors
        if event.kind == EventKind.ERROR
        and "checksum" in str((event.detail or {}).get("text", ""))
    ]
    assert len(checksum_errors) == 1
    assert "0001-migrate.yaml" in str((checksum_errors[0].detail or {})["text"])
    # The tampered migration was skipped, so the new old row failed validation
    # and was quarantined; its original row stays in the store untouched.
    assert second.get("p/Doc", "", "b") is None
    stored_b = store.get_row("p/Doc", "", "b")
    assert stored_b is not None and dict(stored_b.spec) == {"legacy": "y"}
    assert store.migration_checksum("p", "0.2.0", "0001-migrate.yaml") == recorded
    # The row migrated before the edit remains intact.
    kept = second.get("p/Doc", "", "a")
    assert kept is not None and kept.spec["stage"] == "x"
    assert kept.metadata.schema_version == "0.2.0"
    await second.shutdown()


async def test_sql_migration_can_update_delete_and_insert_rows(tmp_path):
    sql = (
        "DELETE FROM resources WHERE name = 'dropme';\n"
        "UPDATE resources SET spec = json_remove(json_set(spec, '$.stage', 'kept'), "
        "'$.legacy') WHERE name = 'keepme';\n"
        "INSERT INTO resources (kind, namespace, name, schema_version, spec, status) "
        "VALUES ('Doc', '', 'added', '0.1.0', '{\"stage\": \"new\"}', '{}');\n"
    )
    source = make_plugin(
        tmp_path, version="0.2.0", migrations={"0.2.0/0001-rows.sql": sql}
    )
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    store.create_row(row("keepme", spec={"legacy": "k"}, uid="uid-k"))
    store.create_row(row("dropme", spec={"legacy": "d"}))
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    rows, _ = runtime.list("p/Doc")
    assert {r.metadata.name for r in rows} == {"keepme", "added"}
    keep = runtime.get("p/Doc", "", "keepme")
    added = runtime.get("p/Doc", "", "added")
    assert keep is not None and dict(keep.spec) == {"stage": "kept"}
    assert keep.metadata.uid == "uid-k"
    assert keep.metadata.schema_version == "0.2.0"
    assert keep.metadata.schema_hash == definition.schema_hash
    assert added is not None and dict(added.spec) == {"stage": "new"}
    assert added.metadata.uid and added.metadata.generation == 1
    assert added.metadata.schema_version == "0.2.0"
    assert added.metadata.schema_hash == definition.schema_hash
    assert store.get_row("p/Doc", "", "dropme") is None
    assert store.migration_checksum("p", "0.2.0", "0001-rows.sql") is not None
    await runtime.shutdown()


async def test_sql_migration_invalid_result_rolls_back_group(tmp_path):
    sql = (
        "INSERT INTO resources (kind, namespace, name, schema_version, spec, status) "
        "VALUES ('Doc', '', 'bad', '0.1.0', '{\"unknown\": 1}', '{}');\n"
    )
    source = make_plugin(
        tmp_path, version="0.2.0", migrations={"0.2.0/0001-bad.sql": sql}
    )
    loaded = load_plugin_resources(source)
    store = MemoryStore()
    original = store.create_row(row("a", spec={"legacy": "x"}, schema_version="0.1.0"))
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    assert runtime.list("p/Doc")[0] == ()
    assert store.get_row("p/Doc", "", "bad") is None
    assert store.get_row("p/Doc", "", "a") == original
    await runtime.shutdown()


def test_yaml_migration_operations_apply_in_order():
    source = make_plugin(
        tmp_path=_tmp_dir(),
        version="0.2.0",
        definition="kind: Doc\nscope: user\nretention: durable\nspec: {}\nstatus: {}\n",
        migrations={
            "0.2.0/0001-ops.yaml": (
                "kind: Doc\noperations:\n"
                "  - {op: move, from: spec.a, to: spec.b}\n"
                "  - {op: remove, path: spec.gone}\n"
                "  - {op: set, path: spec.c, value: 1}\n"
                "  - {op: default, path: spec.d, value: 5}\n"
                "  - {op: default, path: spec.null, value: 7}\n"
                "  - {op: map-values, path: spec.e, mapping: {x: y}}\n"
                "  - {op: map-values, path: spec.other, mapping: {x: y}, default: z}\n"
                "  - {op: wrap, path: spec.f, field: inner}\n"
                "  - {op: unwrap, path: spec.g, field: inner}\n"
                "  - {op: convert, path: spec.n, to: int}\n"
                "  - {op: convert, path: spec.flag, to: bool}\n"
                "  - {op: convert, path: spec.tags, to: list, separator: ','}\n"
            )
        },
    )
    loaded = load_plugin_resources(source)
    working = apply_migration_group(
        [
            row(
                "a",
                spec={
                    "a": "moved",
                    "gone": True,
                    "null": None,
                    "e": "x",
                    "other": "q",
                    "f": "v",
                    "g": {"inner": "u", "extra": 1},
                    "n": "42",
                    "flag": "yes",
                    "tags": "a,b",
                },
                schema_version="0.1.0",
            )
        ],
        loaded.migrations,
        owner="p",
        old_version="0.1.0",
        checksum_of=lambda file: None,
    )
    assert len(working) == 1
    spec = working[0].spec
    assert spec["b"] == "moved" and "a" not in spec
    assert "gone" not in spec
    assert spec["c"] == 1 and spec["d"] == 5 and spec["null"] == 7
    assert spec["e"] == "y" and spec["other"] == "z"
    assert spec["f"] == {"inner": "v"} and spec["g"] == "u"
    assert spec["n"] == 42 and spec["flag"] is True and spec["tags"] == ["a", "b"]


def test_yaml_conversion_failure_raises_migration_error():
    source = make_plugin(
        tmp_path=_tmp_dir(),
        version="0.2.0",
        definition="kind: Doc\nscope: user\nretention: durable\nspec: {}\nstatus: {}\n",
        migrations={
            "0.2.0/0001-bad.yaml": (
                "kind: Doc\noperations:\n"
                "  - {op: convert, path: spec.n, to: int}\n"
            )
        },
    )
    loaded = load_plugin_resources(source)
    with pytest.raises(MigrationError, match="cannot convert"):
        apply_migration_group(
            [row("a", spec={"n": "not-a-number"}, schema_version="0.1.0")],
            loaded.migrations,
            owner="p",
            old_version="0.1.0",
            checksum_of=lambda file: None,
        )


def test_pending_files_sorts_dirs_and_files_by_version_and_name():
    def dir_spec(version: str, names: list[str]) -> MigrationDirSpec:
        from packaging.version import Version

        return MigrationDirSpec(
            target_version=version,
            parsed=Version(version),
            files=tuple(
                MigrationFileSpec(
                    plugin="p",
                    target_version=version,
                    name=name,
                    path=Path(name),
                    kind="yaml",
                    checksum="x",
                    content="",
                )
                for name in names
            ),
        )

    dirs = [
        dir_spec("0.10.0", ["0002-b.yaml", "0001-a.yaml"]),
        dir_spec("0.9.0", ["0002-b.yaml", "0001-a.yaml"]),
    ]
    ordered = pending_files(dirs, "0.1.0")
    assert [(f.target_version, f.name) for f in ordered] == [
        ("0.9.0", "0001-a.yaml"),
        ("0.9.0", "0002-b.yaml"),
        ("0.10.0", "0001-a.yaml"),
        ("0.10.0", "0002-b.yaml"),
    ]
    assert pending_files(dirs, "0.9.0")[0].target_version == "0.10.0"
    with pytest.raises(MigrationError, match="invalid schema version"):
        pending_files(dirs, "not-a-version")


@pytest.mark.parametrize(
    "script",
    [
        "CREATE TABLE evil (x INT);",
        "ATTACH DATABASE ':memory:' AS other;",
        "SELECT name FROM sqlite_master;",
        "PRAGMA table_info(resources);",
        "DROP TABLE resources;",
    ],
)
def test_sql_isolation_denies_operations_outside_the_resources_table(script):
    source = make_plugin(
        tmp_path=_tmp_dir(),
        version="0.2.0",
        definition="kind: Doc\nscope: user\nretention: durable\nspec: {}\nstatus: {}\n",
        migrations={"0.2.0/0001-sql.sql": script + "\n"},
    )
    loaded = load_plugin_resources(source)
    with pytest.raises(MigrationError, match="SQL migration failed"):
        apply_migration_group(
            [row("a", schema_version="0.1.0")],
            loaded.migrations,
            owner="p",
            old_version="0.1.0",
            checksum_of=lambda file: None,
        )


def test_sql_isolation_allows_temp_tables_and_json_functions():
    script = (
        "CREATE TEMP TABLE copied AS SELECT name, spec FROM resources;\n"
        "UPDATE resources SET status = json_set(status, '$.flag', 1),\n"
        "  spec = json_set(spec, '$.n', (SELECT COUNT(*) FROM copied));\n"
    )
    source = make_plugin(
        tmp_path=_tmp_dir(),
        version="0.2.0",
        definition="kind: Doc\nscope: user\nretention: durable\nspec: {}\nstatus: {}\n",
        migrations={"0.2.0/0001-sql.sql": script},
    )
    loaded = load_plugin_resources(source)
    working = apply_migration_group(
        [row("a", schema_version="0.1.0")],
        loaded.migrations,
        owner="p",
        old_version="0.1.0",
        checksum_of=lambda file: None,
    )
    assert len(working) == 1
    assert working[0].status == {"flag": 1}
    assert working[0].spec == {"n": 1}


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_replace_rows_is_atomic_and_allocates_versions(tmp_path, backend):
    store: Any = (
        MemoryStore()
        if backend == "memory"
        else SQLiteStore(tmp_path / "resources.db")
    )
    existing = store.create_row(row("a", spec={"stage": "old"}, schema_hash="h"))
    update = StoredRow(
        kind="p/Doc",
        namespace="",
        name="a",
        uid=existing.uid,
        schema_version="0.2.0",
        schema_hash="h2",
        labels=dict(existing.labels),
        annotations=dict(existing.annotations),
        resource_version=existing.resource_version,
        generation=2,
        created_at=existing.created_at,
        spec={"stage": "new"},
        status={},
    )
    insert = StoredRow(
        kind="p/Doc",
        namespace="",
        name="b",
        uid="uid-b",
        schema_version="0.2.0",
        schema_hash="h2",
        labels={},
        annotations={},
        resource_version=0,
        generation=1,
        created_at=1.0,
        spec={"stage": "b"},
        status={},
    )
    updated, inserted, deleted = store.replace_rows([update], [insert], [])
    assert updated[0].resource_version == existing.resource_version + 1
    assert inserted[0].resource_version == updated[0].resource_version + 1
    assert deleted == ()
    assert store.current_version() == inserted[0].resource_version

    # A conflicting insert rolls the whole call back, including the update.
    bad_insert = StoredRow(
        kind="p/Doc",
        namespace="",
        name="b",
        uid="uid-dup",
        schema_version="0.2.0",
        schema_hash="h2",
        labels={},
        annotations={},
        resource_version=0,
        generation=1,
        created_at=1.0,
        spec={},
        status={},
    )
    with pytest.raises(ResourceConflict):
        store.replace_rows([update], [bad_insert], [])
    still = store.get_row("p/Doc", "", "a")
    assert still is not None
    assert still.resource_version == updated[0].resource_version
    assert dict(still.spec) == {"stage": "new"}
    assert store.get_row("p/Doc", "", "b") is not None
    store.close()


def _tmp_dir() -> Path:
    import tempfile

    return Path(tempfile.mkdtemp(prefix="coco_mig_"))


async def test_pending_files_direction_ranges_and_order(tmp_path):
    up_ops = "kind: Doc\noperations: []\n"
    down_ops = "kind: Doc\noperations:\n  - {op: set, path: spec.stage, value: d}\n"
    migrations: dict[str, str] = {}
    for version in ("0.2.0", "0.5.0", "0.9.0", "1.0.0"):
        migrations[f"{version}/0001-a.yaml"] = up_ops
        migrations[f"{version}/0002-b.yaml"] = up_ops
        migrations[f"{version}/0001-a.down.yaml"] = down_ops
        migrations[f"{version}/0002-b.down.sql"] = (
            "UPDATE resources SET spec = json_set(spec, '$.stage', 'd') WHERE kind='Doc';"
        )
    source = make_plugin(tmp_path, version="0.4.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    # Migration directories above the plugin version are allowed at plan time.
    assert [item.target_version for item in loaded.migrations] == [
        "0.2.0",
        "0.5.0",
        "0.9.0",
        "1.0.0",
    ]
    up = pending_files(loaded.migrations, "0.1.0", current_version="0.9.0")
    assert [(f.target_version, f.name) for f in up] == [
        ("0.2.0", "0001-a.yaml"),
        ("0.2.0", "0002-b.yaml"),
        ("0.5.0", "0001-a.yaml"),
        ("0.5.0", "0002-b.yaml"),
        ("0.9.0", "0001-a.yaml"),
        ("0.9.0", "0002-b.yaml"),
    ]
    down = pending_files(
        loaded.migrations, "1.0.0", current_version="0.5.0", direction="down"
    )
    assert [(f.target_version, f.name, f.direction) for f in down] == [
        ("1.0.0", "0002-b.down.sql", "down"),
        ("1.0.0", "0001-a.down.yaml", "down"),
        ("0.9.0", "0002-b.down.sql", "down"),
        ("0.9.0", "0001-a.down.yaml", "down"),
    ]
    assert [
        (f.target_version, f.name) for f in pending_down_files(loaded.migrations, "1.0.0", "0.5.0")
    ] == [(f.target_version, f.name) for f in down]
    assert pending_files(loaded.migrations, "1.0.0", current_version="1.0.0", direction="down") == []


async def test_pending_down_files_rejects_missing_pair(tmp_path):
    source = make_plugin(
        tmp_path,
        version="0.2.0",
        migrations={
            "0.5.0/0001-a.yaml": "kind: Doc\noperations: []\n",
            "0.5.0/0002-b.yaml": "kind: Doc\noperations: []\n",
            "0.5.0/0002-b.down.yaml": "kind: Doc\noperations: []\n",
        },
    )
    loaded = load_plugin_resources(source)
    with pytest.raises(MigrationError, match="no paired down"):
        pending_files(
            loaded.migrations, "0.5.0", current_version="0.2.0", direction="down"
        )


async def test_up_migrations_skip_directories_above_definition_version(tmp_path):
    migrations = {
        "0.3.0/0001-fix.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: remove, path: spec.legacy}\n"
            "  - {op: set, path: spec.stage, value: fixed}\n"
        ),
        "0.9.0/0001-later.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: set, path: spec.stage, value: too_new}\n"
        ),
    }
    source = make_plugin(tmp_path, version="0.4.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    store = MemoryStore()
    store.create_row(row("a", spec={"legacy": "x"}, schema_version="0.2.0"))
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    migrated = runtime.get("p/Doc", "", "a")
    assert migrated is not None
    assert dict(migrated.spec) == {"stage": "fixed"}
    assert migrated.metadata.schema_version == "0.4.0"
    assert store.migration_checksum("p", "0.3.0", "0001-fix.yaml") is not None
    assert store.migration_checksum("p", "0.9.0", "0001-later.yaml") is None
    await runtime.shutdown()


async def test_explicit_downgrade_runs_down_even_when_current_schema_valid(tmp_path):
    # Rolling the plugin back from 0.1.1 to 0.1.0 cleans up the data the newer
    # version introduced, even when the old schema could validate the rows.
    migrations = {
        "0.1.1/0001-added.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: set, path: spec.stage, value: newer}\n"
        ),
        "0.1.1/0001-added.down.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: set, path: spec.stage, value: rolled_back}\n"
        ),
        "0.1.1/0002-extra.sql": (
            "INSERT INTO resources (kind, namespace, name, schema_version, spec, status) "
            "VALUES ('Doc', '', 'extra', '0.1.1', '{\"stage\": \"extra\"}', '{}');"
        ),
        "0.1.1/0002-extra.down.sql": (
            "DELETE FROM resources WHERE kind = 'Doc' AND name = 'extra';"
        ),
    }
    source = make_plugin(tmp_path, version="0.1.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    store.create_row(
        row(
            "a",
            schema_version="0.1.1",
            schema_hash="newer-hash",
            spec={"stage": "kept"},
            status={"ok": True},
            generation=3,
        )
    )
    store.create_row(
        row(
            "extra",
            schema_version="0.1.1",
            schema_hash="newer-hash",
            spec={"stage": "extra"},
            status={"ok": True},
        )
    )
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    kept = runtime.get("p/Doc", "", "a")
    assert kept is not None
    assert dict(kept.spec) == {"stage": "rolled_back"}
    assert kept.metadata.schema_version == "0.1.0"
    assert kept.metadata.schema_hash == definition.schema_hash
    assert kept.metadata.generation == 4
    # The row added by the newer version was deleted by its down SQL.
    assert store.get_row("p/Doc", "", "extra") is None
    assert runtime.get("p/Doc", "", "extra") is None
    assert store.migration_checksum(
        "p", "0.1.1", "0001-added.down.yaml", direction="down"
    ) is not None
    assert store.migration_checksum(
        "p", "0.1.1", "0002-extra.down.sql", direction="down"
    ) is not None
    await runtime.shutdown()


async def test_downgrade_without_pending_migrations_only_restamps(tmp_path):
    source = make_plugin(tmp_path, version="0.1.0")
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    store.create_row(
        row(
            "a",
            schema_version="0.1.1",
            schema_hash="newer-hash",
            spec={"stage": "kept"},
            status={"ok": True},
            generation=3,
        )
    )
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    kept = runtime.get("p/Doc", "", "a")
    assert kept is not None
    assert dict(kept.spec) == {"stage": "kept"}
    assert kept.metadata.schema_version == "0.1.0"
    assert kept.metadata.schema_hash == definition.schema_hash
    assert kept.metadata.generation == 3
    await runtime.shutdown()


async def test_auto_downgrade_runs_down_groups_desc_and_reversed_files(tmp_path):
    migrations = {
        "0.3.0/0001-a.yaml": "kind: Doc\noperations: []\n",
        "0.3.0/0001-a.down.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: remove, path: spec.legacy}\n"
            "  - {op: set, path: spec.stage, value: d3a}\n"
        ),
        "0.3.0/0002-b.yaml": "kind: Doc\noperations: []\n",
        "0.3.0/0002-b.down.sql": (
            "UPDATE resources SET spec = json_set(spec, '$.stage', 'd3b') "
            "WHERE kind = 'Doc';"
        ),
        "0.4.0/0001-c.yaml": "kind: Doc\noperations: []\n",
        "0.4.0/0001-c.down.yaml": (
            "kind: Doc\noperations:\n  - {op: set, path: spec.stage, value: d4}\n"
        ),
        "0.5.0/0001-d.yaml": "kind: Doc\noperations: []\n",
        "0.5.0/0001-d.down.sql": (
            "UPDATE resources SET spec = json_set(spec, '$.stage', 'd5') "
            "WHERE kind = 'Doc';"
        ),
    }
    source = make_plugin(tmp_path, version="0.2.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    definition = first_definition(loaded)
    store = MemoryStore()
    store.create_row(
        row(
            "a",
            schema_version="0.5.0",
            schema_hash="newer-hash",
            spec={"stage": "v5", "legacy": "L"},
            generation=2,
        )
    )
    errors: list[Event] = []
    runtime = ResourceRuntime(resources=(loaded,), store=store, emit=errors.append)
    await runtime.start()
    restored = runtime.get("p/Doc", "", "a")
    assert restored is not None
    assert dict(restored.spec) == {"stage": "d3a"}
    assert dict(restored.status) == {"ok": False}
    assert restored.metadata.schema_version == "0.2.0"
    assert restored.metadata.schema_hash == definition.schema_hash
    assert restored.metadata.generation == 3
    stored = store.get_row("p/Doc", "", "a")
    assert stored is not None
    assert stored.schema_version == "0.2.0"
    assert dict(stored.spec) == {"stage": "d3a"}
    assert not [event for event in errors if event.kind == EventKind.ERROR]
    for directory in loaded.migrations:
        for up_file in directory.files:
            assert up_file.down is not None
            assert (
                store.migration_checksum(
                    "p",
                    up_file.target_version,
                    up_file.down.name,
                    direction="down",
                )
                == up_file.down.checksum
            )
            assert (
                store.migration_checksum("p", up_file.target_version, up_file.name)
                is None
            )
    await runtime.shutdown()


async def test_down_migration_missing_file_rolls_back_and_quarantines(tmp_path):
    migrations = {
        "0.5.0/0001-a.yaml": "kind: Doc\noperations: []\n",
    }
    source = make_plugin(tmp_path, version="0.2.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    store = MemoryStore()
    original = store.create_row(
        row("a", schema_version="0.5.0", spec={"stage": "v5", "legacy": "L"})
    )
    errors: list[Event] = []
    runtime = ResourceRuntime(resources=(loaded,), store=store, emit=errors.append)
    await runtime.start()
    assert runtime.list("p/Doc")[0] == ()
    assert store.get_row("p/Doc", "", "a") == original
    assert any(
        event.kind == EventKind.ERROR
        and (event.detail or {}).get("category") == "resource"
        and "quarantined" in str((event.detail or {}).get("text", ""))
        for event in errors
    )
    await runtime.shutdown()


async def test_down_migration_invalid_final_row_rolls_back_whole_group(tmp_path):
    migrations = {
        "0.5.0/0001-a.yaml": "kind: Doc\noperations: []\n",
        "0.5.0/0001-a.down.yaml": (
            "kind: Doc\noperations:\n"
            "  - {op: remove, path: spec.legacy}\n"
            "  - {op: set, path: spec.stage, value: ok}\n"
        ),
        "0.5.0/0002-b.yaml": "kind: Doc\noperations: []\n",
        "0.5.0/0002-b.down.sql": (
            "UPDATE resources SET spec = '{\"unknown\": 1}' WHERE kind = 'Doc';"
        ),
    }
    source = make_plugin(tmp_path, version="0.2.0", migrations=migrations)
    loaded = load_plugin_resources(source)
    store = MemoryStore()
    original = store.create_row(
        row("a", schema_version="0.5.0", spec={"stage": "v5", "legacy": "L"})
    )
    errors: list[Event] = []
    runtime = ResourceRuntime(resources=(loaded,), store=store, emit=errors.append)
    await runtime.start()
    assert runtime.list("p/Doc")[0] == ()
    assert store.get_row("p/Doc", "", "a") == original
    assert any(
        event.kind == EventKind.ERROR and "quarantined" in str((event.detail or {}).get("text", ""))
        for event in errors
    )
    for directory in loaded.migrations:
        for up_file in directory.files:
            if up_file.down is not None:
                assert (
                    store.migration_checksum(
                        "p",
                        up_file.target_version,
                        up_file.down.name,
                        direction="down",
                    )
                    is None
                )
    await runtime.shutdown()


async def test_down_migration_checksum_audit_errors_and_skips(tmp_path):
    original_down = (
        "kind: Doc\noperations:\n"
        "  - {op: remove, path: spec.legacy}\n"
        "  - {op: set, path: spec.stage, value: fixed}\n"
    )
    source = make_plugin(
        tmp_path,
        version="0.2.0",
        migrations={
            "0.5.0/0001-fix.yaml": "kind: Doc\noperations: []\n",
            "0.5.0/0001-fix.down.yaml": original_down,
        },
    )
    loaded = load_plugin_resources(source)
    store = MemoryStore()
    store.create_row(
        row("a", schema_version="0.5.0", spec={"stage": "v5", "legacy": "L"})
    )
    runtime = ResourceRuntime(resources=(loaded,), store=store)
    await runtime.start()
    fixed = runtime.get("p/Doc", "", "a")
    assert fixed is not None and dict(fixed.spec) == {"stage": "fixed"}
    recorded = store.migration_checksum(
        "p", "0.5.0", "0001-fix.down.yaml", direction="down"
    )
    assert recorded is not None
    await runtime.shutdown()

    down_file = loaded.package_dir / "migrations" / "0.5.0" / "0001-fix.down.yaml"
    down_file.write_text(
        original_down + "  - {op: set, path: spec.stage, value: tampered}\n",
        encoding="utf-8",
    )
    reloaded = load_plugin_resources(source)
    assert reloaded.migrations[0].files[0].down is not None
    assert reloaded.migrations[0].files[0].down.checksum != recorded
    store.create_row(
        row("b", schema_version="0.5.0", spec={"stage": "v5", "legacy": "L"})
    )
    errors: list[Event] = []
    second = ResourceRuntime(resources=(reloaded,), store=store, emit=errors.append)
    await second.start()
    checksum_errors = [
        event
        for event in errors
        if event.kind == EventKind.ERROR
        and "checksum" in str((event.detail or {}).get("text", ""))
    ]
    assert len(checksum_errors) == 1
    text = str((checksum_errors[0].detail or {})["text"])
    assert "0001-fix.down.yaml" in text and "down" in text
    # The tampered down file was skipped, so the new high-version row could not
    # be rolled back and stays quarantined in its original stored shape.
    assert second.get("p/Doc", "", "b") is None
    stored_b = store.get_row("p/Doc", "", "b")
    assert stored_b is not None and stored_b.schema_version == "0.5.0"
    assert dict(stored_b.spec) == {"stage": "v5", "legacy": "L"}
    assert (
        store.migration_checksum("p", "0.5.0", "0001-fix.down.yaml", direction="down")
        == recorded
    )
    await second.shutdown()
