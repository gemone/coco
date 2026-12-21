"""Resource storage backends: memory and SQLite WAL through one interface."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from coco.api.errors import ResourceConflict, ResourceNotFound
from coco.api.resources import UiCode, UiDiff, UiImage, UiText
from coco.core.resources.store import (
    MemoryStore,
    SQLiteStore,
    StoredRow,
    decode_json,
    encode_json,
    store_for_state_home,
)


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    backend: Any = (
        MemoryStore()
        if request.param == "memory"
        else SQLiteStore(tmp_path / "resources.db")
    )
    yield backend
    backend.close()


def _row(
    name: str = "a",
    *,
    kind: str = "demo/Note",
    namespace: str = "",
    spec: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    uid: str = "u1",
    schema_version: str = "0.1.0",
    schema_hash: str = "hash",
) -> StoredRow:
    return StoredRow(
        kind=kind,
        namespace=namespace,
        name=name,
        uid=uid,
        schema_version=schema_version,
        schema_hash=schema_hash,
        labels={"l": "1"},
        annotations={"a": "2"},
        resource_version=0,
        generation=1,
        created_at=1.0,
        spec=spec if spec is not None else {"text": "x"},
        status=status if status is not None else {},
    )


def test_create_assigns_monotonic_versions_and_roundtrips_fields(store):
    first = store.create_row(_row("a"))
    second = store.create_row(_row("b", kind="demo/Other", namespace="s1"))
    assert first.resource_version == 1 and second.resource_version == 2
    assert store.current_version() == 2
    loaded = store.get_row("demo/Note", "", "a")
    assert loaded is not None
    assert loaded.to_resource().metadata.uid == "u1"
    assert loaded.labels == {"l": "1"} and loaded.annotations == {"a": "2"}
    assert loaded.schema_version == "0.1.0" and loaded.schema_hash == "hash"
    assert loaded.generation == 1 and loaded.created_at == 1.0
    resource = loaded.to_resource()
    assert resource.metadata.namespace == "" and resource.metadata.name == "a"
    assert dict(resource.spec) == {"text": "x"}
    assert store.get_row("demo/Note", "", "missing") is None


def test_duplicate_create_is_a_conflict(store):
    store.create_row(_row("a"))
    with pytest.raises(ResourceConflict, match="already exists"):
        store.create_row(_row("a"))


def test_update_checks_version_and_advances(store):
    created = store.create_row(_row("a"))
    updated = store.update_row(
        "demo/Note",
        "",
        "a",
        created.resource_version,
        spec={"text": "y"},
        status={"ok": True},
        generation=2,
        schema_version="0.2.0",
        schema_hash="hash2",
    )
    assert updated.resource_version == created.resource_version + 1
    assert updated.generation == 2
    assert dict(updated.spec) == {"text": "y"} and dict(updated.status) == {"ok": True}
    assert updated.schema_version == "0.2.0" and updated.schema_hash == "hash2"
    with pytest.raises(ResourceConflict, match="version conflict"):
        store.update_row(
            "demo/Note",
            "",
            "a",
            created.resource_version,
            spec={},
            status={},
            generation=3,
            schema_version="0.2.0",
            schema_hash="hash2",
        )
    with pytest.raises(ResourceNotFound):
        store.update_row(
            "demo/Note", "", "missing", 1, spec={}, status={}, generation=1,
            schema_version="0.2.0", schema_hash="hash2",
        )


def test_delete_checks_version_and_returns_version(store):
    created = store.create_row(_row("a"))
    removed, version = store.delete_row("demo/Note", "", "a", created.resource_version)
    assert removed.name == "a" and version == created.resource_version + 1
    assert store.get_row("demo/Note", "", "a") is None
    with pytest.raises(ResourceNotFound):
        store.delete_row("demo/Note", "", "a", version)
    again = store.create_row(_row("a"))
    with pytest.raises(ResourceConflict):
        store.delete_row("demo/Note", "", "a", created.resource_version)
    assert again.resource_version == version + 1


def test_list_filters_by_kind_namespace_and_since(store):
    store.create_row(_row("a"))
    store.create_row(_row("b", namespace="s1"))
    store.create_row(_row("c", kind="demo/Other", namespace="s1"))
    rows, version = store.list_rows()
    assert version == store.current_version() == 3
    assert [row.key for row in rows] == [
        ("demo/Note", "", "a"),
        ("demo/Note", "s1", "b"),
        ("demo/Other", "s1", "c"),
    ]
    rows, _ = store.list_rows(kind="demo/Note")
    assert [row.name for row in rows] == ["a", "b"]
    rows, _ = store.list_rows(kind="demo/Note", namespace="s1")
    assert [row.name for row in rows] == ["b"]
    rows, _ = store.list_rows(since=1)
    assert [row.name for row in rows] == ["b", "c"]
    rows, _ = store.list_rows(since=99)
    assert rows == ()


def test_ui_nodes_roundtrip_through_json_storage(store):
    nodes = [
        UiText(text="hi", format="markdown", tone="accent"),
        UiCode(text="x=1", language="python"),
        UiDiff(patch="-a\n+b", path="a.py"),
        UiImage(path="p.png", alt="alt", mime="image/png"),
    ]
    row = store.create_row(_row("a", status={"nodes": nodes}))
    loaded = store.get_row("demo/Note", "", "a")
    assert loaded is not None
    restored = loaded.status["nodes"]
    assert len(restored) == len(row.status["nodes"]) == 4
    assert isinstance(restored[0], UiText) and restored[0].format == "markdown"
    assert isinstance(restored[1], UiCode) and restored[1].language == "python"
    assert isinstance(restored[2], UiDiff) and restored[2].path == "a.py"
    assert isinstance(restored[3], UiImage) and restored[3].mime == "image/png"
    assert decode_json(encode_json({"x": nodes}))["x"][0] == nodes[0]


def test_migration_audit_records_checksum_once(store):
    assert store.migration_checksum("p", "0.2.0", "0001.yaml") is None
    store.record_migration("p", "0.2.0", "0001.yaml", "abc", 10.0)
    assert store.migration_checksum("p", "0.2.0", "0001.yaml") == "abc"
    store.record_migration("p", "0.2.0", "0001.yaml", "changed", 20.0)
    assert store.migration_checksum("p", "0.2.0", "0001.yaml") == "abc"


def test_sqlite_persists_across_connections_and_uses_wal(tmp_path):
    path = tmp_path / "resources.db"
    first = SQLiteStore(path)
    first.create_row(_row("a", schema_version="0.4.0", schema_hash="h"))
    first.close()
    second = SQLiteStore(path)
    try:
        loaded = second.get_row("demo/Note", "", "a")
        assert loaded is not None
        assert loaded.schema_version == "0.4.0" and loaded.schema_hash == "h"
        mode = second._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        second.close()
    first.close()  # close is idempotent


def test_sqlite_cross_connection_conflict_and_data_version(tmp_path):
    path = tmp_path / "resources.db"
    one = SQLiteStore(path)
    two = SQLiteStore(path)
    try:
        created = one.create_row(_row("a"))
        initial = two.data_version()
        one.update_row(
            "demo/Note",
            "",
            "a",
            created.resource_version,
            spec={"text": "changed"},
            status={},
            generation=2,
            schema_version="0.1.0",
            schema_hash="hash",
        )
        assert two.data_version() != initial
        with pytest.raises(ResourceConflict, match="version conflict"):
            two.update_row(
                "demo/Note",
                "",
                "a",
                created.resource_version,
                spec={"text": "lost"},
                status={},
                generation=2,
                schema_version="0.1.0",
                schema_hash="hash",
            )
        loaded = two.get_row("demo/Note", "", "a")
        assert loaded is not None and dict(loaded.spec) == {"text": "changed"}
    finally:
        one.close()
        two.close()


def test_store_for_state_home_creates_resources_database(tmp_path):
    memory = store_for_state_home(None)
    assert isinstance(memory, MemoryStore)
    db = store_for_state_home(tmp_path)
    assert isinstance(db, SQLiteStore)
    db.close()
    assert (tmp_path / "resources" / "resources.db").is_file()
    # Both backends share a common interface surface.
    for backend in (MemoryStore(), SQLiteStore(tmp_path / "other.db")):
        assert backend.current_version() == 0
        assert backend.data_version() == 0 or isinstance(backend.data_version(), int)
        backend.close()


def test_ephemeral_not_persisted_is_a_runtime_concern_but_store_rows_survive_reopen(tmp_path):
    path = tmp_path / "resources.db"
    backend = SQLiteStore(path)
    row = backend.create_row(_row("durable"))
    assert row.resource_version > 0
    backend.close()
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT uid FROM resources WHERE name = 'durable'").fetchone()[0] == "u1"

def test_migration_audit_is_keyed_by_direction(store):
    assert store.migration_checksum("p", "0.2.0", "0001.yaml") is None
    assert store.migration_checksum("p", "0.2.0", "0001.yaml", direction="down") is None
    store.record_migration("p", "0.2.0", "0001.yaml", "up-sum", 10.0)
    store.record_migration("p", "0.2.0", "0001.yaml", "down-sum", 11.0, direction="down")
    assert store.migration_checksum("p", "0.2.0", "0001.yaml") == "up-sum"
    assert store.migration_checksum("p", "0.2.0", "0001.yaml", direction="up") == "up-sum"
    assert (
        store.migration_checksum("p", "0.2.0", "0001.yaml", direction="down")
        == "down-sum"
    )
    # Neither direction's applied checksum can be rewritten in place.
    store.record_migration("p", "0.2.0", "0001.yaml", "changed", 12.0)
    store.record_migration(
        "p", "0.2.0", "0001.yaml", "changed-down", 13.0, direction="down"
    )
    assert store.migration_checksum("p", "0.2.0", "0001.yaml") == "up-sum"
    assert (
        store.migration_checksum("p", "0.2.0", "0001.yaml", direction="down")
        == "down-sum"
    )


def test_sqlite_migrations_table_has_direction_and_upgrades_legacy_schema(tmp_path):
    legacy = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy)
    conn.executescript(
        """
        CREATE TABLE migrations (
          plugin TEXT NOT NULL,
          target_version TEXT NOT NULL,
          file TEXT NOT NULL,
          checksum TEXT NOT NULL,
          applied_at REAL NOT NULL,
          PRIMARY KEY (plugin, target_version, file)
        );
        INSERT INTO migrations VALUES ('p', '0.2.0', '0001.yaml', 'legacy-sum', 1.0);
        """
    )
    conn.close()
    store = SQLiteStore(legacy)
    try:
        columns = [
            str(row["name"])
            for row in store._conn.execute("PRAGMA table_info(migrations)")
        ]
        assert "direction" in columns
        assert store.migration_checksum("p", "0.2.0", "0001.yaml") == "legacy-sum"
        assert (
            store.migration_checksum("p", "0.2.0", "0001.yaml", direction="down")
            is None
        )
        store.record_migration(
            "p", "0.2.0", "0001.yaml", "down-sum", 2.0, direction="down"
        )
        assert (
            store.migration_checksum("p", "0.2.0", "0001.yaml", direction="down")
            == "down-sum"
        )
    finally:
        store.close()

