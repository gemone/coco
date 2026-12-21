"""Resource storage backends: memory and SQLite (WAL).

Persisted instances (session and durable retention) live in one SQLite database
at ``<state home>/resources/resources.db``. Ephemeral instances live only in the
runtime's memory cache. ``resource_version`` is globally monotonic and allocated
from a single ``versions`` row inside the write transaction, so list-watch
cursors stay comparable across kinds and processes.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from coco.api.errors import ResourceConflict, ResourceNotFound
from coco.api.resources import (
    ObjectMeta,
    Resource,
    UiCode,
    UiDiff,
    UiImage,
    UiText,
)

_NODE_TAG = "__coco_node__"


def encode_value(value: Any) -> Any:
    """Encode a spec/status value for JSON storage, tagging UI nodes."""
    if isinstance(value, UiText):
        return {
            _NODE_TAG: "text",
            "text": value.text,
            "format": value.format,
            "tone": value.tone,
        }
    if isinstance(value, UiCode):
        return {_NODE_TAG: "code", "text": value.text, "language": value.language}
    if isinstance(value, UiDiff):
        return {_NODE_TAG: "diff", "patch": value.patch, "path": value.path}
    if isinstance(value, UiImage):
        return {_NODE_TAG: "image", "path": value.path, "alt": value.alt, "mime": value.mime}
    if isinstance(value, dict):
        return {str(key): encode_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_value(item) for item in value]
    return value


def decode_value(value: Any) -> Any:
    """Decode tagged UI nodes back out of JSON storage."""
    if isinstance(value, dict):
        tag = value.get(_NODE_TAG)
        if tag == "text":
            return UiText(
                text=str(value.get("text", "")),
                format=value.get("format", "plain"),
                tone=value.get("tone", "neutral"),
            )
        if tag == "code":
            return UiCode(text=str(value.get("text", "")), language=str(value.get("language", "")))
        if tag == "diff":
            return UiDiff(patch=str(value.get("patch", "")), path=str(value.get("path", "")))
        if tag == "image":
            return UiImage(
                path=str(value.get("path", "")),
                alt=str(value.get("alt", "")),
                mime=str(value.get("mime", "")),
            )
        return {str(key): decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_value(item) for item in value]
    return value


def encode_json(value: Any) -> str:
    return json.dumps(encode_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def decode_json(text: str) -> Any:
    return decode_value(json.loads(text))


@dataclass(frozen=True, slots=True)
class StoredRow:
    """One persisted resource row."""

    kind: str
    namespace: str
    name: str
    uid: str
    schema_version: str
    schema_hash: str
    labels: dict[str, str]
    annotations: dict[str, str]
    resource_version: int
    generation: int
    created_at: float
    spec: dict[str, Any]
    status: dict[str, Any]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.kind, self.namespace, self.name)

    def to_resource(self) -> Resource:
        from types import MappingProxyType

        return Resource(
            kind=self.kind,
            metadata=ObjectMeta(
                uid=self.uid,
                resource_version=self.resource_version,
                generation=self.generation,
                labels=MappingProxyType(dict(self.labels)),
                annotations=MappingProxyType(dict(self.annotations)),
                created_at=self.created_at,
                schema_version=self.schema_version,
                schema_hash=self.schema_hash,
                namespace=self.namespace,
                name=self.name,
            ),
            spec=MappingProxyType(self.spec),
            status=MappingProxyType(self.status),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "namespace": self.namespace,
            "name": self.name,
            "uid": self.uid,
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
            "labels": dict(self.labels),
            "annotations": dict(self.annotations),
            "resource_version": self.resource_version,
            "generation": self.generation,
            "created_at": self.created_at,
            "spec": self.spec,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoredRow:
        return cls(
            kind=str(data["kind"]),
            namespace=str(data["namespace"]),
            name=str(data["name"]),
            uid=str(data["uid"]),
            schema_version=str(data["schema_version"]),
            schema_hash=str(data["schema_hash"]),
            labels=dict(data.get("labels", {})),
            annotations=dict(data.get("annotations", {})),
            resource_version=int(data["resource_version"]),
            generation=int(data["generation"]),
            created_at=float(data["created_at"]),
            spec=dict(data.get("spec", {})),
            status=dict(data.get("status", {})),
        )


class _BaseStore:
    """Shared interface of the memory and SQLite backends."""

    def allocate_version(self) -> int:
        raise NotImplementedError

    def current_version(self) -> int:
        raise NotImplementedError

    def get_row(self, kind: str, namespace: str, name: str) -> StoredRow | None:
        raise NotImplementedError

    def list_rows(
        self,
        kind: str | None = None,
        namespace: str | None = None,
        since: int | None = None,
    ) -> tuple[tuple[StoredRow, ...], int]:
        raise NotImplementedError

    def create_row(self, row: StoredRow) -> StoredRow:
        raise NotImplementedError

    def update_row(
        self,
        kind: str,
        namespace: str,
        name: str,
        expected_version: int,
        *,
        spec: dict[str, Any],
        status: dict[str, Any],
        generation: int,
        schema_version: str,
        schema_hash: str,
    ) -> StoredRow:
        raise NotImplementedError

    def delete_row(
        self,
        kind: str,
        namespace: str,
        name: str,
        expected_version: int,
    ) -> tuple[StoredRow, int]:
        raise NotImplementedError

    def replace_rows(
        self,
        updates: Sequence[StoredRow],
        inserts: Sequence[StoredRow],
        deletes: Sequence[tuple[str, str, str]],
    ) -> tuple[tuple[StoredRow, ...], tuple[StoredRow, ...], tuple[tuple[StoredRow, int], ...]]:
        raise NotImplementedError

    def migration_checksum(
        self, plugin: str, target_version: str, file: str, direction: str = "up"
    ) -> str | None:
        raise NotImplementedError

    def record_migration(
        self,
        plugin: str,
        target_version: str,
        file: str,
        checksum: str,
        applied_at: float,
        direction: str = "up",
    ) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def data_version(self) -> int:
        return 0


class MemoryStore(_BaseStore):
    """In-process store used for tests and memory-only runtimes."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str], StoredRow] = {}
        self._next = 1
        self._migrations: dict[tuple[str, str, str, str], tuple[str, float]] = {}

    def allocate_version(self) -> int:
        value = self._next
        self._next += 1
        return value

    def current_version(self) -> int:
        return self._next - 1

    def get_row(self, kind: str, namespace: str, name: str) -> StoredRow | None:
        return self._rows.get((kind, namespace, name))

    def list_rows(
        self,
        kind: str | None = None,
        namespace: str | None = None,
        since: int | None = None,
    ) -> tuple[tuple[StoredRow, ...], int]:
        rows = [
            row
            for row in self._rows.values()
            if (kind is None or row.kind == kind)
            and (namespace is None or row.namespace == namespace)
            and (since is None or row.resource_version > since)
        ]
        rows.sort(key=lambda row: (row.kind, row.namespace, row.name))
        return tuple(rows), self.current_version()

    def create_row(self, row: StoredRow) -> StoredRow:
        if row.key in self._rows:
            raise ResourceConflict(
                f"resource {row.kind}/{row.namespace}/{row.name} already exists"
            )
        version = self.allocate_version()
        stored = replace(row, resource_version=version)
        self._rows[stored.key] = stored
        return stored

    def update_row(
        self,
        kind: str,
        namespace: str,
        name: str,
        expected_version: int,
        *,
        spec: dict[str, Any],
        status: dict[str, Any],
        generation: int,
        schema_version: str,
        schema_hash: str,
    ) -> StoredRow:
        key = (kind, namespace, name)
        row = self._rows.get(key)
        if row is None:
            raise ResourceNotFound(f"resource {kind}/{namespace}/{name} not found")
        if row.resource_version != expected_version:
            raise ResourceConflict(
                f"resource {kind}/{namespace}/{name} version conflict: "
                f"expected {expected_version}, current {row.resource_version}"
            )
        version = self.allocate_version()
        updated = replace(
            row,
            spec=spec,
            status=status,
            generation=generation,
            schema_version=schema_version,
            schema_hash=schema_hash,
            resource_version=version,
        )
        self._rows[key] = updated
        return updated

    def delete_row(
        self,
        kind: str,
        namespace: str,
        name: str,
        expected_version: int,
    ) -> tuple[StoredRow, int]:
        key = (kind, namespace, name)
        row = self._rows.get(key)
        if row is None:
            raise ResourceNotFound(f"resource {kind}/{namespace}/{name} not found")
        if row.resource_version != expected_version:
            raise ResourceConflict(
                f"resource {kind}/{namespace}/{name} version conflict: "
                f"expected {expected_version}, current {row.resource_version}"
            )
        del self._rows[key]
        return row, self.allocate_version()

    def replace_rows(
        self,
        updates: Sequence[StoredRow],
        inserts: Sequence[StoredRow],
        deletes: Sequence[tuple[str, str, str]],
    ) -> tuple[tuple[StoredRow, ...], tuple[StoredRow, ...], tuple[tuple[StoredRow, int], ...]]:
        # Validate the whole working set before mutating anything: a failed
        # migration group must leave the store exactly as it was.
        delete_keys = list(dict.fromkeys(deletes))
        for item in updates:
            existing = self._rows.get(item.key)
            if existing is None:
                raise ResourceNotFound(
                    f"resource {item.kind}/{item.namespace}/{item.name} not found"
                )
            if item.resource_version and existing.resource_version != item.resource_version:
                raise ResourceConflict(
                    f"resource {item.kind}/{item.namespace}/{item.name} version conflict: "
                    f"expected {item.resource_version}, current {existing.resource_version}"
                )
        for item in inserts:
            if item.key in self._rows and item.key not in delete_keys:
                raise ResourceConflict(
                    f"resource {item.kind}/{item.namespace}/{item.name} already exists"
                )
        updated: list[StoredRow] = []
        inserted: list[StoredRow] = []
        deleted: list[tuple[StoredRow, int]] = []
        for key in delete_keys:
            row = self._rows.pop(key, None)
            if row is not None:
                deleted.append((row, self.allocate_version()))
        for item in updates:
            stored = replace(item, resource_version=self.allocate_version())
            self._rows[stored.key] = stored
            updated.append(stored)
        for item in inserts:
            stored = replace(item, resource_version=self.allocate_version())
            self._rows[stored.key] = stored
            inserted.append(stored)
        return tuple(updated), tuple(inserted), tuple(deleted)

    def migration_checksum(
        self, plugin: str, target_version: str, file: str, direction: str = "up"
    ) -> str | None:
        found = self._migrations.get((plugin, direction, target_version, file))
        return found[0] if found else None

    def record_migration(
        self,
        plugin: str,
        target_version: str,
        file: str,
        checksum: str,
        applied_at: float,
        direction: str = "up",
    ) -> None:
        key = (plugin, direction, target_version, file)
        if key in self._migrations:
            return
        self._migrations[key] = (checksum, applied_at)

    def close(self) -> None:
        return None


class SQLiteStore(_BaseStore):
    """SQLite backend with WAL, busy_timeout and a single write transaction."""

    def __init__(self, path: Path | str, *, busy_timeout_ms: int = 5000) -> None:
        self._path = str(path)
        self._lock = threading.RLock()
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._path,
            isolation_level=None,
            timeout=busy_timeout_ms / 1000.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._conn.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
        if self._path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._initialize()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS resources (
                  kind             TEXT NOT NULL,
                  namespace        TEXT NOT NULL,
                  name             TEXT NOT NULL,
                  uid              TEXT NOT NULL,
                  schema_version   TEXT NOT NULL,
                  schema_hash      TEXT NOT NULL,
                  labels           TEXT NOT NULL DEFAULT '{}',
                  annotations      TEXT NOT NULL DEFAULT '{}',
                  resource_version INTEGER NOT NULL,
                  generation       INTEGER NOT NULL,
                  created_at       REAL NOT NULL,
                  spec             TEXT NOT NULL,
                  status           TEXT NOT NULL,
                  PRIMARY KEY (kind, namespace, name)
                );

                CREATE TABLE IF NOT EXISTS versions (
                  id   INTEGER PRIMARY KEY CHECK (id = 1),
                  next INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS migrations (
                  plugin         TEXT NOT NULL,
                  direction      TEXT NOT NULL DEFAULT 'up',
                  target_version TEXT NOT NULL,
                  file           TEXT NOT NULL,
                  checksum       TEXT NOT NULL,
                  applied_at     REAL NOT NULL,
                  PRIMARY KEY (plugin, direction, target_version, file)
                );

                INSERT OR IGNORE INTO versions (id, next) VALUES (1, 1);
                """
            )
            self._upgrade_migrations_schema()

    def _upgrade_migrations_schema(self) -> None:
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(migrations)")
        }
        if "direction" in columns:
            return
        self._conn.executescript(
            """
            ALTER TABLE migrations RENAME TO migrations_legacy;
            CREATE TABLE migrations (
              plugin         TEXT NOT NULL,
              direction      TEXT NOT NULL DEFAULT 'up',
              target_version TEXT NOT NULL,
              file           TEXT NOT NULL,
              checksum       TEXT NOT NULL,
              applied_at     REAL NOT NULL,
              PRIMARY KEY (plugin, direction, target_version, file)
            );
            INSERT OR IGNORE INTO migrations (
              plugin, direction, target_version, file, checksum, applied_at
            )
            SELECT plugin, 'up', target_version, file, checksum, applied_at
            FROM migrations_legacy;
            DROP TABLE migrations_legacy;
            """
        )

    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _allocate_locked(self) -> int:
        row = self._conn.execute("SELECT next FROM versions WHERE id = 1").fetchone()
        value = int(row["next"])
        self._conn.execute("UPDATE versions SET next = ? WHERE id = 1", (value + 1,))
        return value

    def allocate_version(self) -> int:
        with self._write_tx():
            return self._allocate_locked()

    def current_version(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT next FROM versions WHERE id = 1").fetchone()
            return int(row["next"]) - 1

    @staticmethod
    def _row_from_sql(row: sqlite3.Row) -> StoredRow:
        return StoredRow(
            kind=row["kind"],
            namespace=row["namespace"],
            name=row["name"],
            uid=row["uid"],
            schema_version=row["schema_version"],
            schema_hash=row["schema_hash"],
            labels=json.loads(row["labels"]),
            annotations=json.loads(row["annotations"]),
            resource_version=int(row["resource_version"]),
            generation=int(row["generation"]),
            created_at=float(row["created_at"]),
            spec=decode_json(row["spec"]),
            status=decode_json(row["status"]),
        )

    def get_row(self, kind: str, namespace: str, name: str) -> StoredRow | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                (kind, namespace, name),
            ).fetchone()
            return None if row is None else self._row_from_sql(row)

    def list_rows(
        self,
        kind: str | None = None,
        namespace: str | None = None,
        since: int | None = None,
    ) -> tuple[tuple[StoredRow, ...], int]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if since is not None:
            clauses.append("resource_version > ?")
            params.append(since)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT * FROM resources {where} ORDER BY kind, namespace, name",
                params,
            )
            rows = tuple(self._row_from_sql(row) for row in cursor.fetchall())
            version = int(
                self._conn.execute("SELECT next FROM versions WHERE id = 1").fetchone()["next"]
            ) - 1
            return rows, version

    def create_row(self, row: StoredRow) -> StoredRow:
        with self._write_tx():
            existing = self._conn.execute(
                "SELECT 1 FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                (row.kind, row.namespace, row.name),
            ).fetchone()
            if existing is not None:
                raise ResourceConflict(
                    f"resource {row.kind}/{row.namespace}/{row.name} already exists"
                )
            version = self._allocate_locked()
            stored = replace(row, resource_version=version)
            self._conn.execute(
                """
                INSERT INTO resources (
                  kind, namespace, name, uid, schema_version, schema_hash,
                  labels, annotations, resource_version, generation,
                  created_at, spec, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.kind,
                    stored.namespace,
                    stored.name,
                    stored.uid,
                    stored.schema_version,
                    stored.schema_hash,
                    json.dumps(stored.labels, sort_keys=True),
                    json.dumps(stored.annotations, sort_keys=True),
                    stored.resource_version,
                    stored.generation,
                    stored.created_at,
                    encode_json(stored.spec),
                    encode_json(stored.status),
                ),
            )
            return stored

    def update_row(
        self,
        kind: str,
        namespace: str,
        name: str,
        expected_version: int,
        *,
        spec: dict[str, Any],
        status: dict[str, Any],
        generation: int,
        schema_version: str,
        schema_hash: str,
    ) -> StoredRow:
        with self._write_tx():
            row = self._conn.execute(
                "SELECT * FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                (kind, namespace, name),
            ).fetchone()
            if row is None:
                raise ResourceNotFound(f"resource {kind}/{namespace}/{name} not found")
            current = self._row_from_sql(row)
            if current.resource_version != expected_version:
                raise ResourceConflict(
                    f"resource {kind}/{namespace}/{name} version conflict: "
                    f"expected {expected_version}, current {current.resource_version}"
                )
            version = self._allocate_locked()
            updated = replace(
                current,
                spec=spec,
                status=status,
                generation=generation,
                schema_version=schema_version,
                schema_hash=schema_hash,
                resource_version=version,
            )
            self._conn.execute(
                """
                UPDATE resources
                SET spec = ?, status = ?, generation = ?, schema_version = ?,
                    schema_hash = ?, resource_version = ?
                WHERE kind = ? AND namespace = ? AND name = ?
                """,
                (
                    encode_json(updated.spec),
                    encode_json(updated.status),
                    updated.generation,
                    updated.schema_version,
                    updated.schema_hash,
                    updated.resource_version,
                    kind,
                    namespace,
                    name,
                ),
            )
            return updated

    def delete_row(
        self,
        kind: str,
        namespace: str,
        name: str,
        expected_version: int,
    ) -> tuple[StoredRow, int]:
        with self._write_tx():
            row = self._conn.execute(
                "SELECT * FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                (kind, namespace, name),
            ).fetchone()
            if row is None:
                raise ResourceNotFound(f"resource {kind}/{namespace}/{name} not found")
            current = self._row_from_sql(row)
            if current.resource_version != expected_version:
                raise ResourceConflict(
                    f"resource {kind}/{namespace}/{name} version conflict: "
                    f"expected {expected_version}, current {current.resource_version}"
                )
            self._conn.execute(
                "DELETE FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                (kind, namespace, name),
            )
            version = self._allocate_locked()
            return current, version

    def replace_rows(
        self,
        updates: Sequence[StoredRow],
        inserts: Sequence[StoredRow],
        deletes: Sequence[tuple[str, str, str]],
    ) -> tuple[tuple[StoredRow, ...], tuple[StoredRow, ...], tuple[tuple[StoredRow, int], ...]]:
        updated: list[StoredRow] = []
        inserted: list[StoredRow] = []
        deleted: list[tuple[StoredRow, int]] = []
        delete_keys = list(dict.fromkeys(deletes))
        with self._write_tx():
            for key in delete_keys:
                row = self._conn.execute(
                    "SELECT * FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                    key,
                ).fetchone()
                if row is None:
                    continue
                deleted.append((self._row_from_sql(row), self._allocate_locked()))
                self._conn.execute(
                    "DELETE FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                    key,
                )
            for item in updates:
                row = self._conn.execute(
                    "SELECT * FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                    (item.kind, item.namespace, item.name),
                ).fetchone()
                if row is None:
                    raise ResourceNotFound(
                        f"resource {item.kind}/{item.namespace}/{item.name} not found"
                    )
                existing = self._row_from_sql(row)
                if item.resource_version and existing.resource_version != item.resource_version:
                    raise ResourceConflict(
                        f"resource {item.kind}/{item.namespace}/{item.name} version conflict: "
                        f"expected {item.resource_version}, current {existing.resource_version}"
                    )
                stored = replace(item, resource_version=self._allocate_locked())
                self._conn.execute(
                    """
                    UPDATE resources
                    SET uid = ?, schema_version = ?, schema_hash = ?, labels = ?,
                        annotations = ?, resource_version = ?, generation = ?,
                        created_at = ?, spec = ?, status = ?
                    WHERE kind = ? AND namespace = ? AND name = ?
                    """,
                    (
                        stored.uid,
                        stored.schema_version,
                        stored.schema_hash,
                        json.dumps(stored.labels, sort_keys=True),
                        json.dumps(stored.annotations, sort_keys=True),
                        stored.resource_version,
                        stored.generation,
                        stored.created_at,
                        encode_json(stored.spec),
                        encode_json(stored.status),
                        stored.kind,
                        stored.namespace,
                        stored.name,
                    ),
                )
                updated.append(stored)
            for item in inserts:
                existing = self._conn.execute(
                    "SELECT 1 FROM resources WHERE kind = ? AND namespace = ? AND name = ?",
                    (item.kind, item.namespace, item.name),
                ).fetchone()
                if existing is not None:
                    raise ResourceConflict(
                        f"resource {item.kind}/{item.namespace}/{item.name} already exists"
                    )
                stored = replace(item, resource_version=self._allocate_locked())
                self._conn.execute(
                    """
                    INSERT INTO resources (
                      kind, namespace, name, uid, schema_version, schema_hash,
                      labels, annotations, resource_version, generation,
                      created_at, spec, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stored.kind,
                        stored.namespace,
                        stored.name,
                        stored.uid,
                        stored.schema_version,
                        stored.schema_hash,
                        json.dumps(stored.labels, sort_keys=True),
                        json.dumps(stored.annotations, sort_keys=True),
                        stored.resource_version,
                        stored.generation,
                        stored.created_at,
                        encode_json(stored.spec),
                        encode_json(stored.status),
                    ),
                )
                inserted.append(stored)
        return tuple(updated), tuple(inserted), tuple(deleted)

    def migration_checksum(
        self, plugin: str, target_version: str, file: str, direction: str = "up"
    ) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT checksum FROM migrations WHERE plugin = ? AND direction = ? "
                "AND target_version = ? AND file = ?",
                (plugin, direction, target_version, file),
            ).fetchone()
            return None if row is None else str(row["checksum"])

    def record_migration(
        self,
        plugin: str,
        target_version: str,
        file: str,
        checksum: str,
        applied_at: float,
        direction: str = "up",
    ) -> None:
        with self._write_tx():
            existing = self._conn.execute(
                "SELECT checksum FROM migrations WHERE plugin = ? AND direction = ? "
                "AND target_version = ? AND file = ?",
                (plugin, direction, target_version, file),
            ).fetchone()
            if existing is not None:
                return
            self._conn.execute(
                "INSERT INTO migrations (plugin, direction, target_version, file, checksum, applied_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (plugin, direction, target_version, file, checksum, applied_at),
            )

    def data_version(self) -> int:
        with self._lock:
            row = self._conn.execute("PRAGMA data_version").fetchone()
            return int(row[0]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._path != ":memory:":
                with contextlib.suppress(sqlite3.Error):
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            with contextlib.suppress(sqlite3.Error):
                self._conn.close()


def store_for_state_home(state_home: Path | None) -> _BaseStore:
    """The default store: SQLite under ``<state home>/resources/resources.db``."""
    if state_home is None:
        return MemoryStore()
    return SQLiteStore(state_home / "resources" / "resources.db")


__all__ = [
    "MemoryStore",
    "SQLiteStore",
    "StoredRow",
    "decode_json",
    "decode_value",
    "encode_json",
    "encode_value",
    "store_for_state_home",
]
