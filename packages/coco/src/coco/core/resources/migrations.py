"""Resource migration execution: YAML declarative operations and isolated SQL.

Migrations belong to a plugin package's ``migration_dir``. Version directories
are applied cumulatively in ascending PEP 440 order (target version greater than
the old instance's ``schema_version``), and files within one version directory
run in lexical filename order, YAML and SQL mixed. YAML files rewrite mapping
paths under ``spec.`` / ``status.``; SQL files execute against an isolated
in-memory SQLite database holding only the group's ``resources`` table.
"""

from __future__ import annotations

import contextlib
import copy
import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from packaging.version import Version
from typing import Any

from coco.api.errors import MigrationError
from coco.core.resources.definitions import MigrationDirSpec, MigrationFileSpec
from coco.core.resources.store import StoredRow, decode_json, encode_json

#: The isolated-table SQLite authorizer actions we allow. The resources table
#: is created before the authorizer is installed; SQL may query, modify and use
#: temporary tables and SQLite functions.
_ALLOWED_SQLITE_ACTIONS = {
    value
    for name in (
        "SQLITE_SELECT",
        "SQLITE_FUNCTION",
        "SQLITE_RECURSIVE",
        "SQLITE_TRANSACTION",
        "SQLITE_SAVEPOINT",
        "SQLITE_CREATE_TEMP_TABLE",
        "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TRIGGER",
        "SQLITE_DROP_TEMP_TRIGGER",
        "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_DROP_TEMP_VIEW",
    )
    if (value := getattr(sqlite3, name, None)) is not None
}
_ALLOWED_SQLITE_ACTIONS.update(
    value
    for name in ("SQLITE_UPDATE", "SQLITE_INSERT", "SQLITE_DELETE")
    if (value := getattr(sqlite3, name, None)) is not None
)
_SQLITE_READ = getattr(sqlite3, "SQLITE_READ", None)


@dataclass(slots=True)
class WorkingRow:
    """One row in a migration group's working set."""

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
    inserted: bool = False

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.kind, self.namespace, self.name)

    @property
    def local_kind(self) -> str:
        _, _, local = self.kind.partition("/")
        return local or self.kind

    @classmethod
    def from_row(cls, row: StoredRow) -> WorkingRow:
        return cls(
            kind=row.kind,
            namespace=row.namespace,
            name=row.name,
            uid=row.uid,
            schema_version=row.schema_version,
            schema_hash=row.schema_hash,
            labels=dict(row.labels),
            annotations=dict(row.annotations),
            resource_version=row.resource_version,
            generation=row.generation,
            created_at=row.created_at,
            spec=copy.deepcopy(row.spec),
            status=copy.deepcopy(row.status),
        )

    def to_row(self) -> StoredRow:
        return StoredRow(
            kind=self.kind,
            namespace=self.namespace,
            name=self.name,
            uid=self.uid,
            schema_version=self.schema_version,
            schema_hash=self.schema_hash,
            labels=dict(self.labels),
            annotations=dict(self.annotations),
            resource_version=self.resource_version,
            generation=self.generation,
            created_at=self.created_at,
            spec=copy.deepcopy(self.spec),
            status=copy.deepcopy(self.status),
        )


def _parse_version(value: str, what: str) -> Version:
    try:
        return Version(value)
    except Exception:
        raise MigrationError(
            f"cannot order migrations for invalid schema version {value!r}"
        ) from None


def pending_files(
    dirs: Sequence[MigrationDirSpec],
    old_version: str,
    *,
    current_version: str | None = None,
    direction: str = "up",
) -> list[MigrationFileSpec]:
    """Select migration files to run for one direction and version range.

    ``old_version`` is the instance's stored schema_version. For ``up`` the
    selected target versions satisfy ``old_version < target <= current_version``
    (no upper bound when ``current_version`` is None) in ascending PEP 440
    order, with each version directory's up files in ascending filename order.
    For ``down`` the selected target versions satisfy
    ``current_version < target <= old_version`` in descending PEP 440 order,
    with each directory's paired down files in the reverse order of their up
    files; an up file without a paired down file makes the group irreversible.
    """
    if direction not in ("up", "down"):
        raise MigrationError(f"unknown migration direction {direction!r}")
    old = _parse_version(old_version, "old schema version")
    current: Version | None = None
    if current_version is not None and not (direction == "up" and current_version == "?"):
        current = _parse_version(current_version, "definition version")
    files: list[MigrationFileSpec] = []
    if direction == "up":
        for directory in sorted(dirs, key=lambda entry: entry.parsed):
            if directory.parsed <= old:
                continue
            if current is not None and directory.parsed > current:
                continue
            files.extend(sorted(directory.files, key=lambda entry: entry.name))
        return files
    if current is None:
        raise MigrationError("down migrations require a valid definition version")
    for directory in sorted(dirs, key=lambda entry: entry.parsed, reverse=True):
        if directory.parsed <= current or directory.parsed > old:
            continue
        for item in sorted(directory.files, key=lambda entry: entry.name, reverse=True):
            if item.down is None:
                raise MigrationError(
                    f"migration {directory.target_version}/{item.name} has no paired "
                    f"down file; cannot roll back"
                )
            files.append(
                item.down
                if item.down.direction == "down"
                else replace(item.down, direction="down")
            )
    return files


def pending_down_files(
    dirs: Sequence[MigrationDirSpec], old_version: str, current_version: str
) -> list[MigrationFileSpec]:
    """Paired down files for an instance at ``old_version`` rolling back."""
    return pending_files(
        dirs,
        old_version,
        current_version=current_version,
        direction="down",
    )


def apply_migration_group(
    rows: Sequence[StoredRow],
    dirs: Sequence[MigrationDirSpec],
    *,
    owner: str,
    old_version: str,
    checksum_of: Any,
    current_version: str | None = None,
    direction: str = "up",
) -> list[WorkingRow]:
    """Apply pending migration files to one group's working set.

    ``checksum_of(file)`` returns the recorded checksum for an applied file or
    ``None``. A file whose recorded checksum differs is skipped (the caller
    reports the error); matching recorded checksums still apply to this group's
    working rows. Returns the resulting working set, including deletes as
    absent keys and inserts as working rows.
    """
    working: dict[tuple[str, str, str], WorkingRow] = {
        row.key: WorkingRow.from_row(row) for row in rows
    }
    files = pending_files(
        dirs,
        old_version,
        current_version=current_version,
        direction=direction,
    )
    for file in files:
        recorded = checksum_of(file)
        if recorded is not None and recorded != file.checksum:
            continue
        if file.kind == "yaml":
            _apply_yaml(working, file, owner)
        else:
            _apply_sql(working, file, owner)
    return list(working.values())


# --- YAML migration operations ----------------------------------------------


def _split_path(path: str) -> tuple[str, list[str]]:
    root, _, rest = path.partition(".")
    return root, rest.split(".")


def _container(row: WorkingRow, root: str) -> dict[str, Any]:
    if root == "spec":
        return row.spec
    if root == "status":
        return row.status
    raise MigrationError(f"migration path root must be spec or status, got {root!r}")


def _lookup_path(row: WorkingRow, path: str) -> tuple[bool, Any]:
    root, segments = _split_path(path)
    current: Any = _container(row, root)
    for segment in segments:
        if not isinstance(current, dict) or segment not in current:
            return False, None
        current = current[segment]
    return True, current


def _assign_path(row: WorkingRow, path: str, value: Any) -> None:
    root, segments = _split_path(path)
    current = _container(row, root)
    for segment in segments[:-1]:
        child = current.get(segment)
        if not isinstance(child, dict):
            child = {}
            current[segment] = child
        current = child
    current[segments[-1]] = value


def _delete_path(row: WorkingRow, path: str) -> None:
    root, segments = _split_path(path)
    current = _container(row, root)
    for segment in segments[:-1]:
        child = current.get(segment)
        if not isinstance(child, dict):
            return
        current = child
    current.pop(segments[-1], None)


def _apply_yaml(
    working: dict[tuple[str, str, str], WorkingRow],
    file: MigrationFileSpec,
    owner: str,
) -> None:
    targets = set(file.kinds)
    for row in working.values():
        local = row.local_kind
        if local not in targets:
            continue
        for op, args in file.operations:
            try:
                _apply_operation(row, op, args)
            except MigrationError:
                raise
            except Exception as exc:
                raise MigrationError(
                    f"{file.name}: {op} on {row.kind}/{row.namespace}/{row.name} failed: {exc}"
                ) from None
    del owner


def _apply_operation(row: WorkingRow, op: str, args: Mapping[str, Any]) -> None:
    if op == "move":
        found, value = _lookup_path(row, str(args["from"]))
        if not found:
            return
        _delete_path(row, str(args["from"]))
        _assign_path(row, str(args["to"]), value)
        return
    if op == "remove":
        _delete_path(row, str(args["path"]))
        return
    if op == "set":
        _assign_path(row, str(args["path"]), copy.deepcopy(args["value"]))
        return
    if op == "default":
        found, value = _lookup_path(row, str(args["path"]))
        if not found or value is None:
            _assign_path(row, str(args["path"]), copy.deepcopy(args["value"]))
        return
    if op == "map-values":
        found, value = _lookup_path(row, str(args["path"]))
        if not found:
            return
        mapping = args["mapping"]
        replacement_found = False
        replacement: Any = None
        try:
            if value in mapping:
                replacement_found = True
                replacement = mapping[value]
        except TypeError:
            replacement_found = False
        if not replacement_found:
            if "default" in args:
                replacement = args["default"]
            else:
                return
        _assign_path(row, str(args["path"]), copy.deepcopy(replacement))
        return
    if op == "wrap":
        found, value = _lookup_path(row, str(args["path"]))
        if not found:
            return
        _assign_path(row, str(args["path"]), {str(args["field"]): value})
        return
    if op == "unwrap":
        found, value = _lookup_path(row, str(args["path"]))
        if not found or not isinstance(value, Mapping) or args["field"] not in value:
            return
        _assign_path(row, str(args["path"]), copy.deepcopy(value[args["field"]]))
        return
    if op == "convert":
        found, value = _lookup_path(row, str(args["path"]))
        if not found:
            return
        converted = _convert(value, str(args["to"]), args.get("separator"))
        _assign_path(row, str(args["path"]), converted)
        return
    raise MigrationError(f"unknown migration operation {op!r}")


def _convert(value: Any, target: str, separator: Any) -> Any:
    if target == "text":
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return ",".join(_convert(item, "text", None) for item in value)
        return str(value)
    if target == "int":
        if isinstance(value, bool):
            return 1 if value else 0
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not value.is_integer():
                raise MigrationError(f"cannot convert non-integral float {value!r} to int")
            return int(value)
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                raise MigrationError(f"cannot convert {value!r} to int") from None
        raise MigrationError(f"cannot convert {value!r} to int")
    if target == "float":
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                raise MigrationError(f"cannot convert {value!r} to float") from None
        raise MigrationError(f"cannot convert {value!r} to float")
    if target == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            if value in (0, 1):
                return bool(value)
            raise MigrationError(f"cannot convert {value!r} to bool")
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("true", "1", "yes", "on"):
                return True
            if text in ("false", "0", "no", "off", ""):
                return False
            raise MigrationError(f"cannot convert {value!r} to bool")
        raise MigrationError(f"cannot convert {value!r} to bool")
    if target == "list":
        if isinstance(value, (list, tuple)):
            return [copy.deepcopy(item) for item in value]
        if isinstance(value, str):
            sep = str(separator) if separator is not None else ","
            if sep == "":
                return [value]
            return [item.strip() for item in value.split(sep)]
        return [copy.deepcopy(value)]
    raise MigrationError(f"unknown conversion target {target!r}")


# --- SQL migration execution -------------------------------------------------


def _execute_script(conn: sqlite3.Connection, script: str) -> None:
    statement = ""
    for char in script:
        statement += char
        if char == ";" and sqlite3.complete_statement(statement):
            text = statement.strip()
            statement = ""
            if text:
                conn.execute(text)
    if statement.strip():
        conn.execute(statement)


def _apply_sql(
    working: dict[tuple[str, str, str], WorkingRow],
    file: MigrationFileSpec,
    owner: str,
) -> None:
    conn = sqlite3.connect(":memory:")
    conn.isolation_level = None
    try:
        conn.execute(
            """
            CREATE TABLE resources (
              kind           TEXT NOT NULL,
              namespace      TEXT NOT NULL,
              name           TEXT NOT NULL,
              schema_version TEXT NOT NULL,
              spec           TEXT NOT NULL,
              status         TEXT NOT NULL
            )
            """
        )
        for row in working.values():
            conn.execute(
                "INSERT INTO resources (kind, namespace, name, schema_version, spec, status) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    row.local_kind,
                    row.namespace,
                    row.name,
                    row.schema_version,
                    encode_json(row.spec),
                    encode_json(row.status),
                ),
            )

        def authorizer(
            action: int,
            arg1: str | None,
            arg2: str | None,
            db: str | None,
            trigger: str | None,
        ) -> int:
            del arg2, trigger
            if action == _SQLITE_READ:
                # Only the isolated table and SQL-created temp tables are visible;
                # SQLite's own sqlite_* catalog tables are never exposed.
                del db
                name = str(arg1 or "")
                temp_catalog = name in (
                    "sqlite_temp_master",
                    "sqlite_temp_schema",
                    "temp.sqlite_temp_master",
                    "temp.sqlite_temp_schema",
                )
                allowed = not name.startswith("sqlite_") or temp_catalog
                return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK if action in _ALLOWED_SQLITE_ACTIONS else sqlite3.SQLITE_DENY

        conn.set_authorizer(authorizer)
        try:
            conn.execute("BEGIN")
            _execute_script(conn, file.content)
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise MigrationError(f"{file.name}: SQL migration failed: {exc}") from None

        rows = conn.execute(
            "SELECT kind, namespace, name, schema_version, spec, status FROM resources"
        ).fetchall()
    except sqlite3.Error as exc:
        raise MigrationError(f"{file.name}: SQL migration failed: {exc}") from None
    finally:
        conn.close()

    updated: dict[tuple[str, str, str], WorkingRow] = {}
    for local_kind, namespace, name, schema_version, spec_json, status_json in rows:
        local = str(local_kind)
        full = local if "/" in local else f"{owner}/{local}"
        key = (full, str(namespace), str(name))
        if key in updated:
            raise MigrationError(
                f"{file.name}: SQL migration left duplicate row {full}/{namespace}/{name}"
            )
        try:
            spec = decode_json(str(spec_json))
            status = decode_json(str(status_json))
        except Exception as exc:
            raise MigrationError(
                f"{file.name}: row {full}/{namespace}/{name} has invalid JSON: {exc}"
            ) from None
        if not isinstance(spec, dict) or not isinstance(status, dict):
            raise MigrationError(
                f"{file.name}: row {full}/{namespace}/{name} spec/status must be JSON objects"
            )
        existing = working.get(key)
        if existing is not None:
            existing.spec = spec
            existing.status = status
            existing.schema_version = str(schema_version)
            updated[key] = existing
        else:
            updated[key] = WorkingRow(
                kind=full,
                namespace=str(namespace),
                name=str(name),
                uid="",
                schema_version=str(schema_version),
                schema_hash="",
                labels={},
                annotations={},
                resource_version=0,
                generation=0,
                created_at=0.0,
                spec=spec,
                status=status,
                inserted=True,
            )
    working.clear()
    working.update(updated)


def json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


__all__ = [
    "WorkingRow",
    "apply_migration_group",
    "pending_down_files",
    "pending_files",
]
