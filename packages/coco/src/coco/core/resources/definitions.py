"""Resource definition and migration loading (discovery / plan time).

Definitions are YAML custom content shipped inside a plugin package. Loading
normalizes them into the contract's frozen data classes and validates every
static rule: unknown keys, the closed field vocabulary, action input schemas,
immutable paths, scope/retention pairs, duplicate types, and the migrations
directory. Definitions describe data and behaviour only; presentation belongs
to each UI distribution. Failures are declaration problems and raise
:class:`ContractViolation`.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version as distribution_version
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from coco.api.assembly import PluginSource
from coco.api.errors import ContractViolation
from coco.api.resources import (
    FIELD_TYPES,
    MISSING,
    SCOPE_RETENTIONS,
    SCOPES,
    ActionSpec,
    FieldSpec,
    ResourceDefinition,
    SchemaSpec,
    normalize_schema_fields,
    schema_hash,
    validate_fields,
)
from coco.api.yaml import YAMLTextError, loads

#: The owner key under which the core's generic notice and status kinds live.
CORE_OWNER = "core"

_KIND_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_PATH = re.compile(r"^(?:spec|status)(?:\.[A-Za-z_][A-Za-z0-9_-]*)+$")
_PATH_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_TOP_KEYS = {
    "kind",
    "scope",
    "retention",
    "spec",
    "status",
    "actions",
    "immutable",
    "concurrency",
}
_ACTION_KEYS = {"kind_level", "args", "input"}


def _validate_path(raw: str) -> tuple[str, str]:
    """Validate a ``spec.x`` / ``status.x`` path; return (root, subpath)."""
    if _PATH.fullmatch(raw) is None:
        raise ValueError(
            f"path {raw!r} must start with spec. or status. and use mapping keys"
        )
    root, _, rest = raw.partition(".")
    return root, rest



@dataclass(frozen=True, slots=True)
class MigrationFileSpec:
    """One validated migration file in a version directory.

    Up files live directly in the version directory; a down file is the paired
    ``<stem>.down.yaml`` / ``<stem>.down.sql`` sibling recorded on its up file's
    ``down`` field. ``direction`` is ``"up"`` or ``"down"``.
    """

    plugin: str
    target_version: str
    name: str
    path: Path
    kind: str  # "yaml" | "sql"
    checksum: str
    content: str
    kinds: tuple[str, ...] = ()
    operations: tuple[tuple[str, Mapping[str, Any]], ...] = ()
    direction: str = "up"
    down: MigrationFileSpec | None = None


@dataclass(frozen=True, slots=True)
class MigrationDirSpec:
    """One target-version directory, up files in lexical filename order."""

    target_version: str
    parsed: Version
    files: tuple[MigrationFileSpec, ...]

    @property
    def down_files(self) -> tuple[MigrationFileSpec, ...]:
        """Paired down files in the reverse order of their up files."""
        return tuple(
            item.down for item in reversed(self.files) if item.down is not None
        )


@dataclass(frozen=True, slots=True)
class LoadedPluginResources:
    """Everything one plugin source contributes at plan time."""

    owner: str
    version: str
    definitions: tuple[ResourceDefinition, ...]
    migrations: tuple[MigrationDirSpec, ...]
    package_dir: Path


# --- public entry points -----------------------------------------------------


def load_plugin_resources(source: PluginSource) -> LoadedPluginResources:
    """Load, normalize and validate one plugin's definitions and migrations."""
    owner = source.key
    version = source.version
    cls = source.cls
    _validate_class_attrs(owner, cls)
    package_dir = _package_dir(owner, cls)
    definitions = _load_resource_files(owner, version, cls, package_dir)
    migrations = _load_migrations(owner, version, cls, package_dir, definitions)
    return LoadedPluginResources(
        owner=owner,
        version=version,
        definitions=definitions,
        migrations=migrations,
        package_dir=package_dir,
    )


def core_version() -> str:
    try:
        return distribution_version("coco")
    except PackageNotFoundError:
        return "0.0.0"


def builtin_definitions(version: str | None = None) -> tuple[ResourceDefinition, ...]:
    """The generic notice and status kinds built into the core runtime.

    The definitions carry domain fields only; every UI distribution renders
    them with its own presentation.
    """
    ver = core_version() if version is None else version
    notice_schema = SchemaSpec(
        spec=_fields(
            {
                "level": {"type": "enum", "values": ["info", "warning", "error"], "default": "info"},
                "text": {"type": "text", "required": True},
                "source": {"type": "text", "default": ""},
                "session": {"type": "text", "nullable": True},
                "dismissed": {"type": "bool", "default": False},
            }
        ),
        status=_fields(
            {
                "level": {"type": "enum", "values": ["info", "warning", "error"], "default": "info"},
                "text": {"type": "text", "required": True},
                "source": {"type": "text", "default": ""},
                "session": {"type": "text", "nullable": True},
                "dismissed": {"type": "bool", "default": False},
            }
        ),
    )
    notice = ResourceDefinition(
        owner=CORE_OWNER,
        kind="Notice",
        scope="assembly",
        retention="ephemeral",
        schema=notice_schema,
        actions=(ActionSpec(name="dismiss"),),
        immutable=frozenset(),
        concurrency=1,
        version=ver,
        schema_hash=notice_schema.hash,
    )
    status_schema = SchemaSpec(
        spec=_fields(
            {
                "id": {"type": "text", "required": True},
                "value": {"type": "text", "default": ""},
                "active": {"type": "bool", "default": True},
            }
        ),
        status=_fields(
            {
                "id": {"type": "text", "required": True},
                "value": {"type": "text", "default": ""},
                "active": {"type": "bool", "default": True},
            }
        ),
    )
    status_item = ResourceDefinition(
        owner=CORE_OWNER,
        kind="StatusItem",
        scope="assembly",
        retention="ephemeral",
        schema=status_schema,
        actions=(),
        immutable=frozenset(),
        concurrency=1,
        version=ver,
        schema_hash=status_schema.hash,
    )
    return (notice, status_item)


def _fields(raw: Mapping[str, Any]) -> tuple[FieldSpec, ...]:
    out: list[FieldSpec] = []
    for name, decl in raw.items():
        field = normalize_schema_fields({name: decl}, where="schema")
        out.append(field[0])
    return tuple(out)


# --- plugin package and declarations ----------------------------------------


def _validate_class_attrs(owner: str, cls: type) -> None:
    resource_files = getattr(cls, "resource_files", ())
    if not isinstance(resource_files, (tuple, list)) or not all(
        isinstance(item, str) and item for item in resource_files
    ):
        raise ContractViolation(
            f"plugin {owner!r} declares resource_files {resource_files!r}, "
            f"which is not a tuple of glob strings"
        )
    migration_dir = getattr(cls, "migration_dir", "migrations")
    if migration_dir is not None and not isinstance(migration_dir, str):
        raise ContractViolation(
            f"plugin {owner!r} declares migration_dir {migration_dir!r}, "
            f"which is not a path string"
        )


def _package_dir(owner: str, cls: type) -> Path:
    module = inspect.getmodule(cls)
    file = getattr(module, "__file__", None) if module is not None else None
    if not file:
        raise ContractViolation(
            f"plugin {owner!r} class {cls.__name__} has no package directory to load resources from"
        )
    return Path(file).resolve().parent


def _resolve_inside(owner: str, base: Path, relative: str) -> Path:
    raw = Path(relative)
    if raw.is_absolute() or raw.drive or raw.root:
        raise ContractViolation(
            f"plugin {owner!r}: resource path {relative!r} must be relative to the plugin package"
        )
    candidate = (base / raw).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        raise ContractViolation(
            f"plugin {owner!r}: resource path {relative!r} escapes the plugin package"
        ) from None
    return candidate


def _load_resource_files(
    owner: str, version: str, cls: type, package_dir: Path
) -> tuple[ResourceDefinition, ...]:
    patterns = getattr(cls, "resource_files", ())
    paths: list[Path] = []
    seen_paths: set[Path] = set()
    for pattern in patterns:
        raw_pattern = Path(pattern)
        if raw_pattern.is_absolute() or raw_pattern.drive or raw_pattern.root:
            raise ContractViolation(
                f"plugin {owner!r}: resource file pattern {pattern!r} must be relative"
            )
        matches = sorted(
            path for path in package_dir.glob(pattern) if path.is_file()
        )
        if not matches and not any(ch in pattern for ch in "*?["):
            raise ContractViolation(
                f"plugin {owner!r}: resource file {pattern!r} not found under {package_dir}"
            )
        for path in matches:
            resolved = path.resolve()
            try:
                resolved.relative_to(package_dir.resolve())
            except ValueError:
                raise ContractViolation(
                    f"plugin {owner!r}: resource file {pattern!r} escapes the plugin package"
                ) from None
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                paths.append(resolved)
    definitions: list[ResourceDefinition] = []
    seen_kinds: dict[str, Path] = {}
    for path in paths:
        definition = _load_definition(owner, version, path)
        if definition.kind in seen_kinds:
            raise ContractViolation(
                f"plugin {owner!r}: duplicate resource type {definition.type!r} "
                f"in {path} and {seen_kinds[definition.kind]}"
            )
        seen_kinds[definition.kind] = path
        definitions.append(definition)
    return tuple(definitions)


def _read_yaml(path: Path, what: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ContractViolation(f"{path}: {what} is not valid UTF-8") from None
    except OSError as exc:
        raise ContractViolation(f"{path}: cannot read {what}: {exc}") from None
    try:
        return loads(text)
    except YAMLTextError as exc:
        raise ContractViolation(f"{path}: {what} is not valid YAML: {exc}") from None


def _load_definition(owner: str, version: str, path: Path) -> ResourceDefinition:
    data = _read_yaml(path, "resource definition")
    if not isinstance(data, dict):
        raise ContractViolation(f"{path}: resource definition must be a mapping")
    unknown = set(data) - _TOP_KEYS
    if unknown:
        raise ContractViolation(
            f"{path}: unknown key {min(unknown)!r} in resource definition"
        )
    kind = data.get("kind")
    if not isinstance(kind, str) or not _KIND_NAME.fullmatch(kind):
        raise ContractViolation(
            f"{path}: kind must be a local name matching {_KIND_NAME.pattern!r}"
        )
    scope = data.get("scope")
    if scope not in SCOPES:
        raise ContractViolation(
            f"{path}: scope must be one of {', '.join(SCOPES)}, got {scope!r}"
        )
    retention = data.get("retention")
    if retention not in SCOPE_RETENTIONS[str(scope)]:
        allowed = ", ".join(SCOPE_RETENTIONS[str(scope)])
        raise ContractViolation(
            f"{path}: retention {retention!r} is not allowed for scope {scope!r}; "
            f"allowed: {allowed}"
        )
    try:
        spec_fields = normalize_schema_fields(data.get("spec"), where="spec")
        status_fields = normalize_schema_fields(data.get("status"), where="status")
    except Exception as exc:
        if isinstance(exc, ContractViolation):
            raise
        raise ContractViolation(f"{path}: {exc}") from None
    schema = SchemaSpec(spec=spec_fields, status=status_fields)

    immutable = _normalize_immutable(path, data.get("immutable"), schema)
    concurrency = data.get("concurrency", 1)
    if (
        not isinstance(concurrency, int)
        or isinstance(concurrency, bool)
        or concurrency < 1
    ):
        raise ContractViolation(f"{path}: concurrency must be an integer >= 1")

    actions = _normalize_actions(path, data.get("actions"), schema)
    return ResourceDefinition(
        owner=owner,
        kind=kind,
        scope=scope,
        retention=retention,
        schema=schema,
        actions=actions,
        immutable=immutable,
        concurrency=concurrency,
        version=version,
        schema_hash=schema_hash(schema),
    )


def _field_exists(fields: Sequence[FieldSpec], subpath: str) -> bool:
    segments = subpath.split(".")
    current = list(fields)
    for index, segment in enumerate(segments):
        match = next((item for item in current if item.name == segment), None)
        if match is None:
            return False
        if index == len(segments) - 1:
            return True
        if match.type != "section":
            return False
        current = list(match.fields)
    return False


def _normalize_immutable(
    path: Path, raw: Any, schema: SchemaSpec
) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if not isinstance(raw, (list, tuple)) or not all(isinstance(item, str) for item in raw):
        raise ContractViolation(f"{path}: immutable must be a list of spec field paths")
    out: set[str] = set()
    for item in raw:
        candidate = item.removeprefix("spec.")
        if not candidate or "[" in item or "]" in item:
            raise ContractViolation(f"{path}: invalid immutable path {item!r}")
        root, subpath = "spec", candidate
        _validate_path(f"{root}.{subpath}")
        if not _field_exists(schema.spec, subpath):
            raise ContractViolation(
                f"{path}: immutable path {item!r} does not exist in the spec schema"
            )
        out.add(subpath)
    return frozenset(out)


def _normalize_actions(path: Path, raw: Any, schema: SchemaSpec) -> tuple[ActionSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ContractViolation(f"{path}: actions must be a mapping")
    actions: list[ActionSpec] = []
    seen: set[str] = set()
    for name, decl in raw.items():
        if not isinstance(name, str) or not name:
            raise ContractViolation(f"{path}: action names must be non-empty strings")
        if name in seen:
            raise ContractViolation(f"{path}: duplicate action {name!r}")
        seen.add(name)
        if not isinstance(decl, Mapping):
            raise ContractViolation(f"{path}: action {name!r} must be a mapping")
        unknown = set(decl) - _ACTION_KEYS
        if unknown:
            raise ContractViolation(
                f"{path}: action {name!r}: unknown key {min(unknown)!r}"
            )
        kind_level = decl.get("kind_level", False)
        if not isinstance(kind_level, bool):
            raise ContractViolation(f"{path}: action {name!r}.kind_level must be bool")
        try:
            input_fields = normalize_schema_fields(
                decl.get("input"), where=f"action {name} input"
            )
        except Exception as exc:
            raise ContractViolation(f"{path}: {exc}") from None
        args_raw = decl.get("args", {})
        if args_raw is None:
            args_raw = {}
        if not isinstance(args_raw, Mapping):
            raise ContractViolation(f"{path}: action {name!r}.args must be a mapping")
        by_name = {field.name: field for field in input_fields}
        args: dict[str, Any] = {}
        for arg_name, arg_value in args_raw.items():
            if arg_name not in by_name:
                raise ContractViolation(
                    f"{path}: action {name!r}: static argument {arg_name!r} "
                    f"is not declared in input"
                )
            field = by_name[arg_name]
            probe = FieldSpec(
                name=field.name,
                type=field.type,
                required=False,
                nullable=field.nullable,
                min_length=field.min_length,
                max_length=field.max_length,
                pattern=field.pattern,
                min=field.min,
                max=field.max,
                values=field.values,
                of=field.of,
                fields=field.fields,
            )
            try:
                normalized = validate_fields((probe,), {arg_name: arg_value}, where="args")
            except Exception as exc:
                raise ContractViolation(
                    f"{path}: action {name!r}: static argument {arg_name!r}: {exc}"
                ) from None
            args[arg_name] = normalized[arg_name]
        actions.append(
            ActionSpec(
                name=name,
                kind_level=kind_level,
                args=_freeze(args),
                input=input_fields,
            )
        )
    return tuple(actions)


# --- migrations --------------------------------------------------------------


def _load_migrations(
    owner: str,
    version: str,
    cls: type,
    package_dir: Path,
    definitions: tuple[ResourceDefinition, ...],
) -> tuple[MigrationDirSpec, ...]:
    raw_dir = getattr(cls, "migration_dir", "migrations")
    if raw_dir is None or raw_dir == "":
        return ()
    if not isinstance(raw_dir, str):
        raise ContractViolation(
            f"plugin {owner!r} declares migration_dir {raw_dir!r}, which is not a path string"
        )
    root = _resolve_inside(owner, package_dir, raw_dir)
    if not root.exists():
        return ()
    if not root.is_dir():
        raise ContractViolation(f"plugin {owner!r}: migration_dir {raw_dir!r} is not a directory")
    del version
    local_kinds = {definition.kind for definition in definitions}
    entries = sorted(root.iterdir(), key=lambda item: item.name)
    parsed: list[tuple[Version, str, Path]] = []
    for entry in entries:
        if not entry.is_dir():
            raise ContractViolation(
                f"plugin {owner!r}: migration directory contains non-directory entry {entry.name!r}"
            )
        try:
            target = Version(entry.name)
        except InvalidVersion:
            raise ContractViolation(
                f"plugin {owner!r}: migration version directory {entry.name!r} "
                f"is not a valid PEP 440 version"
            ) from None
        parsed.append((target, entry.name, entry))
    parsed.sort(key=lambda item: item[0])
    dirs: list[MigrationDirSpec] = []
    seen_versions: set[Version] = set()
    for target, raw_version, directory in parsed:
        if target in seen_versions:
            raise ContractViolation(
                f"plugin {owner!r}: duplicate migration version directory {raw_version!r}"
            )
        seen_versions.add(target)
        up_entries: dict[str, tuple[Path, str]] = {}
        down_entries: dict[str, tuple[Path, str]] = {}
        for item in sorted(directory.iterdir(), key=lambda entry: entry.name):
            if not item.is_file():
                raise ContractViolation(
                    f"plugin {owner!r}: migration directory {raw_version!r} contains "
                    f"unexpected {item.name!r}"
                )
            if item.suffix not in (".yaml", ".sql"):
                raise ContractViolation(
                    f"plugin {owner!r}: migration file {item.name!r} has unsupported "
                    f"extension {item.suffix!r}; expected .yaml, .sql or .down.yaml/.down.sql"
                )
            base = item.name[: -len(item.suffix)]
            if base.endswith(".down"):
                stem = base[: -len(".down")]
                if not stem:
                    raise ContractViolation(
                        f"plugin {owner!r}: invalid down migration file name {item.name!r}"
                    )
                if stem in down_entries:
                    raise ContractViolation(
                        f"plugin {owner!r}: duplicate down migration for {stem!r} "
                        f"in migration version {raw_version!r}"
                    )
                down_entries[stem] = (item, item.suffix[1:])
            else:
                if base in up_entries:
                    raise ContractViolation(
                        f"plugin {owner!r}: duplicate migration stem {base!r} "
                        f"in migration version {raw_version!r}"
                    )
                up_entries[base] = (item, item.suffix[1:])
        for stem in down_entries:
            if stem not in up_entries:
                item = down_entries[stem][0]
                raise ContractViolation(
                    f"plugin {owner!r}: orphan down migration file {item.name!r} "
                    f"in migration version {raw_version!r} has no matching up file"
                )
        files: list[MigrationFileSpec] = []
        for stem, (item, kind) in sorted(
            up_entries.items(), key=lambda pair: pair[1][0].name
        ):
            up_spec = _load_migration_file(
                owner, raw_version, item, kind, local_kinds, "up"
            )
            if stem in down_entries:
                down_item, down_kind = down_entries[stem]
                down_spec = _load_migration_file(
                    owner, raw_version, down_item, down_kind, local_kinds, "down"
                )
                up_spec = replace(up_spec, down=down_spec)
            files.append(up_spec)
        dirs.append(
            MigrationDirSpec(
                target_version=raw_version,
                parsed=target,
                files=tuple(files),
            )
        )
    return tuple(dirs)


def _load_migration_file(
    owner: str,
    raw_version: str,
    item: Path,
    kind: str,
    local_kinds: set[str],
    direction: str,
) -> MigrationFileSpec:
    try:
        raw_bytes = item.read_bytes()
    except OSError as exc:
        raise ContractViolation(
            f"plugin {owner!r}: cannot read migration file {item}: {exc}"
        ) from None
    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise ContractViolation(
            f"plugin {owner!r}: migration file {item.name!r} is not valid UTF-8"
        ) from None
    checksum = hashlib.sha256(raw_bytes).hexdigest()
    kinds: tuple[str, ...] = ()
    operations: tuple[tuple[str, Mapping[str, Any]], ...] = ()
    if kind == "yaml":
        kinds, operations = _parse_migration_yaml(
            owner, item, content, local_kinds, raw_version
        )
    return MigrationFileSpec(
        plugin=owner,
        target_version=raw_version,
        name=item.name,
        path=item,
        kind=kind,
        checksum=checksum,
        content=content,
        kinds=kinds,
        operations=operations,
        direction=direction,
    )


def _migration_path(path: Path, raw: Any, where: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ContractViolation(f"{path}: {where}: path must be non-empty text")
    if "[" in raw or "]" in raw:
        raise ContractViolation(
            f"{path}: {where}: path {raw!r} must use mapping keys only (no array indexing)"
        )
    try:
        _validate_path(raw)
    except Exception as exc:
        raise ContractViolation(
            f"{path}: {where}: path {raw!r} must start with spec. or status.: {exc}"
        ) from None
    return raw


def _parse_migration_yaml(
    owner: str,
    path: Path,
    content: str,
    local_kinds: set[str],
    target_version: str,
) -> tuple[tuple[str, ...], tuple[tuple[str, Mapping[str, Any]], ...]]:
    try:
        data = loads(content)
    except YAMLTextError as exc:
        raise ContractViolation(f"{path}: migration is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise ContractViolation(f"{path}: migration must be a mapping")
    unknown = set(data) - {"kind", "kinds", "operations"}
    if unknown:
        raise ContractViolation(
            f"{path}: unknown key {min(unknown)!r} in migration"
        )
    has_kind = "kind" in data
    has_kinds = "kinds" in data
    if has_kind == has_kinds:
        raise ContractViolation(f"{path}: migration declares exactly one of kind or kinds")
    if has_kind:
        raw_kind = data["kind"]
        if not isinstance(raw_kind, str) or not raw_kind:
            raise ContractViolation(f"{path}: kind must be a non-empty string")
        kinds: tuple[str, ...] = (raw_kind,)
    else:
        raw_kinds = data["kinds"]
        if (
            not isinstance(raw_kinds, (list, tuple))
            or not raw_kinds
            or not all(isinstance(item, str) and item for item in raw_kinds)
        ):
            raise ContractViolation(f"{path}: kinds must be a non-empty list of kind names")
        kinds = tuple(raw_kinds)
    for item in kinds:
        if item not in local_kinds:
            raise ContractViolation(
                f"{path}: migration targets undeclared kind {item!r} "
                f"for plugin {owner!r}"
            )
    raw_operations = data.get("operations")
    if not isinstance(raw_operations, (list, tuple)):
        raise ContractViolation(f"{path}: operations must be a list")
    operations: list[tuple[str, Mapping[str, Any]]] = []
    for index, raw_op in enumerate(raw_operations):
        where = f"operations[{index}]"
        if not isinstance(raw_op, Mapping):
            raise ContractViolation(f"{path}: {where}: must be a mapping")
        op = raw_op.get("op")
        if not isinstance(op, str):
            raise ContractViolation(f"{path}: {where}: op is required")
        normalized = _normalize_migration_op(path, op, raw_op, where)
        operations.append((op, normalized))
    return kinds, tuple(operations)


def _normalize_migration_op(
    path: Path, op: str, raw: Mapping[str, Any], where: str
) -> Mapping[str, Any]:
    del where
    allowed: dict[str, set[str]] = {
        "move": {"op", "from", "to"},
        "remove": {"op", "path"},
        "set": {"op", "path", "value"},
        "default": {"op", "path", "value"},
        "map-values": {"op", "path", "mapping", "default"},
        "wrap": {"op", "path", "field"},
        "unwrap": {"op", "path", "field"},
        "convert": {"op", "path", "to", "separator"},
    }
    if op not in allowed:
        raise ContractViolation(
            f"{path}: unknown migration operation {op!r}; "
            f"expected one of {', '.join(allowed)}"
        )
    unknown = set(raw) - allowed[op]
    if unknown:
        raise ContractViolation(f"{path}: migration {op}: unknown key {min(unknown)!r}")
    out: dict[str, Any] = {"op": op}
    if op == "move":
        out["from"] = _migration_path(path, raw.get("from"), f"{op}.from")
        out["to"] = _migration_path(path, raw.get("to"), f"{op}.to")
    else:
        out["path"] = _migration_path(path, raw.get("path"), f"{op}.path")
    if op in ("set", "default"):
        if "value" not in raw:
            raise ContractViolation(f"{path}: migration {op}: value is required")
        out["value"] = raw["value"]
    if op == "map-values":
        mapping = raw.get("mapping")
        if not isinstance(mapping, Mapping) or not all(isinstance(k, str) for k in mapping):
            raise ContractViolation(f"{path}: migration map-values: mapping must be a string-keyed mapping")
        out["mapping"] = dict(mapping)
        if "default" in raw:
            out["default"] = raw["default"]
    if op in ("wrap", "unwrap"):
        field = raw.get("field")
        if not isinstance(field, str) or not field:
            raise ContractViolation(f"{path}: migration {op}: field must be non-empty text")
        out["field"] = field
    if op == "convert":
        target = raw.get("to")
        if target not in ("text", "int", "float", "bool", "list"):
            raise ContractViolation(
                f"{path}: migration convert: to must be text, int, float, bool or list"
            )
        out["to"] = target
        if "separator" in raw:
            if target != "list":
                raise ContractViolation(
                    f"{path}: migration convert: separator is only valid for to: list"
                )
            if not isinstance(raw["separator"], str):
                raise ContractViolation(
                    f"{path}: migration convert: separator must be text"
                )
            out["separator"] = raw["separator"]
    return out


# --- small helpers -----------------------------------------------------------


def _freeze(value: Any) -> Any:
    """Recursively freeze a normalized config mapping into mappings and tuples."""
    from types import MappingProxyType

    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value
