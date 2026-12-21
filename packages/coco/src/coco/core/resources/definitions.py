"""Resource definition and migration loading (discovery / plan time).

Definitions are YAML custom content shipped inside a plugin package. Loading
normalizes them into the contract's frozen data classes and validates every
static rule: unknown keys, closed field/view/action vocabularies, binding
paths against the declared schema, action references, immutable paths,
scope/retention pairs, duplicate types, and the migrations directory.
Failures are declaration problems and raise :class:`ContractViolation`.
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
    COMPONENTS,
    FIELD_TYPES,
    MISSING,
    SCOPE_RETENTIONS,
    SCOPES,
    SURFACES,
    VIEW_FORMATS,
    ActionSpec,
    Condition,
    FieldSpec,
    ResourceDefinition,
    SchemaSpec,
    ViewSpec,
    binding_paths,
    normalize_schema_fields,
    schema_hash,
    validate_binding_path,
    validate_fields,
)
from coco.api.yaml import YAMLTextError, loads

#: The owner key under which the core's generic presentation kinds live.
CORE_OWNER = "core"

_UI_TONES = ("neutral", "accent", "success", "warning", "error", "muted")
_UI_ROLES = (
    "prompt",
    "agent",
    "thinking",
    "tool",
    "notice",
    "error",
    "change",
    "review",
    "status",
    "approval",
)
_KIND_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_PATH_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_TOP_KEYS = {
    "kind",
    "scope",
    "retention",
    "spec",
    "status",
    "views",
    "actions",
    "immutable",
    "concurrency",
}
_ACTION_KEYS = {"label", "tone", "key", "kind_level", "args", "input"}
_VIEW_COMMON = {"surface", "component", "title", "when"}
_COMPONENT_KEYS: dict[str, set[str]] = {
    "list": {"columns", "search", "row_action", "kind_actions", "empty"},
    "form": {"fields", "submit_action", "body"},
    "detail": {"sections"},
    "bar": {"question", "body", "actions"},
    "inline": {"role", "tone", "headline", "meta", "body", "detail", "failed", "duration", "syntax", "format"},
    "status": {"label", "value", "tone", "slot", "order"},
    "inspector": {"fields", "tables", "nodes"},
    "inbox": {"category", "title", "summary", "detail", "actions"},
}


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
    """The generic presentation kinds built into the core resource runtime."""
    ver = core_version() if version is None else version
    notice = ResourceDefinition(
        owner=CORE_OWNER,
        kind="Notice",
        scope="assembly",
        retention="ephemeral",
        schema=SchemaSpec(
            spec=_fields(
                {
                    "tone": {"type": "enum", "values": ["info", "warning", "error"], "default": "info"},
                    "text": {"type": "text", "required": True},
                    "source": {"type": "text", "default": ""},
                    "session": {"type": "text", "nullable": True},
                    "placement": {"type": "enum", "values": ["inline", "toast"], "default": "inline"},
                    "dismissed": {"type": "bool", "default": False},
                }
            ),
            status=_fields(
                {
                    "tone": {"type": "enum", "values": ["info", "warning", "error"], "default": "info"},
                    "text": {"type": "text", "required": True},
                    "source": {"type": "text", "default": ""},
                    "session": {"type": "text", "nullable": True},
                    "placement": {"type": "enum", "values": ["inline", "toast"], "default": "inline"},
                    "dismissed": {"type": "bool", "default": False},
                }
            ),
        ),
        views=(
            ViewSpec(
                name="inline",
                surface="inline",
                component="inline",
                config=_freeze(
                    {
                        "role": "notice",
                        "tone": "accent",
                        "headline": "{spec.text}",
                        "meta": "{spec.source}",
                        "failed": False,
                    }
                ),
            ),
            ViewSpec(
                name="toast",
                surface="toast",
                component="inline",
                config=_freeze(
                    {
                        "role": "notice",
                        "tone": "accent",
                        "headline": "{spec.text}",
                    }
                ),
            ),
            ViewSpec(
                name="inbox",
                surface="inbox",
                component="inbox",
                config=_freeze(
                    {
                        "category": "decision",
                        "title": "{spec.text}",
                        "summary": "{spec.source}",
                        "detail": "{spec.text}",
                        "actions": ("dismiss",),
                    }
                ),
            ),
        ),
        actions=(
            ActionSpec(name="dismiss", label="dismiss"),
        ),
        immutable=frozenset(),
        concurrency=1,
        version=ver,
        schema_hash=schema_hash(
            SchemaSpec(
                spec=_fields(
                    {
                        "tone": {"type": "enum", "values": ["info", "warning", "error"], "default": "info"},
                        "text": {"type": "text", "required": True},
                        "source": {"type": "text", "default": ""},
                        "session": {"type": "text", "nullable": True},
                        "placement": {"type": "enum", "values": ["inline", "toast"], "default": "inline"},
                        "dismissed": {"type": "bool", "default": False},
                    }
                ),
                status=_fields(
                    {
                        "tone": {"type": "enum", "values": ["info", "warning", "error"], "default": "info"},
                        "text": {"type": "text", "required": True},
                        "source": {"type": "text", "default": ""},
                        "session": {"type": "text", "nullable": True},
                        "placement": {"type": "enum", "values": ["inline", "toast"], "default": "inline"},
                        "dismissed": {"type": "bool", "default": False},
                    }
                ),
            )
        ),
    )
    status_schema = SchemaSpec(
        spec=_fields(
            {
                "id": {"type": "text", "required": True},
                "label": {"type": "text", "default": ""},
                "value": {"type": "text", "default": ""},
                "tone": {"type": "enum", "values": ["neutral", "accent", "success", "warning", "error", "muted"], "default": "neutral"},
                "slot": {"type": "enum", "values": ["segment", "badge"], "default": "segment"},
                "order": {"type": "int", "default": 0},
            }
        ),
        status=_fields(
            {
                "id": {"type": "text", "required": True},
                "label": {"type": "text", "default": ""},
                "value": {"type": "text", "default": ""},
                "tone": {"type": "enum", "values": ["neutral", "accent", "success", "warning", "error", "muted"], "default": "neutral"},
                "slot": {"type": "enum", "values": ["segment", "badge"], "default": "segment"},
                "order": {"type": "int", "default": 0},
            }
        ),
    )
    status_item = ResourceDefinition(
        owner=CORE_OWNER,
        kind="StatusItem",
        scope="assembly",
        retention="ephemeral",
        schema=status_schema,
        views=(
            ViewSpec(
                name="status",
                surface="status",
                component="status",
                config=_freeze(
                    {
                        "label": "{spec.label}",
                        "value": "{spec.value}",
                        "tone": "{spec.tone}",
                        "slot": "{spec.slot}",
                        "order": "{spec.order}",
                    }
                ),
            ),
            ViewSpec(
                name="detail",
                surface="inspector",
                component="detail",
                config=_freeze(
                    {
                        "title": "{spec.label}",
                        "sections": (
                            {
                                "title": "",
                                "fields": (
                                    {"label": "value", "bind": "{spec.value}", "format": "plain"},
                                ),
                            },
                        ),
                    }
                ),
            ),
        ),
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
    views = _normalize_views(path, data.get("views"), schema, actions)
    return ResourceDefinition(
        owner=owner,
        kind=kind,
        scope=scope,
        retention=retention,
        schema=schema,
        views=views,
        actions=actions,
        immutable=immutable,
        concurrency=concurrency,
        version=version,
        schema_hash=schema_hash(schema),
    )


def _atomic_path(path: Path, raw: Any, *, where: str) -> tuple[str, str]:
    if not isinstance(raw, str):
        raise ContractViolation(f"{path}: {where} must be a text path")
    return validate_binding_path(raw)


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


def _check_path(path: Path, raw: str, schema: SchemaSpec, *, where: str) -> str:
    try:
        root, subpath = validate_binding_path(raw)
    except Exception as exc:
        raise ContractViolation(f"{path}: {where}: {exc}") from None
    fields = schema.spec if root == "spec" else schema.status
    if not _field_exists(fields, subpath):
        raise ContractViolation(
            f"{path}: {where}: binding path {raw!r} does not exist in the {root} schema"
        )
    return raw


def _check_string_bindings(path: Path, value: Any, schema: SchemaSpec, *, where: str) -> None:
    if isinstance(value, str):
        for raw in binding_paths(value):
            _check_path(path, raw, schema, where=where)
    elif isinstance(value, Mapping):
        for item in value.values():
            _check_string_bindings(path, item, schema, where=where)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_string_bindings(path, item, schema, where=where)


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
        validate_binding_path(f"{root}.{subpath}")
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
        label = decl.get("label", "")
        if not isinstance(label, str):
            raise ContractViolation(f"{path}: action {name!r}.label must be text")
        tone = decl.get("tone", "neutral")
        if tone not in _UI_TONES:
            raise ContractViolation(f"{path}: action {name!r}.tone {tone!r} is not a known tone")
        key = decl.get("key", "")
        if not isinstance(key, str):
            raise ContractViolation(f"{path}: action {name!r}.key must be text")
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
                label=label,
                tone=tone,
                key=key,
                kind_level=kind_level,
                args=_freeze(args),
                input=input_fields,
            )
        )
    return tuple(actions)


def _parse_condition(path: Path, raw: Any, schema: SchemaSpec, where: str) -> Condition:
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{") and text.endswith("}"):
            text = text[1:-1].strip()
        _check_path(path, text, schema, where=f"{where}.when")
        return Condition(path=text)
    if isinstance(raw, Mapping):
        unknown = set(raw) - {"path", "bind", "equals"}
        if unknown:
            raise ContractViolation(f"{path}: {where}.when: unknown key {min(unknown)!r}")
        raw_path = raw.get("path", raw.get("bind"))
        if not isinstance(raw_path, str) or not raw_path:
            raise ContractViolation(f"{path}: {where}.when: path is required")
        text = raw_path.strip()
        if text.startswith("{") and text.endswith("}"):
            text = text[1:-1].strip()
        _check_path(path, text, schema, where=f"{where}.when")
        equals = raw.get("equals", MISSING)
        return Condition(path=text, equals=equals)
    raise ContractViolation(
        f"{path}: {where}.when must be a path or a {{path, equals}} mapping"
    )


def _normalize_views(
    path: Path,
    raw: Any,
    schema: SchemaSpec,
    actions: tuple[ActionSpec, ...],
) -> tuple[ViewSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ContractViolation(f"{path}: views must be a mapping")
    action_names = {action.name for action in actions}
    views: list[ViewSpec] = []
    seen: set[str] = set()
    for name, decl in raw.items():
        if not isinstance(name, str) or not name:
            raise ContractViolation(f"{path}: view names must be non-empty strings")
        if name in seen:
            raise ContractViolation(f"{path}: duplicate view {name!r}")
        seen.add(name)
        if not isinstance(decl, Mapping):
            raise ContractViolation(f"{path}: view {name!r} must be a mapping")
        where = f"view {name!r}"
        surface = decl.get("surface")
        if surface not in SURFACES:
            raise ContractViolation(
                f"{path}: {where}: surface must be one of {', '.join(SURFACES)}"
            )
        component = decl.get("component")
        if component not in COMPONENTS:
            raise ContractViolation(
                f"{path}: {where}: component must be one of {', '.join(COMPONENTS)}"
            )
        allowed = _VIEW_COMMON | _COMPONENT_KEYS[str(component)]
        unknown = set(decl) - allowed
        if unknown:
            raise ContractViolation(
                f"{path}: {where}: unknown key {min(unknown)!r}"
            )
        if not isinstance(decl.get("title", ""), str):
            raise ContractViolation(f"{path}: {where}: title must be text")
        config: dict[str, Any] = {"title": decl.get("title", "")}
        if "when" in decl:
            config["when"] = _parse_condition(path, decl["when"], schema, where)
        _normalize_view_component(
            str(component), path, decl, schema, action_names, config, where
        )
        _check_string_bindings(path, {k: v for k, v in config.items() if k != "when"}, schema, where=where)
        views.append(
            ViewSpec(
                name=name,
                surface=surface,
                component=component,
                config=_freeze(config),
            )
        )
    return tuple(views)


def _normalize_view_component(
    component: str,
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    action_names: set[str],
    config: dict[str, Any],
    where: str,
) -> None:
    if component == "list":
        _normalize_list(path, decl, schema, action_names, config, where)
    elif component == "form":
        _normalize_form(path, decl, schema, action_names, config, where)
    elif component == "detail":
        _normalize_detail(path, decl, schema, config, where)
    elif component == "bar":
        _normalize_bar(path, decl, schema, action_names, config, where)
    elif component == "inline":
        _normalize_inline(path, decl, schema, config, where)
    elif component == "status":
        _normalize_status(path, decl, schema, config, where)
    elif component == "inspector":
        _normalize_inspector(path, decl, schema, config, where)
    elif component == "inbox":
        _normalize_inbox(path, decl, schema, action_names, config, where)
    else:  # pragma: no cover - guarded by COMPONENTS above
        raise ContractViolation(f"{path}: {where}: unknown component {component!r}")


def _require_binding(
    path: Path, raw: Any, schema: SchemaSpec, *, where: str
) -> str:
    if not isinstance(raw, str):
        raise ContractViolation(f"{path}: {where}: binding must be text")
    paths = binding_paths(raw)
    if not paths:
        raise ContractViolation(f"{path}: {where}: binding {raw!r} contains no {{spec.x}} or {{status.x}} path")
    for item in paths:
        _check_path(path, item, schema, where=where)
    return raw


def _check_format(path: Path, value: Any, where: str) -> str:
    if value not in VIEW_FORMATS:
        raise ContractViolation(
            f"{path}: {where}: format must be one of {', '.join(VIEW_FORMATS)}"
        )
    return str(value)


def _check_tone(path: Path, value: Any, where: str) -> str:
    if value not in _UI_TONES:
        raise ContractViolation(f"{path}: {where}: tone must be one of {', '.join(_UI_TONES)}")
    return str(value)


def _check_action_ref(path: Path, name: Any, action_names: set[str], where: str) -> str:
    if not isinstance(name, str) or name not in action_names:
        raise ContractViolation(f"{path}: {where}: unknown action {name!r}")
    return name


def _normalize_columns(
    path: Path, raw: Any, schema: SchemaSpec, where: str
) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(raw, (list, tuple)):
        raise ContractViolation(f"{path}: {where}: columns must be a list")
    out: list[Mapping[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ContractViolation(f"{path}: {where}[{index}]: must be a mapping")
        unknown = set(item) - {"label", "bind", "format", "width", "tone"}
        if unknown:
            raise ContractViolation(
                f"{path}: {where}[{index}]: unknown key {min(unknown)!r}"
            )
        label = item.get("label")
        if not isinstance(label, str):
            raise ContractViolation(f"{path}: {where}[{index}]: label must be text")
        bind = _require_binding(
            path, item.get("bind"), schema, where=f"{where}[{index}]"
        )
        column: dict[str, Any] = {
            "label": label,
            "bind": bind,
            "format": _check_format(path, item.get("format", "plain"), f"{where}[{index}]"),
        }
        if "width" in item:
            width = item["width"]
            if not isinstance(width, (int, str)) or isinstance(width, bool):
                raise ContractViolation(f"{path}: {where}[{index}]: width must be int or text")
            column["width"] = width
        if "tone" in item:
            tone_value = item["tone"]
            if not isinstance(tone_value, str):
                raise ContractViolation(f"{path}: {where}[{index}]: tone must be one of {', '.join(_UI_TONES)}")
            if binding_paths(tone_value):
                column["tone"] = tone_value
            else:
                column["tone"] = _check_tone(path, tone_value, f"{where}[{index}]")
        out.append(column)
    return tuple(out)


def _normalize_list(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    action_names: set[str],
    config: dict[str, Any],
    where: str,
) -> None:
    config["columns"] = _normalize_columns(
        path, decl.get("columns", ()), schema, f"{where}.columns"
    )
    search = decl.get("search", False)
    if not isinstance(search, bool):
        raise ContractViolation(f"{path}: {where}: search must be bool")
    config["search"] = search
    config["empty"] = decl.get("empty", "")
    if not isinstance(config["empty"], str):
        raise ContractViolation(f"{path}: {where}: empty must be text")
    if "row_action" in decl and decl["row_action"] is not None:
        config["row_action"] = _check_action_ref(
            path, decl["row_action"], action_names, f"{where}.row_action"
        )
    kind_actions = decl.get("kind_actions", ())
    if not isinstance(kind_actions, (list, tuple)):
        raise ContractViolation(f"{path}: {where}: kind_actions must be a list")
    config["kind_actions"] = tuple(
        _check_action_ref(path, item, action_names, f"{where}.kind_actions")
        for item in kind_actions
    )


def _normalize_form(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    action_names: set[str],
    config: dict[str, Any],
    where: str,
) -> None:
    raw_fields = decl.get("fields", ())
    if not isinstance(raw_fields, (list, tuple)):
        raise ContractViolation(f"{path}: {where}: fields must be a list")
    fields_out: list[Mapping[str, Any]] = []
    for index, item in enumerate(raw_fields):
        if not isinstance(item, Mapping):
            raise ContractViolation(f"{path}: {where}.fields[{index}]: must be a mapping")
        unknown = set(item) - {
            "name",
            "label",
            "type",
            "placeholder",
            "secret",
            "options",
            "bind",
            "format",
            "default",
            "required",
        }
        if unknown:
            raise ContractViolation(
                f"{path}: {where}.fields[{index}]: unknown key {min(unknown)!r}"
            )
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ContractViolation(f"{path}: {where}.fields[{index}]: name is required")
        label = item.get("label", name)
        if not isinstance(label, str):
            raise ContractViolation(f"{path}: {where}.fields[{index}]: label must be text")
        field_type = item.get("type", "text")
        if field_type not in FIELD_TYPES:
            raise ContractViolation(
                f"{path}: {where}.fields[{index}]: unknown field type {field_type!r}"
            )
        placeholder = item.get("placeholder", "")
        if not isinstance(placeholder, str):
            raise ContractViolation(
                f"{path}: {where}.fields[{index}]: placeholder must be text"
            )
        secret = item.get("secret", field_type == "secret")
        if not isinstance(secret, bool):
            raise ContractViolation(f"{path}: {where}.fields[{index}]: secret must be bool")
        field: dict[str, Any] = {
            "name": name,
            "label": label,
            "type": field_type,
            "placeholder": placeholder,
            "secret": secret,
        }
        if "bind" in item:
            field["bind"] = _require_binding(
                path, item["bind"], schema, where=f"{where}.fields[{index}]"
            )
        if "format" in item:
            field["format"] = _check_format(
                path, item["format"], f"{where}.fields[{index}]"
            )
        if "options" in item:
            options = item["options"]
            if isinstance(options, str):
                _require_binding(path, options, schema, where=f"{where}.fields[{index}].options")
                field["options"] = options
            elif isinstance(options, (list, tuple)):
                field["options"] = tuple(str(option) for option in options)
            else:
                raise ContractViolation(
                    f"{path}: {where}.fields[{index}]: options must be a list or binding"
                )
        if "default" in item:
            field["default"] = item["default"]
        if "required" in item:
            if not isinstance(item["required"], bool):
                raise ContractViolation(
                    f"{path}: {where}.fields[{index}]: required must be bool"
                )
            field["required"] = item["required"]
        fields_out.append(field)
    config["fields"] = tuple(fields_out)
    config["body"] = decl.get("body", "")
    if not isinstance(config["body"], str):
        raise ContractViolation(f"{path}: {where}: body must be text")
    if "submit_action" in decl and decl["submit_action"] is not None:
        config["submit_action"] = _check_action_ref(
            path, decl["submit_action"], action_names, f"{where}.submit_action"
        )


def _normalize_detail(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    config: dict[str, Any],
    where: str,
) -> None:
    raw_sections = decl.get("sections", ())
    if not isinstance(raw_sections, (list, tuple)):
        raise ContractViolation(f"{path}: {where}: sections must be a list")
    sections: list[Mapping[str, Any]] = []
    for index, section in enumerate(raw_sections):
        if not isinstance(section, Mapping):
            raise ContractViolation(f"{path}: {where}.sections[{index}]: must be a mapping")
        unknown = set(section) - {"title", "fields"}
        if unknown:
            raise ContractViolation(
                f"{path}: {where}.sections[{index}]: unknown key {min(unknown)!r}"
            )
        title = section.get("title", "")
        if not isinstance(title, str):
            raise ContractViolation(f"{path}: {where}.sections[{index}]: title must be text")
        fields_out = []
        raw_fields = section.get("fields", ())
        if not isinstance(raw_fields, (list, tuple)):
            raise ContractViolation(
                f"{path}: {where}.sections[{index}]: fields must be a list"
            )
        for field_index, item in enumerate(raw_fields):
            if not isinstance(item, Mapping):
                raise ContractViolation(
                    f"{path}: {where}.sections[{index}].fields[{field_index}]: must be a mapping"
                )
            unknown_field = set(item) - {"label", "bind", "format", "tone"}
            if unknown_field:
                raise ContractViolation(
                    f"{path}: {where}.sections[{index}].fields[{field_index}]: "
                    f"unknown key {min(unknown_field)!r}"
                )
            label = item.get("label")
            if not isinstance(label, str):
                raise ContractViolation(
                    f"{path}: {where}.sections[{index}].fields[{field_index}]: label must be text"
                )
            bind = _require_binding(
                path,
                item.get("bind"),
                schema,
                where=f"{where}.sections[{index}].fields[{field_index}]",
            )
            field: dict[str, Any] = {
                "label": label,
                "bind": bind,
                "format": _check_format(
                    path,
                    item.get("format", "plain"),
                    f"{where}.sections[{index}].fields[{field_index}]",
                ),
            }
            if "tone" in item:
                field["tone"] = _check_tone(
                    path,
                    item["tone"],
                    f"{where}.sections[{index}].fields[{field_index}]",
                )
            fields_out.append(field)
        sections.append({"title": title, "fields": tuple(fields_out)})
    config["sections"] = tuple(sections)


def _normalize_action_list(
    path: Path, raw: Any, action_names: set[str], where: str
) -> tuple[Any, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ContractViolation(f"{path}: {where}: actions must be a list")
    out: list[Any] = []
    for index, item in enumerate(raw):
        if isinstance(item, str):
            out.append(_check_action_ref(path, item, action_names, f"{where}[{index}]"))
            continue
        if isinstance(item, Mapping):
            unknown = set(item) - {"action", "name", "label", "tone", "key"}
            if unknown:
                raise ContractViolation(
                    f"{path}: {where}[{index}]: unknown key {min(unknown)!r}"
                )
            name = item.get("action", item.get("name"))
            _check_action_ref(path, name, action_names, f"{where}[{index}]")
            ref: dict[str, Any] = {"action": name}
            for extra in ("label", "tone", "key"):
                if extra in item:
                    if extra == "tone":
                        _check_tone(path, item[extra], f"{where}[{index}]")
                    elif not isinstance(item[extra], str):
                        raise ContractViolation(
                            f"{path}: {where}[{index}]: {extra} must be text"
                        )
                    ref[extra] = item[extra]
            out.append(ref)
            continue
        raise ContractViolation(f"{path}: {where}[{index}]: expected action name or mapping")
    return tuple(out)


def _normalize_bar(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    action_names: set[str],
    config: dict[str, Any],
    where: str,
) -> None:
    del schema
    for key in ("question", "body"):
        value = decl.get(key, "")
        if not isinstance(value, str):
            raise ContractViolation(f"{path}: {where}: {key} must be text")
        config[key] = value
    config["actions"] = _normalize_action_list(
        path, decl.get("actions", ()), action_names, f"{where}.actions"
    )


def _normalize_inline(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    config: dict[str, Any],
    where: str,
) -> None:
    role = decl.get("role", "")
    if not isinstance(role, str):
        raise ContractViolation(f"{path}: {where}: role must be text")
    if role and not binding_paths(role) and role not in _UI_ROLES:
        raise ContractViolation(f"{path}: {where}: unknown role {role!r}")
    config["role"] = role
    tone = decl.get("tone", "neutral")
    if not isinstance(tone, str):
        raise ContractViolation(f"{path}: {where}.tone: tone must be one of {', '.join(_UI_TONES)}")
    config["tone"] = tone if binding_paths(tone) else _check_tone(path, tone, f"{where}.tone")
    for key in ("headline", "meta", "detail", "syntax"):
        value = decl.get(key, "")
        if not isinstance(value, str):
            raise ContractViolation(f"{path}: {where}: {key} must be text")
        config[key] = value
    if "body" in decl and decl["body"] is not None:
        body = decl["body"]
        if isinstance(body, str):
            if binding_paths(body):
                _require_binding(path, body, schema, where=f"{where}.body")
            config["body"] = body
        else:
            raise ContractViolation(f"{path}: {where}: body must be a binding")
        if "format" in decl:
            config["format"] = _check_format(path, decl["format"], f"{where}.format")
    for key in ("failed", "duration"):
        value = decl.get(key)
        if isinstance(value, str):
            if binding_paths(value):
                _require_binding(path, value, schema, where=f"{where}.{key}")
            config[key] = value
        elif isinstance(value, (int, float, bool)):
            config[key] = value
        elif value is not None:
            raise ContractViolation(f"{path}: {where}: {key} must be a literal or binding")


def _normalize_status(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    config: dict[str, Any],
    where: str,
) -> None:
    del schema
    label = decl.get("label", "")
    value = decl.get("value", "")
    if not isinstance(label, str) or not isinstance(value, str):
        raise ContractViolation(f"{path}: {where}: label and value must be text")
    config["label"] = label
    config["value"] = value
    tone = decl.get("tone", "neutral")
    if not isinstance(tone, str):
        raise ContractViolation(f"{path}: {where}.tone: tone must be one of {', '.join(_UI_TONES)}")
    config["tone"] = tone if binding_paths(tone) else _check_tone(path, tone, f"{where}.tone")
    slot = decl.get("slot", "segment")
    if not isinstance(slot, str):
        raise ContractViolation(f"{path}: {where}: slot must be segment or badge")
    if not binding_paths(slot) and slot not in ("segment", "badge"):
        raise ContractViolation(f"{path}: {where}: slot must be segment or badge")
    config["slot"] = slot
    order = decl.get("order", 0)
    if isinstance(order, str):
        if not binding_paths(order):
            raise ContractViolation(f"{path}: {where}: order must be an integer")
        config["order"] = order
    elif not isinstance(order, int) or isinstance(order, bool):
        raise ContractViolation(f"{path}: {where}: order must be an integer")
    else:
        config["order"] = order


def _normalize_inspector(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    config: dict[str, Any],
    where: str,
) -> None:
    raw_fields = decl.get("fields", ())
    if not isinstance(raw_fields, (list, tuple)):
        raise ContractViolation(f"{path}: {where}: fields must be a list")
    fields_out = []
    for index, item in enumerate(raw_fields):
        if not isinstance(item, Mapping):
            raise ContractViolation(f"{path}: {where}.fields[{index}]: must be a mapping")
        unknown = set(item) - {"label", "bind", "format", "tone"}
        if unknown:
            raise ContractViolation(
                f"{path}: {where}.fields[{index}]: unknown key {min(unknown)!r}"
            )
        label = item.get("label")
        if not isinstance(label, str):
            raise ContractViolation(f"{path}: {where}.fields[{index}]: label must be text")
        bind = _require_binding(
            path, item.get("bind"), schema, where=f"{where}.fields[{index}]"
        )
        field: dict[str, Any] = {
            "label": label,
            "bind": bind,
            "format": _check_format(path, item.get("format", "plain"), f"{where}.fields[{index}]"),
        }
        if "tone" in item:
            field["tone"] = _check_tone(path, item["tone"], f"{where}.fields[{index}]")
        fields_out.append(field)
    config["fields"] = tuple(fields_out)
    for key in ("tables", "nodes"):
        value = decl.get(key)
        if value is None:
            config[key] = () if key == "tables" else None
        elif key == "tables":
            if not isinstance(value, (list, tuple)):
                raise ContractViolation(f"{path}: {where}: tables must be a list")
            config[key] = tuple(value)
        elif isinstance(value, str):
            if binding_paths(value):
                _require_binding(path, value, schema, where=f"{where}.nodes")
            config[key] = value
        else:
            raise ContractViolation(f"{path}: {where}: nodes must be a binding")


def _normalize_inbox(
    path: Path,
    decl: Mapping[str, Any],
    schema: SchemaSpec,
    action_names: set[str],
    config: dict[str, Any],
    where: str,
) -> None:
    del schema
    category = decl.get("category", "decision")
    if category not in ("decision", "done", "failed"):
        raise ContractViolation(
            f"{path}: {where}: category must be decision, done or failed"
        )
    config["category"] = category
    for key in ("title", "summary", "detail"):
        value = decl.get(key, "")
        if not isinstance(value, str):
            raise ContractViolation(f"{path}: {where}: {key} must be text")
        config[key] = value
    config["actions"] = _normalize_action_list(
        path, decl.get("actions", ()), action_names, f"{where}.actions"
    )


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
        validate_binding_path(raw)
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
    """Recursively freeze a normalized view config into mappings and tuples."""
    from types import MappingProxyType

    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value
