"""The declarative resource contract.

A resource definition describes one kind of plugin-visible state: its scope
and retention, the closed schema of ``spec`` and ``status``, the views a front
projects from it, the actions a front can send back, and the immutable spec
paths. Plugins declare definitions as YAML inside their distribution; the core
normalizes them into these frozen data classes, validates them at plan time and
serves resources through the resource runtime.

Views are data and rendering is a frontend primitive. The projection function
here is deterministic: the same definition, resources, capabilities and
context produce the same :class:`ProjectedView` values in every front. Display
is never authoritative -- the stored resource is.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields as dataclass_fields
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast, runtime_checkable

from coco.api.errors import ResourceValidationError
from coco.api.ui import (
    UiCode,
    UiDiff,
    UiCapabilities,
    UiImage,
    UiNode,
    UiText,
    UiTone,
    adapt_nodes,
)

Scope = Literal["session", "assembly", "user"]
Retention = Literal["ephemeral", "session", "durable"]
Surface = Literal["bar", "overlay", "inline", "toast", "status", "inspector", "inbox"]
Component = Literal[
    "list", "form", "detail", "bar", "inline", "status", "inspector", "inbox"
]
FieldType = Literal[
    "text",
    "int",
    "float",
    "bool",
    "enum",
    "timestamp",
    "path",
    "secret",
    "list",
    "mapping",
    "section",
    "nodes",
]
ViewFormat = Literal[
    "plain",
    "markdown",
    "code",
    "diff",
    "image",
    "nodes",
    "timestamp",
    "duration",
    "bytes",
    "tokens",
]
IntentOp = Literal["create", "update", "patch", "delete", "action"]
EventOp = Literal["added", "modified", "deleted"]

SCOPES: tuple[str, ...] = ("session", "assembly", "user")
RETENTIONS: tuple[str, ...] = ("ephemeral", "session", "durable")
SURFACES: tuple[str, ...] = (
    "bar",
    "overlay",
    "inline",
    "toast",
    "status",
    "inspector",
    "inbox",
)
COMPONENTS: tuple[str, ...] = (
    "list",
    "form",
    "detail",
    "bar",
    "inline",
    "status",
    "inspector",
    "inbox",
)
FIELD_TYPES: tuple[str, ...] = (
    "text",
    "int",
    "float",
    "bool",
    "enum",
    "timestamp",
    "path",
    "secret",
    "list",
    "mapping",
    "section",
    "nodes",
)
VIEW_FORMATS: tuple[str, ...] = (
    "plain",
    "markdown",
    "code",
    "diff",
    "image",
    "nodes",
    "timestamp",
    "duration",
    "bytes",
    "tokens",
)

#: Allowed (scope, retention) pairs. The definition declares both; the pair
#: decides where the instance may live and how long it survives.
SCOPE_RETENTIONS: Mapping[str, tuple[str, ...]] = {
    "session": ("ephemeral", "session"),
    "assembly": ("ephemeral",),
    "user": ("durable",),
}


class _Missing:
    """The absence of a declared default, distinct from a literal null."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<missing>"


#: Marker for "the field declares no default"; ``None`` is a real default.
MISSING = _Missing()


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One normalized schema field.

    ``default`` is the effective value when the key is absent from an instance.
    ``of`` carries the item field of a ``list``; ``fields`` carries the nested
    fields of a ``section``. Constraints are optional and type-scoped.
    """

    name: str
    type: FieldType
    required: bool = False
    nullable: bool = False
    default: Any = MISSING
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    min: int | float | None = None
    max: int | float | None = None
    values: tuple[Any, ...] = ()
    of: FieldSpec | None = None
    fields: tuple[FieldSpec, ...] = ()

    def canonical(self) -> dict[str, Any]:
        """The normalized definition used by :func:`schema_hash`."""
        out: dict[str, Any] = {"name": self.name, "type": self.type}
        if self.required:
            out["required"] = True
        if self.nullable:
            out["nullable"] = True
        if self.default is not MISSING:
            out["default"] = _json_safe(self.default)
        if self.min_length is not None:
            out["min_length"] = self.min_length
        if self.max_length is not None:
            out["max_length"] = self.max_length
        if self.pattern is not None:
            out["pattern"] = self.pattern
        if self.min is not None:
            out["min"] = self.min
        if self.max is not None:
            out["max"] = self.max
        if self.values:
            out["values"] = [_json_safe(value) for value in self.values]
        if self.of is not None:
            out["of"] = self.of.canonical()
        if self.fields:
            out["fields"] = [item.canonical() for item in self.fields]
        return out

    def field_map(self) -> dict[str, FieldSpec]:
        return {item.name: item for item in self.fields}


@dataclass(frozen=True, slots=True)
class SchemaSpec:
    """The normalized schema: top-level spec fields and status fields."""

    spec: tuple[FieldSpec, ...] = ()
    status: tuple[FieldSpec, ...] = ()

    def canonical(self) -> dict[str, Any]:
        return {
            "spec": [item.canonical() for item in self.spec],
            "status": [item.canonical() for item in self.status],
        }

    @property
    def hash(self) -> str:
        return schema_hash(self)


def schema_hash(schema: SchemaSpec) -> str:
    """SHA-256 of the normalized spec/status field definitions only.

    Field names, types, required/nullable flags, defaults, constraints and
    nested definitions participate. Views, action labels and prose do not.
    """
    encoded = json.dumps(
        schema.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """One action declared by a resource definition."""

    name: str
    label: str = ""
    tone: UiTone = "neutral"
    key: str = ""
    kind_level: bool = False
    args: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    input: tuple[FieldSpec, ...] = ()

    def input_map(self) -> dict[str, FieldSpec]:
        return {item.name: item for item in self.input}


@dataclass(frozen=True, slots=True)
class Condition:
    """A single-path condition: truthiness, or equality when ``equals`` is set."""

    path: str
    equals: Any = MISSING


@dataclass(frozen=True, slots=True)
class ViewSpec:
    """One normalized view of a definition.

    ``config`` is a frozen, wire-safe mapping holding the component-specific
    fields after normalization. The convenience properties below read the
    common ones.
    """

    name: str
    surface: Surface
    component: Component
    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def title(self) -> str:
        value = self.config.get("title", "")
        return value if isinstance(value, str) else ""

    @property
    def when(self) -> Condition | None:
        value = self.config.get("when")
        return value if isinstance(value, Condition) else None


@dataclass(frozen=True, slots=True)
class ResourceDefinition:
    """A normalized resource type definition."""

    owner: str
    kind: str
    scope: Scope
    retention: Retention
    schema: SchemaSpec
    views: tuple[ViewSpec, ...]
    actions: tuple[ActionSpec, ...]
    immutable: frozenset[str]
    concurrency: int = 1
    version: str = ""
    schema_hash: str = ""

    def __post_init__(self) -> None:
        if not self.schema_hash:
            object.__setattr__(self, "schema_hash", self.schema.hash)

    @property
    def type(self) -> str:
        return f"{self.owner}/{self.kind}"

    def action(self, name: str) -> ActionSpec | None:
        for item in self.actions:
            if item.name == name:
                return item
        return None

    def view(self, name: str) -> ViewSpec | None:
        for item in self.views:
            if item.name == name:
                return item
        return None


@dataclass(frozen=True, slots=True)
class ObjectMeta:
    """Identity and version metadata carried by every resource instance."""

    uid: str = ""
    resource_version: int = 0
    generation: int = 0
    labels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    annotations: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    created_at: float = 0.0
    schema_version: str = ""
    schema_hash: str = ""
    #: Identity inside the kind's namespace. Kept on the metadata so a
    #: projection over a bare :class:`Resource` stays self-describing.
    namespace: str = ""
    name: str = ""


@dataclass(frozen=True, slots=True)
class Resource:
    """One resource instance: identity, desired spec, observed status."""

    kind: str
    metadata: ObjectMeta
    spec: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    status: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class ResourceIntent:
    """The only write path into resource storage."""

    op: IntentOp
    kind: str
    namespace: str = ""
    name: str = ""
    spec: Mapping[str, Any] | None = None
    action: str = ""
    args: Mapping[str, Any] = field(default_factory=dict)
    resource_version: int | None = None
    request_id: str = ""


@dataclass(frozen=True, slots=True)
class ViewRef:
    """A frontend-mountable reference to one view or collection."""

    kind: str
    view: str
    namespace: str = ""
    name: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IntentReply:
    """The outcome of one :class:`ResourceIntent`."""

    request_id: str
    ok: bool
    error: str = ""
    notice: str = ""
    view: ViewRef | None = None


@dataclass(frozen=True, slots=True)
class ResourceEvent:
    """One committed resource change on the watch stream."""

    op: EventOp
    resource: Resource
    resource_version: int


class ResourceController(Protocol):
    """One controller per resource kind: reconcile, actions, deletion."""

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None: ...

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> str | ViewRef | None: ...

    async def on_deleted(self, resource: Resource) -> None: ...


class ReconcileApi(Protocol):
    """The write interface handed to controllers."""

    @property
    def resource(self) -> Resource: ...

    async def status(self, status: Mapping[str, Any]) -> Resource: ...

    async def apply(self, intent: ResourceIntent) -> IntentReply: ...


@runtime_checkable
class ResourceWatch(Protocol):
    """One resource watch subscription."""

    cancelled: bool

    def cancel(self) -> None: ...


class ResourceApi(Protocol):
    """The resource interface plugins, drivers and frontends consume."""

    def definitions(self) -> tuple[ResourceDefinition, ...]: ...

    def definition(self, kind: str) -> ResourceDefinition | None: ...

    def get(self, kind: str, namespace: str, name: str) -> Resource | None: ...

    def list(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]: ...

    def watch(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch: ...

    async def apply(self, intent: ResourceIntent) -> IntentReply: ...

    def request_reconcile(self, kind: str, namespace: str = "", name: str = "") -> None:
        """Ask the runtime to re-run reconcile for one resource.

        The trigger does not change the resource's spec, generation or
        resourceVersion and emits no event; unknown resources, unregistered
        kinds, absent controllers and unstarted or closed runtimes are ignored.
        """
        ...

    async def activate_session(self, namespace: str) -> None: ...

    async def leave_session(self, namespace: str) -> None: ...

    async def purge_namespace(self, namespace: str) -> None: ...


# --- schema normalization and validation ------------------------------------


def _json_safe(value: Any) -> Any:
    """Convert a schema value into a deterministic JSON-safe form."""
    if isinstance(value, UiText):
        return {"node": "text", "text": value.text, "format": value.format, "tone": value.tone}
    if isinstance(value, UiCode):
        return {"node": "code", "text": value.text, "language": value.language}
    if isinstance(value, UiDiff):
        return {"node": "diff", "patch": value.patch, "path": value.path}
    if isinstance(value, UiImage):
        return {"node": "image", "path": value.path, "alt": value.alt, "mime": value.mime}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def normalize_field(name: Any, raw: Any) -> FieldSpec:
    """Normalize one YAML field declaration into a :class:`FieldSpec`.

    Unknown keys, invalid types, constraint/type mismatches and default values
    that do not match their own field are rejected with a message naming the
    field path.
    """
    if not isinstance(name, str) or not name:
        raise ResourceValidationError("schema field names must be non-empty strings")
    if not isinstance(raw, Mapping):
        raise ResourceValidationError(f"field {name!r} must be a mapping")
    unknown = set(raw) - {
        "type",
        "required",
        "nullable",
        "default",
        "min_length",
        "max_length",
        "pattern",
        "min",
        "max",
        "values",
        "of",
        "fields",
    }
    if unknown:
        key = min(unknown)
        raise ResourceValidationError(f"field {name!r}: unknown key {key!r}")
    type_name = raw.get("type")
    if not isinstance(type_name, str) or type_name not in FIELD_TYPES:
        raise ResourceValidationError(
            f"field {name!r}: unknown field type {type_name!r}; "
            f"expected one of {', '.join(FIELD_TYPES)}"
        )
    field_type = cast(FieldType, type_name)
    bool_values: dict[str, bool] = {}
    for flag in ("required", "nullable"):
        value = raw.get(flag, False)
        if not isinstance(value, bool):
            raise ResourceValidationError(f"field {name!r}.{flag}: expected bool")
        bool_values[flag] = value
    for key in ("min_length", "max_length"):
        value = raw.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 0
        ):
            raise ResourceValidationError(f"field {name!r}.{key}: expected a non-negative integer")
    for key in ("min", "max"):
        value = raw.get(key)
        if value is not None and (
            not isinstance(value, (int, float)) or isinstance(value, bool)
        ):
            raise ResourceValidationError(f"field {name!r}.{key}: expected a number")
    pattern = raw.get("pattern")
    if pattern is not None:
        if not isinstance(pattern, str):
            raise ResourceValidationError(f"field {name!r}.pattern: expected text")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ResourceValidationError(
                f"field {name!r}.pattern: invalid regular expression: {exc}"
            ) from None
    values_raw = raw.get("values")
    values: tuple[Any, ...] = ()
    if values_raw is not None:
        if not isinstance(values_raw, (list, tuple)) or not values_raw:
            raise ResourceValidationError(f"field {name!r}.values: expected a non-empty list")
        values = tuple(values_raw)
    of_spec: FieldSpec | None = None
    if "of" in raw and raw["of"] is not None:
        raw_of = raw["of"]
        if isinstance(raw_of, str):
            of_spec = normalize_field("item", {"type": raw_of})
        elif isinstance(raw_of, Mapping):
            of_spec = normalize_field("item", raw_of)
        else:
            raise ResourceValidationError(f"field {name!r}.of: expected a type name or mapping")
    nested: tuple[FieldSpec, ...] = ()
    if "fields" in raw and raw["fields"] is not None:
        raw_fields = raw["fields"]
        if not isinstance(raw_fields, Mapping):
            raise ResourceValidationError(f"field {name!r}.fields: expected a mapping")
        seen: set[str] = set()
        normalized: list[FieldSpec] = []
        for child_name, child_raw in raw_fields.items():
            if child_name in seen:
                raise ResourceValidationError(f"field {name!r}: duplicate field {child_name!r}")
            seen.add(child_name)
            normalized.append(normalize_field(f"{name}.{child_name}", child_raw))
            # Normalize names back to the local key; the dotted name is only
            # for error reporting.
            normalized[-1] = _rename_field(normalized[-1], child_name)
        nested = tuple(normalized)

    # Type-scoped requirements and constraints.
    if type_name == "enum" and not values:
        raise ResourceValidationError(f"field {name!r}: enum requires a non-empty values list")
    if type_name != "enum" and values:
        raise ResourceValidationError(f"field {name!r}.values: only enum fields take values")
    if type_name == "list" and of_spec is None:
        raise ResourceValidationError(f"field {name!r}: list requires an of item type")
    if type_name != "list" and of_spec is not None:
        raise ResourceValidationError(f"field {name!r}.of: only list fields take of")
    if type_name == "section" and not nested:
        raise ResourceValidationError(f"field {name!r}: section requires fields")
    if type_name != "section" and nested:
        raise ResourceValidationError(f"field {name!r}.fields: only section fields take fields")
    for key in ("min_length", "max_length"):
        if raw.get(key) is not None and type_name not in ("text", "path", "secret", "list"):
            raise ResourceValidationError(
                f"field {name!r}.{key}: not supported for {type_name}"
            )
    if pattern is not None and type_name not in ("text", "path", "secret"):
        raise ResourceValidationError(
            f"field {name!r}.pattern: not supported for {type_name}"
        )
    for key in ("min", "max"):
        if raw.get(key) is not None and type_name not in ("int", "float"):
            raise ResourceValidationError(f"field {name!r}.{key}: not supported for {type_name}")
    if (
        raw.get("min") is not None
        and raw.get("max") is not None
        and raw["min"] > raw["max"]
    ):
        raise ResourceValidationError(f"field {name!r}: min is greater than max")
    if (
        raw.get("min_length") is not None
        and raw.get("max_length") is not None
        and raw["min_length"] > raw["max_length"]
    ):
        raise ResourceValidationError(f"field {name!r}: min_length is greater than max_length")
    if type_name == "int":
        for key in ("min", "max"):
            value = raw.get(key)
            if value is not None and not isinstance(value, int):
                raise ResourceValidationError(
                    f"field {name!r}.{key}: expected an integer for int fields"
                )
    has_default = "default" in raw
    default = raw.get("default") if has_default else MISSING
    spec = FieldSpec(
        name=name,
        type=field_type,
        required=bool_values["required"],
        nullable=bool_values["nullable"],
        default=default,
        min_length=raw.get("min_length"),
        max_length=raw.get("max_length"),
        pattern=pattern,
        min=raw.get("min"),
        max=raw.get("max"),
        values=values,
        of=of_spec,
        fields=nested,
    )
    if has_default:
        _validate_single(spec, default, path=f"{name}.default")
    return spec


def _rename_field(spec: FieldSpec, name: str) -> FieldSpec:
    return FieldSpec(
        name=name,
        type=spec.type,
        required=spec.required,
        nullable=spec.nullable,
        default=spec.default,
        min_length=spec.min_length,
        max_length=spec.max_length,
        pattern=spec.pattern,
        min=spec.min,
        max=spec.max,
        values=spec.values,
        of=spec.of,
        fields=spec.fields,
    )


def normalize_schema_fields(raw: Any, *, where: str) -> tuple[FieldSpec, ...]:
    """Normalize one mapping of field declarations."""
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ResourceValidationError(f"{where}: expected a mapping of field declarations")
    out: list[FieldSpec] = []
    seen: set[str] = set()
    for name, decl in raw.items():
        if not isinstance(name, str) or not name:
            raise ResourceValidationError(f"{where}: field names must be non-empty strings")
        if "." in name or "[" in name or "]" in name:
            raise ResourceValidationError(f"{where}: invalid field name {name!r}")
        if name in seen:
            raise ResourceValidationError(f"{where}: duplicate field {name!r}")
        seen.add(name)
        try:
            out.append(normalize_field(name, decl))
        except ResourceValidationError as exc:
            raise ResourceValidationError(f"{where}: {exc}") from None
    return tuple(out)


def _lookup(mapping: Mapping[str, Any], path: str) -> Any:
    current: Any = mapping
    for segment in path.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return MISSING
        current = current[segment]
    return current


def _assign(mapping: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current = mapping
    for segment in parts[:-1]:
        child = current.get(segment)
        if not isinstance(child, dict):
            child = {}
            current[segment] = child
        current = child
    current[parts[-1]] = value


def _validate_single(spec: FieldSpec, value: Any, *, path: str) -> Any:
    """Validate one value against one field spec; return a normalized copy."""
    if value is None:
        if spec.nullable:
            return None
        raise ResourceValidationError(f"{path}: null is not allowed")
    kind = spec.type
    if kind == "bool":
        if not isinstance(value, bool):
            raise ResourceValidationError(f"{path}: expected bool")
        return value
    if kind == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ResourceValidationError(f"{path}: expected int")
        if spec.min is not None and value < spec.min:
            raise ResourceValidationError(f"{path}: must be >= {spec.min}")
        if spec.max is not None and value > spec.max:
            raise ResourceValidationError(f"{path}: must be <= {spec.max}")
        return value
    if kind == "float":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ResourceValidationError(f"{path}: expected float")
        number = float(value)
        if spec.min is not None and number < spec.min:
            raise ResourceValidationError(f"{path}: must be >= {spec.min}")
        if spec.max is not None and number > spec.max:
            raise ResourceValidationError(f"{path}: must be <= {spec.max}")
        return number
    if kind in ("text", "path", "secret"):
        if not isinstance(value, str):
            raise ResourceValidationError(f"{path}: expected text")
        if spec.min_length is not None and len(value) < spec.min_length:
            raise ResourceValidationError(f"{path}: must be at least {spec.min_length} characters")
        if spec.max_length is not None and len(value) > spec.max_length:
            raise ResourceValidationError(f"{path}: must be at most {spec.max_length} characters")
        if spec.pattern is not None and re.fullmatch(spec.pattern, value) is None:
            raise ResourceValidationError(f"{path}: does not match pattern {spec.pattern!r}")
        return value
    if kind == "enum":
        if value not in spec.values:
            allowed = ", ".join(repr(item) for item in spec.values)
            raise ResourceValidationError(f"{path}: expected one of {allowed}")
        return value
    if kind == "timestamp":
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ResourceValidationError(f"{path}: expected timestamp")
        if isinstance(value, str) and not value:
            raise ResourceValidationError(f"{path}: expected timestamp")
        return value
    if kind == "list":
        if not isinstance(value, (list, tuple)):
            raise ResourceValidationError(f"{path}: expected list")
        if spec.min_length is not None and len(value) < spec.min_length:
            raise ResourceValidationError(f"{path}: must have at least {spec.min_length} items")
        if spec.max_length is not None and len(value) > spec.max_length:
            raise ResourceValidationError(f"{path}: must have at most {spec.max_length} items")
        assert spec.of is not None
        return [
            _validate_single(spec.of, item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if kind == "mapping":
        if not isinstance(value, Mapping):
            raise ResourceValidationError(f"{path}: expected mapping")
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ResourceValidationError(f"{path}: mapping keys must be strings")
            out[key] = _json_safe(item)
        return out
    if kind == "section":
        if not isinstance(value, Mapping):
            raise ResourceValidationError(f"{path}: expected mapping")
        return validate_fields(spec.fields, value, where=path)
    if kind == "nodes":
        if not isinstance(value, (list, tuple)):
            raise ResourceValidationError(f"{path}: expected a tuple of UiNode")
        out_nodes: list[UiNode] = []
        for index, item in enumerate(value):
            if not isinstance(item, (UiText, UiCode, UiDiff, UiImage)):
                raise ResourceValidationError(
                    f"{path}[{index}]: expected a UiNode (text, code, diff or image)"
                )
            out_nodes.append(item)
        return tuple(out_nodes)
    raise ResourceValidationError(f"{path}: unsupported field type {kind!r}")


def validate_fields(
    fields: Sequence[FieldSpec],
    value: Any,
    *,
    where: str = "",
    require_required: bool = True,
) -> dict[str, Any]:
    """Validate a mapping against a field list, filling defaults.

    Returns a fresh mapping. Defaults are the effective value: a missing key
    takes its declared default, and nested sections fill their own defaults.
    Unknown keys and type errors name the full field path.
    """
    if not isinstance(value, Mapping):
        raise ResourceValidationError(f"{where or 'value'}: expected a mapping")
    by_name = {item.name: item for item in fields}
    unknown = set(value) - set(by_name)
    if unknown:
        key = min(unknown)
        raise ResourceValidationError(
            f"{where + '.' if where else ''}{key}: unknown field"
        )
    out: dict[str, Any] = {}
    for item in fields:
        path = f"{where + '.' if where else ''}{item.name}"
        if item.name in value:
            out[item.name] = _validate_single(item, value[item.name], path=path)
        elif item.default is not MISSING:
            if item.type == "section" and isinstance(item.default, Mapping):
                out[item.name] = validate_fields(
                    item.fields, item.default, where=path
                )
            else:
                out[item.name] = _validate_single(
                    item, copy.deepcopy(item.default), path=path
                )
        elif item.required and require_required:
            raise ResourceValidationError(f"{path}: required")
    return out


def validate_spec_fields(
    fields: Sequence[FieldSpec], value: Mapping[str, Any], *, where: str = "spec"
) -> dict[str, Any]:
    return validate_fields(fields, value, where=where)


def validate_resource_value(
    definition: ResourceDefinition, value: Mapping[str, Any], *, where: str = "spec"
) -> dict[str, Any]:
    """Validate a spec or status mapping against its definition's schema."""
    fields = definition.schema.spec if where == "spec" else definition.schema.status
    return validate_fields(fields, value, where=where)


def validate_action_args(
    action: ActionSpec,
    provided: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge static action args with form input and validate against input."""
    merged: dict[str, Any] = dict(action.args)
    if provided:
        merged.update(provided)
    return validate_fields(action.input, merged, where="args")


# --- projection --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProjectionContext:
    """Frontend-independent runtime context used while projecting views."""

    session: str = ""
    model: str = ""
    profile: str = ""


@dataclass(frozen=True, slots=True)
class ProjectedView:
    """One view value projected from a definition and its resources.

    ``data`` holds the component fields with bindings resolved. For collection
    views (``list``) it carries ``rows``; for per-resource views it carries the
    bound fields for that resource.
    """

    kind: str
    view: str
    surface: Surface
    component: Component
    namespace: str
    name: str
    title: str
    data: Mapping[str, Any]
    context: ProjectionContext = field(default_factory=ProjectionContext)

    @property
    def payload(self) -> Mapping[str, Any]:
        return self.data


_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
_PATH = re.compile(r"^(?:spec|status)(?:\.[A-Za-z_][A-Za-z0-9_-]*)+$")


def validate_binding_path(path: str) -> tuple[str, str]:
    """Validate and split ``spec.a.b`` / ``status.a``; return (root, subpath)."""
    if not _PATH.fullmatch(path):
        raise ResourceValidationError(
            f"binding path {path!r} must start with spec. or status. and use mapping keys"
        )
    root, _, rest = path.partition(".")
    return root, rest


def binding_paths(template: Any) -> tuple[str, ...]:
    """Every ``{spec.x}`` / ``{status.x}`` path a binding string references."""
    if not isinstance(template, str):
        return ()
    return tuple(match.group(1).strip() for match in _PLACEHOLDER.finditer(template))


def binding_references(template: Any) -> tuple[str, ...]:
    """Validate a binding template and return its referenced paths."""
    paths = binding_paths(template)
    if not paths:
        raise ResourceValidationError(f"binding {template!r} contains no path placeholder")
    for raw in paths:
        validate_binding_path(raw)
    return tuple(raw for raw in paths)


def _lookup_resource(resource: Resource, path: str) -> Any:
    root, subpath = validate_binding_path(path)
    source = resource.spec if root == "spec" else resource.status
    value = _lookup(source, subpath)
    return None if value is MISSING else value


def bind_value(template: Any, resource: Resource) -> Any:
    """Resolve a binding template against one resource.

    A template that is exactly one placeholder returns the raw value (keeping
    numbers, booleans, nodes and lists intact). A mixed template substitutes
    each placeholder with its text form.
    """
    if not isinstance(template, str):
        return template
    paths = binding_paths(template)
    if not paths:
        return template
    exact = _PLACEHOLDER.fullmatch(template)
    if exact is not None:
        return _lookup_resource(resource, exact.group(1).strip())
    return _PLACEHOLDER.sub(
        lambda match: _value_text(_lookup_resource(resource, match.group(1).strip())),
        template,
    )


def _value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(_value_text(item) for item in value)
    if isinstance(value, Mapping):
        return json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def evaluate_condition(condition: Condition | None, resource: Resource) -> bool:
    """Evaluate a single-path truthiness or equality condition."""
    if condition is None:
        return True
    value = _lookup_resource(resource, condition.path)
    if condition.equals is MISSING:
        return bool(value)
    return value == condition.equals


def _capabilities(capabilities: Any) -> Any:
    if capabilities is None:
        return UiCapabilities(front="fallback")
    return capabilities


def _resolve_binding(
    template: Any,
    resource: Resource,
    capabilities: Any,
    *,
    fmt: str | None = None,
) -> Any:
    value = bind_value(template, resource)
    if fmt == "nodes":
        if value is None:
            nodes: tuple[Any, ...] = ()
        elif isinstance(value, (UiText, UiCode, UiDiff, UiImage)):
            nodes = (value,)
        elif isinstance(value, (list, tuple)):
            nodes = tuple(value)
        else:
            nodes = (UiText(_value_text(value)),)
        return adapt_nodes(nodes, _capabilities(capabilities))
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, (UiText, UiCode, UiDiff, UiImage)) for item in value
    ):
        return adapt_nodes(value, _capabilities(capabilities))
    return value


def _resolve_text(value: Any, resource: Resource, capabilities: Any) -> Any:
    if isinstance(value, str):
        if binding_paths(value):
            return _resolve_binding(value, resource, capabilities)
        return value
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _resolve_text(item, resource, capabilities) for key, item in value.items()}
        )
    if isinstance(value, tuple):
        return tuple(_resolve_text(item, resource, capabilities) for item in value)
    return value


def _action_ref(definition: ResourceDefinition, name: str) -> Mapping[str, Any]:
    action = definition.action(name)
    if action is None:
        return MappingProxyType({"name": name, "label": name, "tone": "neutral", "key": "", "kind_level": False})
    return MappingProxyType(
        {
            "name": action.name,
            "label": action.label or action.name,
            "tone": action.tone,
            "key": action.key,
            "kind_level": action.kind_level,
            "input": tuple(item.name for item in action.input),
        }
    )


def _project_field(
    raw: Mapping[str, Any],
    resource: Resource,
    capabilities: Any,
    *,
    default_format: str = "plain",
) -> Mapping[str, Any]:
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in ("bind", "when"):
            continue
        out[key] = _resolve_text(value, resource, capabilities)
    bind = raw.get("bind")
    fmt = raw.get("format", default_format)
    out["format"] = fmt
    if bind is not None:
        out["value"] = _resolve_binding(bind, resource, capabilities, fmt=fmt)
    elif "value" in raw:
        # Static values still pass through capability adaptation.
        value = raw["value"]
        if fmt == "nodes" and isinstance(value, (list, tuple)):
            out["value"] = adapt_nodes(value, _capabilities(capabilities))
    return MappingProxyType(out)


def _project_list(
    definition: ResourceDefinition,
    view: ViewSpec,
    resources: Sequence[Resource],
    capabilities: Any,
    context: ProjectionContext,
) -> ProjectedView:
    config = view.config
    condition = view.when
    matched = [item for item in resources if evaluate_condition(condition, item)]
    columns = tuple(config.get("columns", ()))
    rows: list[Mapping[str, Any]] = []
    for resource in matched:
        cells = tuple(
            _project_field(column, resource, capabilities) for column in columns
        )
        values = {
            str(column.get("label", "")): cell.get("value")
            for column, cell in zip(columns, cells, strict=True)
        }
        rows.append(
            MappingProxyType(
                {
                    "namespace": resource.metadata.namespace,
                    "name": resource.metadata.name,
                    "uid": resource.metadata.uid,
                    "resource_version": resource.metadata.resource_version,
                    "generation": resource.metadata.generation,
                    "cells": cells,
                    "values": MappingProxyType(values),
                    "spec": resource.spec,
                    "status": resource.status,
                    "current": _is_current(view, resource, context),
                }
            )
        )
    namespace = ""
    namespaces = {row["namespace"] for row in rows}
    if len(namespaces) == 1:
        namespace = next(iter(namespaces))
    kind_actions = tuple(
        _action_ref(definition, name) for name in config.get("kind_actions", ())
    )
    row_action = config.get("row_action")
    data = MappingProxyType(
        {
            "title": _resolve_text(config.get("title", ""), resources[0] if resources else _EMPTY_RESOURCE, capabilities),
            "columns": tuple(
                MappingProxyType(
                    {
                        key: _resolve_text(value, resources[0] if resources else _EMPTY_RESOURCE, capabilities)
                        if key not in ("bind", "format")
                        else value
                        for key, value in column.items()
                    }
                )
                for column in columns
            ),
            "rows": tuple(rows),
            "search": bool(config.get("search", False)),
            "row_action": _action_ref(definition, row_action) if row_action else None,
            "kind_actions": kind_actions,
            "actions": kind_actions,
            "empty": config.get("empty", ""),
            "kind": definition.type,
            "view": view.name,
        }
    )
    return ProjectedView(
        kind=definition.type,
        view=view.name,
        surface=view.surface,
        component=view.component,
        namespace=namespace,
        name="",
        title=_resolve_text(config.get("title", ""), resources[0] if resources else _EMPTY_RESOURCE, capabilities)
        if isinstance(config.get("title"), str)
        else "",
        data=data,
        context=context,
    )


_EMPTY_META = ObjectMeta()
_EMPTY_RESOURCE = Resource(kind="", metadata=_EMPTY_META)


def _namespace_of(resource: Resource) -> str:
    return resource.metadata.namespace


def _name_of(resource: Resource) -> str:
    return resource.metadata.name


def _is_current(view: ViewSpec, resource: Resource, context: ProjectionContext) -> bool:
    del view
    current = resource.status.get("current")
    if isinstance(current, bool):
        return current
    if context.model and (
        resource.metadata.name == context.model
        or resource.status.get("model") == context.model
    ):
        return True
    return bool(
        context.profile
        and (
            resource.metadata.name == context.profile
            or resource.status.get("profile") == context.profile
            or current == context.profile
        )
    )


def _project_one(
    definition: ResourceDefinition,
    view: ViewSpec,
    resource: Resource,
    capabilities: Any,
    context: ProjectionContext,
) -> ProjectedView:
    config = view.config
    namespace = _namespace_of(resource)
    name = _name_of(resource)
    component = view.component
    data: dict[str, Any] = {
        "kind": definition.type,
        "view": view.name,
        "namespace": namespace,
        "name": name,
        "uid": resource.metadata.uid,
        "resource_version": resource.metadata.resource_version,
        "generation": resource.metadata.generation,
        "spec": resource.spec,
        "status": resource.status,
    }
    if component == "form":
        fields_out = tuple(
            _project_field(item, resource, capabilities) for item in config.get("fields", ())
        )
        data["fields"] = fields_out
        data["body"] = _resolve_text(config.get("body", ""), resource, capabilities)
        submit = config.get("submit_action")
        data["submit_action"] = _action_ref(definition, submit) if submit else None
    elif component == "detail":
        sections = []
        for section in config.get("sections", ()):
            section_fields = tuple(
                _project_field(item, resource, capabilities)
                for item in section.get("fields", ())
            )
            sections.append(
                MappingProxyType(
                    {
                        "title": _resolve_text(section.get("title", ""), resource, capabilities),
                        "fields": section_fields,
                    }
                )
            )
        data["sections"] = tuple(sections)
    elif component == "bar":
        data["question"] = _resolve_text(config.get("question", ""), resource, capabilities)
        data["body"] = _resolve_text(config.get("body", ""), resource, capabilities)
        actions = config.get("actions", ())
        data["actions"] = tuple(
            _action_ref(definition, item) if isinstance(item, str) else MappingProxyType(dict(item))
            for item in actions
        )
    elif component == "inline":
        for key in ("role", "tone"):
            data[key] = _resolve_text(config.get(key, ""), resource, capabilities)
        for key in ("headline", "meta", "detail", "syntax"):
            data[key] = _resolve_text(config.get(key, ""), resource, capabilities)
        body = config.get("body")
        if body is not None:
            fmt = config.get("format", "nodes")
            data["body"] = _resolve_binding(body, resource, capabilities, fmt=fmt)
        else:
            data["body"] = None
        for key in ("failed", "duration"):
            value = config.get(key)
            if isinstance(value, str) and binding_paths(value):
                data[key] = _resolve_binding(value, resource, capabilities)
            else:
                data[key] = value
    elif component == "status":
        for key in ("label", "value"):
            raw = config.get(key, "")
            data[key] = _resolve_text(raw, resource, capabilities)
        data["tone"] = _resolve_text(config.get("tone", "neutral"), resource, capabilities)
        data["slot"] = _resolve_text(config.get("slot", "segment"), resource, capabilities)
        data["order"] = _resolve_text(config.get("order", 0), resource, capabilities)
    elif component == "inspector":
        data["fields"] = tuple(
            _project_field(item, resource, capabilities)
            for item in config.get("fields", ())
        )
        data["tables"] = tuple(
            _resolve_text(item, resource, capabilities) for item in config.get("tables", ())
        )
        body = config.get("nodes")
        if body is not None:
            data["nodes"] = (
                _resolve_binding(body, resource, capabilities, fmt="nodes")
                if isinstance(body, str)
                else adapt_nodes(body, capabilities)
            )
        else:
            data["nodes"] = ()
    elif component == "inbox":
        for key in ("category", "title", "summary", "detail"):
            raw = config.get(key, "")
            data[key] = _resolve_text(raw, resource, capabilities)
        actions = config.get("actions", ())
        data["actions"] = tuple(
            _action_ref(definition, item) if isinstance(item, str) else MappingProxyType(dict(item))
            for item in actions
        )
    else:
        for key, value in config.items():
            data[key] = _resolve_text(value, resource, capabilities)
    return ProjectedView(
        kind=definition.type,
        view=view.name,
        surface=view.surface,
        component=view.component,
        namespace=namespace,
        name=name,
        title=_resolve_text(config.get("title", ""), resource, capabilities)
        if isinstance(config.get("title"), str)
        else "",
        data=MappingProxyType(data),
        context=context,
    )


def project(
    definition: ResourceDefinition,
    resources: Iterable[Resource],
    capabilities: Any,
    context: ProjectionContext | None = None,
) -> tuple[ProjectedView, ...]:
    """Project a definition's views over resources deterministically.

    Collection (``list``) views produce one projected view carrying every
    matching resource as a row. Other components project once per resource.
    Resources are ordered by identity; views keep declaration order. Bindings
    are resolved and ``nodes`` values degrade through the front's capabilities.
    """
    context = context or ProjectionContext()
    ordered = sorted(resources, key=lambda item: (_namespace_of(item), _name_of(item)))
    output: list[ProjectedView] = []
    for view in definition.views:
        if view.component == "list":
            output.append(
                _project_list(definition, view, ordered, capabilities, context)
            )
            continue
        condition = view.when
        for resource in ordered:
            if not evaluate_condition(condition, resource):
                continue
            output.append(
                _project_one(definition, view, resource, capabilities, context)
            )
    return tuple(output)
