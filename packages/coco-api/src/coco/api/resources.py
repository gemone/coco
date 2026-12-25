"""The declarative resource contract.

A resource definition describes one kind of plugin-visible state: its scope
and retention, the closed schema of ``spec`` and ``status``, the actions a
client can send, and the immutable spec paths. Plugins declare definitions as
YAML inside their distribution; the core normalizes them into these frozen
data classes, validates them at plan time and serves resources through the
resource runtime.

The contract is presentation-free: definitions expose fields and action input
schemas only, and instances carry plain metadata, spec and status data. Every
user interface consumes resources over the runtime protocol and owns its own
presentation, formatting and navigation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast, runtime_checkable

from coco.api.errors import ResourceValidationError

Scope = Literal["session", "assembly", "user"]
Retention = Literal["ephemeral", "session", "durable"]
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
]
IntentOp = Literal["create", "update", "patch", "delete", "action"]
EventOp = Literal["added", "modified", "deleted"]
CommandLevel = Literal["info", "warning", "error"]

SCOPES: tuple[str, ...] = ("session", "assembly", "user")
RETENTIONS: tuple[str, ...] = ("ephemeral", "session", "durable")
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
    nested definitions participate. Actions, immutable paths and prose do not.
    """
    encoded = json.dumps(
        schema.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """One action declared by a resource definition.

    Actions are machine semantics only: a name, whether it targets the kind
    itself or one instance, the static arguments merged into every call, and
    the closed input schema used to validate provided arguments.
    """

    name: str
    kind_level: bool = False
    args: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    input: tuple[FieldSpec, ...] = ()

    def input_map(self) -> dict[str, FieldSpec]:
        return {item.name: item for item in self.input}


@dataclass(frozen=True, slots=True)
class ResourceRef:
    """Identity reference to one resource instance."""

    kind: str
    namespace: str = ""
    name: str = ""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The domain result of a Command invocation.

    UIs decide how to present the level and text; the runtime only carries
    the structured value.
    """

    level: CommandLevel = "info"
    text: str = ""


@dataclass(frozen=True, slots=True)
class ActionResult:
    """A controller's domain result for one action.

    ``result`` is an optional wire-safe payload (for example a
    :class:`CommandResult`); ``resources`` names resources affected by the
    action.
    """

    result: Any = None
    resources: tuple[ResourceRef, ...] = ()


@dataclass(frozen=True, slots=True)
class ResourceDefinition:
    """A normalized resource type definition."""

    owner: str
    kind: str
    scope: Scope
    retention: Retention
    schema: SchemaSpec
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
class IntentReply:
    """The outcome of one :class:`ResourceIntent`.

    Failures carry a readable ``error`` message plus machine-readable
    ``error_code`` and optional ``error_field``. Successes may carry a
    domain ``result`` payload and references to affected ``resources``.
    """

    request_id: str
    ok: bool
    error: str = ""
    error_code: str = ""
    error_field: str = ""
    result: Any = None
    resources: tuple[ResourceRef, ...] = ()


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
    ) -> ActionResult | CommandResult | Mapping[str, Any] | str | None: ...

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
    ) -> ResourceWatch:
        """Stream committed resource deltas, replaying after ``since``.

        A cursor older than the retained history window raises
        ``ResourceCursorExpired``; re-list the resource snapshot and resume
        from its current version.
        """
        ...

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
