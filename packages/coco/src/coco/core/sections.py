"""Declared configuration sections: each plugin's table through its declared spec.

The one conversion path a declared section has. It runs at the end of
``resolve.solve`` -- structural errors keep precedence -- and again in
``RealContext`` at construction and on reload, so ``ctx.config(Spec)`` hands
back an instance the core already converted and froze, and no plugin converts
its own section. A plugin that declares no ``config_spec`` gets its raw table
verbatim: the third-party adoption path.

``coco explain <plugin>`` reads the same declarations through ``definition``:
one row per field, straight from ``msgspec.inspect.type_info`` -- annotations
are resolved once by the struct machinery and never re-evaluated.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import msgspec
from coco.api.errors import ConfigError, ContractViolation
from coco.core.discovery import Discovered


@dataclass(frozen=True, slots=True)
class FieldDoc:
    """One field of a declared section, as ``coco explain`` renders it.

    ``type``, ``default`` and ``constraints`` are rendered text -- the
    annotation and the default the way an operator reads them, not the objects
    behind them. ``constraints`` is empty when the annotation carries none.
    """

    name: str
    type: str
    default: str
    constraints: str


def definition(spec: type[msgspec.Struct]) -> tuple[FieldDoc, ...]:
    """One ``FieldDoc`` per field of ``spec``, the way ``coco explain`` prints them.

    The spec is read through ``msgspec.inspect.type_info``, so nothing here
    re-evaluates a plugin's annotations, and the rows are pure text: a struct
    member renders its class name, a literal its quoted values, a bound its
    operator form (``>= 1``), and a factory default its fresh value.
    """
    info = msgspec.inspect.type_info(spec)
    if not isinstance(info, msgspec.inspect.StructType):
        raise TypeError(f"{spec!r} is not a msgspec.Struct: there is no definition to render")
    return tuple(
        FieldDoc(
            name=field.name,
            type=_type_text(field.type),
            default=_default_text(field),
            constraints=_constraints_text(field.type),
        )
        for field in info.fields
    )


def _type_text(info: msgspec.inspect.Type) -> str:
    """The field's annotation as text: scalars keep the ``<int>`` spelling,
    composites spell their members bare (``list<str>``, ``str | CommandRule``)."""
    match info:
        case msgspec.inspect.IntType():
            return "<int>"
        case msgspec.inspect.FloatType():
            return "<float>"
        case msgspec.inspect.BoolType():
            return "<bool>"
        case msgspec.inspect.StrType():
            return "<str>"
        case _:
            return _member_text(info)


def _member_text(info: msgspec.inspect.Type) -> str:
    """A member type inside a composite: scalars render bare, so a union keeps
    ``str | CommandRule`` and a dict keeps ``dict<str, any>``.

    A struct member renders its class name -- msgspec spells an untagged
    struct union member ``object``, which tells the operator nothing.
    """
    match info:
        case msgspec.inspect.IntType():
            return "int"
        case msgspec.inspect.FloatType():
            return "float"
        case msgspec.inspect.BoolType():
            return "bool"
        case msgspec.inspect.StrType():
            return "str"
        case msgspec.inspect.LiteralType(values=values):
            return " | ".join(json.dumps(value) for value in values)
        case msgspec.inspect.StructType(cls=cls):
            return cls.__name__
        case msgspec.inspect.UnionType(types=types):
            return " | ".join(_member_text(member) for member in types)
        case msgspec.inspect.ListType(item_type=item):
            return f"list<{_member_text(item)}>"
        case msgspec.inspect.DictType(key_type=key, value_type=value):
            return f"dict<{_member_text(key)}, {_member_text(value)}>"
        case msgspec.inspect.AnyType():
            return "any"
        case msgspec.inspect.NoneType():
            return "null"
        case msgspec.inspect.Metadata(type=inner):
            return _member_text(inner)
        case _:
            return type(info).__name__


def _constraints_text(info: msgspec.inspect.Type) -> str:
    """The bounds as text: ``>= 1``, ``> 0``, ``length >= 3``; empty when none."""
    match info:
        case msgspec.inspect.Metadata(type=inner):
            return _constraints_text(inner)
        case msgspec.inspect.IntType() | msgspec.inspect.FloatType() as bounds:
            return ", ".join(
                f"{symbol} {bound}"
                for symbol, bound in (
                    (">=", bounds.ge),
                    (">", bounds.gt),
                    ("<=", bounds.le),
                    ("<", bounds.lt),
                )
                if bound is not None
            )
        case msgspec.inspect.StrType(min_length=min_length):
            return f"length >= {min_length}" if min_length is not None else ""
        case _:
            return ""


def _default_text(field: msgspec.inspect.Field) -> str:
    """The default as text: strings verbatim, everything else JSON. A factory
    default renders its fresh value; a field with no default at all renders
    ``<required>`` -- the field contract gives every section field a default,
    so this is only the graceful spelling should one go missing."""
    if field.default_factory is not msgspec.NODEFAULT:
        value = field.default_factory()
    elif field.default is not msgspec.NODEFAULT:
        value = field.default
    else:
        return "<required>"
    if isinstance(value, str):
        return value
    return json.dumps(msgspec.to_builtins(value))


def configs(entries: Iterable[Discovered], plugin_config: Mapping[str, Any]) -> dict[str, Any]:
    """Each listed plugin's section through its declared spec (raw when it declares none).

    Every failing plugin is named in one ``ConfigError``; msgspec's own field path
    rides the message (``... - at ``$.field````). A declared spec that is not a
    ``msgspec.Struct`` subclass is a ``ContractViolation`` naming the plugin: the
    plugin's declaration is broken, which no operator configuration can fix.
    """
    converted: dict[str, Any] = {}
    failures: list[str] = []
    for entry in entries:
        spec = getattr(entry.cls, "config_spec", None)
        raw = plugin_config.get(entry.key, {})
        if spec is None:
            converted[entry.key] = raw
            continue
        if not (isinstance(spec, type) and issubclass(spec, msgspec.Struct)):
            raise ContractViolation(
                f"plugin {entry.key!r} declares config_spec {spec!r}, "
                f"which is not a msgspec.Struct subclass"
            )
        try:
            converted[entry.key] = msgspec.convert(raw, spec, strict=False)
        except msgspec.ValidationError as exc:
            failures.append(f"plugin {entry.key!r} configuration failed validation: {exc}")
    if failures:
        raise ConfigError("; ".join(failures))
    return converted
