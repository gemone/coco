"""Declared configuration sections: each plugin's table through its declared spec.

The one conversion path a declared section has. It runs at the end of
``resolve.solve`` -- structural errors keep precedence -- and again in
``RealContext`` at construction and on reload, so ``ctx.config(Spec)`` hands
back an instance the core already converted and froze, and no plugin converts
its own section. A plugin that declares no ``config_spec`` gets its raw table
verbatim: the third-party adoption path.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import msgspec
from coco.api.errors import ConfigError, ContractViolation
from coco.core.discovery import Discovered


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
