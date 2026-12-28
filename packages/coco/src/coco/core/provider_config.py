"""The ``provider`` configuration section: validation and its parsed shape.

The core keeps the section verbatim in ``plugin_config``. This module reads it
strictly: an unknown provider or model key is a typo, and a model entry without
an ``id`` could never be called. The model catalogue that turns these providers
into selectable ``provider/model`` choices lives in ``coco.agent.catalogue``,
which imports this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from coco.api.provider import CACHE_RESERVED_PARAMS, CachePolicy, FailureMode, FailureTier

#: The top-level config section. The core keeps it verbatim in ``plugin_config``.
PROVIDER_SECTION = "provider"

#: The per-provider table holding its models, keyed by model name.
MODEL_TABLE = "model"

#: The keys a provider table may carry; everything else is a typo.
_PROVIDER_KEYS = frozenset(
    {"type", "url", "secret", "headers", "timeout", "extra_body", MODEL_TABLE}
)

#: The keys a model entry may carry: its wire id, per-model endpoint overrides,
#: request params, free-form metadata, fault-injection tiers and prompt-cache
#: policy. Request params never mix with metadata; an endpoint key present here
#: replaces the provider-level value, and an absent one inherits it.
_MODEL_KEYS = frozenset(
    {
        "id",
        "url",
        "secret",
        "headers",
        "timeout",
        "extra_body",
        "params",
        "meta",
        "failure_tiers",
        "cache",
    }
)

#: The keys one ``failure_tiers`` entry may carry.
_FAILURE_KEYS = frozenset({"mode", "after", "every", "count", "status", "seconds"})

#: The keys a model's prompt-cache policy table may carry.
_CACHE_KEYS = frozenset({"enabled", "ttl", "retention", "key"})

#: Accepted cache lifetimes and retention modes for the wire adapters.
_CACHE_TTLS = frozenset({"", "5m", "1h"})
_CACHE_RETENTIONS = frozenset({"", "in_memory", "24h"})


class CatalogueError(ValueError):
    """The provider configuration cannot be read as a model catalogue."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One configured model: its wire id, overrides, params and metadata.

    An override left as ``None`` inherits the provider-level value; a set one
    replaces it. ``failure_tiers`` declares automatic faults for this model.
    """

    name: str
    id: str
    params: dict[str, Any]
    meta: dict[str, Any]
    url: str | None = None
    secret: str | None = None
    headers: dict[str, str] | None = None
    timeout: float | None = None
    extra_body: dict[str, Any] | None = None
    failure_tiers: tuple[FailureTier, ...] = ()
    cache: CachePolicy | None = None


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    """One configured provider: the interface it uses and its models."""

    name: str
    type: str
    url: str
    secret: str
    headers: dict[str, str]
    timeout: float | None
    extra_body: dict[str, Any]
    models: tuple[ModelInfo, ...]


def providers(plugin_config: Mapping[str, Any]) -> tuple[ProviderInfo, ...]:
    """Every configured provider, in configuration order.

    A provider with no models is kept: the menu offers it an add-model row.
    """
    section = plugin_config.get(PROVIDER_SECTION, {})
    if not isinstance(section, Mapping):
        raise CatalogueError(f"{PROVIDER_SECTION}: must be a table")
    found: list[ProviderInfo] = []
    for name, raw in section.items():
        path = f"{PROVIDER_SECTION}.{name}"
        _check_name(name, path)
        if not isinstance(raw, Mapping):
            raise CatalogueError(f"{path}: must be a table")
        unknown = sorted(set(raw) - _PROVIDER_KEYS)
        if unknown:
            raise CatalogueError(f"{path}: unknown keys: {', '.join(unknown)}")
        found.append(
            ProviderInfo(
                name=str(name),
                type=_str(raw, "type", path, required=True),
                url=_str(raw, "url", path),
                secret=_str(raw, "secret", path),
                headers=_headers(raw.get("headers"), path),
                timeout=_timeout(raw.get("timeout"), path),
                extra_body=_table(raw.get("extra_body"), f"{path}.extra_body"),
                models=_models(raw.get(MODEL_TABLE), path),
            )
        )
    return tuple(found)


def _models(raw: Any, path: str) -> tuple[ModelInfo, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise CatalogueError(f"{path}.{MODEL_TABLE}: must be a table")
    found: list[ModelInfo] = []
    for name, entry in raw.items():
        model_path = f'{path}.{MODEL_TABLE}."{name}"'
        _check_name(name, model_path)
        if not isinstance(entry, Mapping):
            raise CatalogueError(f"{model_path}: must be a table")
        unknown = sorted(set(entry) - _MODEL_KEYS)
        if unknown:
            raise CatalogueError(f"{model_path}: unknown keys: {', '.join(unknown)}")
        params = _table(entry.get("params"), f"{model_path}.params")
        reserved = sorted(CACHE_RESERVED_PARAMS.intersection(params))
        if reserved:
            raise CatalogueError(
                f"{model_path}.params: reserved cache keys: {', '.join(reserved)}"
            )
        found.append(
            ModelInfo(
                name=str(name),
                id=_str(entry, "id", model_path, required=True),
                params=params,
                meta=_table(entry.get("meta"), f"{model_path}.meta"),
                url=_override_str(entry, "url", model_path),
                secret=_override_str(entry, "secret", model_path),
                headers=_override_headers(entry.get("headers"), model_path),
                timeout=_override_timeout(entry.get("timeout"), model_path),
                extra_body=_override_table(entry.get("extra_body"), f"{model_path}.extra_body"),
                failure_tiers=_failure_tiers(entry.get("failure_tiers"), f"{model_path}.failure_tiers"),
                cache=_cache_policy(entry.get("cache"), f"{model_path}.cache"),
            )
        )
    return tuple(found)


def _cache_policy(raw: Any, path: str) -> CachePolicy | None:
    """Parse one model's prompt-cache policy; absent means off."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise CatalogueError(f"{path}: must be a table")
    unknown = sorted(set(raw) - _CACHE_KEYS)
    if unknown:
        raise CatalogueError(f"{path}: unknown keys: {', '.join(unknown)}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise CatalogueError(f"{path}.enabled: must be a boolean")
    ttl = _cache_choice(raw, "ttl", path, _CACHE_TTLS, "5m, 1h")
    retention = _cache_choice(raw, "retention", path, _CACHE_RETENTIONS, "in_memory, 24h")
    key = raw.get("key", "")
    if not isinstance(key, str):
        raise CatalogueError(f"{path}.key: must be a string")
    return CachePolicy(enabled=enabled, ttl=ttl, retention=retention, key=key)


def _cache_choice(
    raw: Mapping[str, Any], field: str, path: str, allowed: frozenset[str], names: str
) -> str:
    value = raw.get(field, "")
    if not isinstance(value, str):
        raise CatalogueError(f"{path}.{field}: must be a string")
    if value not in allowed:
        raise CatalogueError(f"{path}.{field}: must be one of {names}")
    return value


def _override_str(entry: Mapping[str, Any], key: str, path: str) -> str | None:
    """A model-level string override; ``None`` inherits the provider value."""
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CatalogueError(f"{path}.{key}: must be a string")
    return value


def _override_headers(raw: Any, path: str) -> dict[str, str] | None:
    if raw is None:
        return None
    return _headers(raw, path)


def _override_timeout(raw: Any, path: str) -> float | None:
    if raw is None:
        return None
    return _timeout(raw, path)


def _override_table(raw: Any, path: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    return _table(raw, path)


def _failure_tiers(raw: Any, path: str) -> tuple[FailureTier, ...]:
    """Parse the model's fault-injection tiers; absent means none."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise CatalogueError(f"{path}: must be a list")
    tiers: list[FailureTier] = []
    for index, item in enumerate(raw):
        where = f"{path}[{index}]"
        if not isinstance(item, Mapping):
            raise CatalogueError(f"{where}: must be a table")
        unknown = sorted(set(item) - _FAILURE_KEYS)
        if unknown:
            raise CatalogueError(f"{where}: unknown keys: {', '.join(unknown)}")
        mode = item.get("mode")
        if not isinstance(mode, str):
            raise CatalogueError(f"{where}.mode: must be a string")
        try:
            parsed = FailureMode(mode)
        except ValueError:
            modes = ", ".join(member.value for member in FailureMode)
            raise CatalogueError(f"{where}.mode: must be one of {modes}") from None
        status = _integer(item, "status", where, default=0, minimum=0)
        if status and not 100 <= status <= 599:
            raise CatalogueError(f"{where}.status: must be an HTTP status between 100 and 599")
        tiers.append(
            FailureTier(
                mode=parsed,
                after=_integer(item, "after", where, default=0, minimum=0),
                every=_integer(item, "every", where, default=1, minimum=1),
                count=_integer(item, "count", where, default=1, minimum=0),
                status=status,
                seconds=_seconds(item, where),
            )
        )
    return tuple(tiers)


def _integer(entry: Mapping[str, Any], key: str, path: str, *, default: int, minimum: int) -> int:
    value = entry.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CatalogueError(f"{path}.{key}: must be an integer")
    if value < minimum:
        raise CatalogueError(f"{path}.{key}: must be >= {minimum}")
    return value


def _seconds(entry: Mapping[str, Any], path: str) -> float:
    value = entry.get("seconds", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogueError(f"{path}.seconds: must be a number")
    result = float(value)
    if result < 0:
        raise CatalogueError(f"{path}.seconds: must be >= 0")
    return result


def _check_name(name: Any, path: str) -> None:
    if not isinstance(name, str) or not name:
        raise CatalogueError(f"{path}: name must be a non-empty string")
    if "/" in name:
        raise CatalogueError(f"{path}: names may not contain '/'")


def _str(raw: Mapping[str, Any], key: str, path: str, *, required: bool = False) -> str:
    value = raw.get(key)
    if value is None:
        if required:
            raise CatalogueError(f"{path}: {key} is required")
        return ""
    if not isinstance(value, str):
        raise CatalogueError(f"{path}.{key}: must be a string")
    if required and not value:
        raise CatalogueError(f"{path}: {key} is required")
    return value


def _headers(raw: Any, path: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise CatalogueError(f"{path}.headers: must be a table")
    headers: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            raise CatalogueError(f"{path}.headers.{key}: must be a string")
        headers[str(key)] = value
    return headers


def _timeout(raw: Any, path: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise CatalogueError(f"{path}.timeout: must be a number")
    return float(raw)


def _table(raw: Any, path: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise CatalogueError(f"{path}: must be a table")
    return dict(raw)
