"""The model catalogue: ``provider.*`` configuration as selectable models.

Provider configuration is app policy, not a provider's concern:

    provider:
      glm:
        type: openai
        secret: glm_api_key
        url: https://open.bigmodel.cn/api/paas/v4
        model:
          glm-5.3:
            id: glm-4.5
            params:
              max_tokens: 8192

``type`` names the ``Model`` implementation; ``secret`` names a credential,
not the key itself. A model's selection id is ``provider/model``; ``id`` is the
wire model id. :func:`choices` builds the fully resolved
:class:`coco.api.provider.ModelSpec`, so the drive hands a provider a call, not
a configuration name, and the provider never reads configuration.

The parser is deliberately strict: an unknown provider key is a typo, and a
model entry without an ``id`` could never be called.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coco.api.provider import CACHE_RESERVED_PARAMS, CachePolicy, FailureMode, FailureTier, ModelSpec
from coco.core.paths import config_file, project_config_file
from coco.core.yaml import read_yaml, write_yaml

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


class SelectionError(CatalogueError):
    """The selection is malformed or names no configured model.

    Distinct from a catalogue that cannot be parsed: a stale selection is
    cleared, while an unreadable catalogue must leave the remembered
    selection alone so fixing the configuration can bring it back.
    """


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


@dataclass(frozen=True, slots=True)
class ModelChoice:
    """One selectable model, resolved to the spec a provider call takes."""

    provider: str
    name: str
    type: str
    spec: ModelSpec
    meta: dict[str, Any]

    @property
    def selection(self) -> str:
        """The canonical selection id, ``provider/model``."""
        return f"{self.provider}/{self.name}"

    @property
    def label(self) -> str:
        """The menu row: provider, model name and wire id."""
        return f"{self.provider} / {self.name} ({self.spec.id})"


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


def choices(plugin_config: Mapping[str, Any]) -> tuple[ModelChoice, ...]:
    """Every configured model as a selectable choice, in configuration order."""
    return tuple(
        ModelChoice(
            provider=provider.name,
            name=model.name,
            type=provider.type,
            spec=ModelSpec(
                id=model.id,
                url=model.url if model.url is not None else provider.url,
                secret=model.secret if model.secret is not None else provider.secret,
                headers=dict(model.headers if model.headers is not None else provider.headers),
                timeout=model.timeout if model.timeout is not None else provider.timeout,
                extra_body=dict(model.extra_body if model.extra_body is not None else provider.extra_body),
                params=dict(model.params),
                failure_tiers=model.failure_tiers,
                cache=model.cache,
            ),
            meta=dict(model.meta),
        )
        for provider in providers(plugin_config)
        for model in provider.models
    )


def parse_params(text: str) -> dict[str, Any]:
    """Parse the model form's ``key=value,...`` text into request parameters.

    Values read as integers, floats and booleans; everything else stays a
    string. Empty entries and entries without a key are rejected: they are
    typos, not parameters. ``id`` is reserved for the model id field.
    """
    params: dict[str, Any] = {}
    if not text.strip():
        return params
    for segment in text.split(","):
        segment = segment.strip()
        if not segment:
            raise ValueError("params: empty entry")
        key, separator, value = segment.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"params: expected key=value, got {segment!r}")
        if key == "id":
            raise ValueError("params: 'id' is set by the model id field")
        if key in CACHE_RESERVED_PARAMS:
            raise ValueError(f"params: {key!r} is managed by the prompt-cache policy")
        params[key] = _parse_param_value(value.strip())
    return params


def _parse_param_value(value: str) -> Any:
    if value in ("true", "false"):
        return value == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else value


def _provider_entry(raw: Any, provider: str) -> Any:
    if not isinstance(raw, Mapping):
        return None
    section = raw.get(PROVIDER_SECTION)
    if not isinstance(section, Mapping):
        return None
    return section.get(provider)


def _model_entry(raw: Any, provider: str, name: str) -> dict[str, Any] | None:
    provider_table = _provider_entry(raw, provider)
    if not isinstance(provider_table, Mapping):
        return None
    models = provider_table.get(MODEL_TABLE)
    if not isinstance(models, Mapping):
        return None
    entry = models.get(name)
    return dict(entry) if isinstance(entry, Mapping) else None


def provider_layer(name: str, *, root: Path | None = None) -> str:
    """Which configuration layer owns ``name``: ``project`` or ``user``."""
    project_path = (
        project_config_file() if root is None else project_config_file(root)
    )
    try:
        raw = read_yaml(project_path, what="project configuration")
    except Exception:
        return "user"
    return "project" if _provider_entry(raw, name) is not None else "user"


def persist_model(
    provider: str,
    name: str,
    model_id: str,
    *,
    under: str | None,
    type_name: str = "",
    url: str = "",
    secret: str = "",
    params: Mapping[str, Any] | None = None,
    root: Path | None = None,
) -> str:
    """Write one provider/model entry into the configuration layer that owns it.

    ``under`` is the provider an add-model form adds under; ``None`` is the
    form adding a whole new provider. The layers merge one level deep, so the
    project layer's provider table replaces the user layer's whole table: the
    form writes wherever the provider already lives, and puts a new provider
    in the user file. Credentials are never written -- ``secret`` is only a
    credential's name.
    """
    project_path = (
        project_config_file() if root is None else project_config_file(root)
    )
    project_raw = read_yaml(project_path, what="project configuration")
    user_path = config_file()
    user_raw = read_yaml(user_path, what="configuration")
    if _provider_entry(project_raw, provider) is not None:
        path, raw = project_path, project_raw
    else:
        path, raw = user_path, user_raw
    section = raw.setdefault(PROVIDER_SECTION, {})
    if not isinstance(section, dict):
        raise ValueError("provider: not a table")
    if under is None:
        if (
            _provider_entry(project_raw, provider) is not None
            or _provider_entry(user_raw, provider) is not None
        ):
            raise ValueError(f"provider {provider!r} already exists")
        section[provider] = {
            "type": type_name,
            **({"url": url} if url else {}),
            **({"secret": secret} if secret else {}),
        }
    provider_table = section.get(provider)
    if not isinstance(provider_table, dict):
        raise ValueError(f"provider {provider!r} is no longer configured")
    models = provider_table.setdefault(MODEL_TABLE, {})
    if not isinstance(models, dict):
        raise ValueError(f"provider.{provider}.model: not a table")
    if name in models:
        raise ValueError(f"{provider}/{name} already exists")
    entry: dict[str, Any] = {"id": model_id}
    if params:
        entry["params"] = dict(params)
    models[name] = entry
    write_yaml(path, raw)
    return f"{provider}/{name}"


def set_effort(
    selection: str, level: str, *, root: Path | None = None
) -> str:
    """Write one model's ``reasoning_effort`` parameter; return the shown value.

    ``level`` names a provider-defined value; ``-`` removes the parameter.
    The write goes to whichever layer owns the model, the same choice the
    model form makes.
    """
    provider, _, name = selection.partition("/")
    if not provider or not name:
        raise ValueError(f"invalid selection {selection!r}; expected provider/model")
    project_path = (
        project_config_file() if root is None else project_config_file(root)
    )
    project_raw = read_yaml(project_path, what="project configuration")
    user_path = config_file()
    user_raw = read_yaml(user_path, what="configuration")
    if _model_entry(project_raw, provider, name) is not None:
        path, raw = project_path, project_raw
    else:
        path, raw = user_path, user_raw
    table = raw.get(PROVIDER_SECTION)
    if not isinstance(table, dict):
        raise ValueError(f"{selection} is not configured")
    provider_table = table.get(provider)
    if not isinstance(provider_table, dict):
        raise ValueError(f"{selection} is not configured")
    models = provider_table.get(MODEL_TABLE)
    if not isinstance(models, dict):
        raise ValueError(f"{selection} is not configured")
    entry = models.get(name)
    if not isinstance(entry, dict):
        raise ValueError(f"{selection} is not configured")
    params = entry.get("params")
    if not isinstance(params, dict):
        params = {}
    if level == "-":
        params.pop("reasoning_effort", None)
        shown = "unset"
    else:
        params["reasoning_effort"] = level
        shown = level
    if params:
        entry["params"] = params
    else:
        entry.pop("params", None)
    write_yaml(path, raw)
    return shown


def resolve(plugin_config: Mapping[str, Any], selection: str) -> ModelChoice:
    """The choice named by ``provider/model``; a loud error when it is absent."""
    provider, separator, model = selection.partition("/")
    if not separator or not provider or not model:
        raise SelectionError(f"selection must be provider/model: {selection!r}")
    available = choices(plugin_config)
    for choice in available:
        if choice.provider == provider and choice.name == model:
            return choice
    known = ", ".join(choice.selection for choice in available) or "none"
    raise SelectionError(f"unknown model {selection!r}; configured: {known}")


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
