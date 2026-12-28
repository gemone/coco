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
model entry without an ``id`` could never be called. The provider section itself
is validated in :mod:`coco.core.provider_config`; its parsed shapes are
re-exported here so the catalogue stays the one agent-side entry point.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coco.api.provider import CACHE_RESERVED_PARAMS, ModelSpec
from coco.core.paths import config_file, project_config_file
from coco.core.provider_config import (
    MODEL_TABLE,
    PROVIDER_SECTION,
    CatalogueError,
    ModelInfo,
    ProviderInfo,
    providers,
)
from coco.core.yaml import read_yaml, write_yaml


class SelectionError(CatalogueError):
    """The selection is malformed or names no configured model.

    Distinct from a catalogue that cannot be parsed: a stale selection is
    cleared, while an unreadable catalogue must leave the remembered
    selection alone so fixing the configuration can bring it back.
    """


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
