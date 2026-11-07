"""Layered configuration.

Layers stack low to high: global, then project. A key present in both layers
merges one level deep when both values are mappings, and any other collision
takes the later layer's value.
"""

from typing import Any

import msgspec
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.core import paths
from coco.core.yaml import read_yaml

#: Sections the core owns: the fields of ``AppConfig`` except the plugin
#: namespace itself. Derived rather than retyped, so adding a core section to the
#: contract cannot silently demote it to plugin passthrough.
CORE_SECTIONS = tuple(f for f in AppConfig.__struct_fields__ if f != "plugin_config")


def _merge(low: dict[str, Any], high: dict[str, Any]) -> dict[str, Any]:
    out = dict(low)
    for key, value in high.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def load() -> AppConfig:
    """Stack the layers, then validate once so every error surfaces together.

    Unknown top-level sections are collected into ``plugin_config`` rather than
    rejected: the core has no business knowing a plugin's fields. Unknown keys
    *inside* a known section are still rejected, which is where typos show up.
    """
    merged: dict[str, Any] = {}
    # Low to high: the user's config, then the project's. Resolved per call, not
    # at import, so a test or container can still set COCO_CONFIG_HOME.
    for layer in (paths.config_file(), paths.project_config_file()):
        merged = _merge(merged, read_yaml(layer))

    known = {k: v for k, v in merged.items() if k in CORE_SECTIONS}
    known["plugin_config"] = {k: v for k, v in merged.items() if k not in CORE_SECTIONS}

    try:
        return msgspec.convert(known, AppConfig, strict=False)
    except msgspec.ValidationError as exc:
        raise ConfigError(
            f"configuration failed validation ({paths.config_file()}, "
            f"{paths.project_config_file()}): {exc}"
        ) from exc
