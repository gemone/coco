"""Small shared helpers for the core's own file reading and writing."""

from collections.abc import Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import msgspec
from coco.api.errors import ConfigError


def read_toml(path: Path | Traversable, *, what: str = "configuration") -> dict[str, Any]:
    """Read one TOML table, or ``{}`` if the file is not there.

    One reader for every file the core parses, so a malformed file is a
    configuration problem wherever it is found, reported the same way. A
    schemaless TOML decode always yields a table -- a bare value is a syntax
    error -- so no shape check follows.
    """
    if not path.is_file():
        return {}
    try:
        return msgspec.toml.decode(path.read_bytes())
    except msgspec.DecodeError as exc:
        raise ConfigError(f"{path}: {what} is not valid TOML: {exc}") from exc


def dump_strings(table: Mapping[str, str]) -> str:
    """Render a flat string table as TOML (msgspec's encoder, verified against
    the hand-written form it replaced)."""
    return msgspec.toml.encode(dict(table)).decode()
