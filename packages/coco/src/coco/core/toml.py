"""One place for the core's own TOML reading and writing."""

import contextlib
import os
import stat
import tempfile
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


def write_toml(path: Path, table: Mapping[str, Any]) -> None:
    """Write one TOML table to ``path`` as UTF-8 text.

    Preserves nothing itself: whatever should survive the write must already
    sit in ``table`` -- callers read, merge, then hand over the whole file
    content. Nested tables land as ``[dotted.sections]``.

    The write goes through a sibling temp file and ``os.replace``: a crash
    mid-write leaves the previous file intact, and a reader never sees a
    truncated one. An existing file keeps its mode; a new one is 0600.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = msgspec.toml.encode(dict(table)).decode()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
        if path.exists():
            Path(tmp).chmod(stat.S_IMODE(path.stat().st_mode))
        Path(tmp).replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise
