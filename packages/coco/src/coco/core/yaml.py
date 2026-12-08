"""The core's YAML file IO: the file checks around the contract's text reader."""

import contextlib
import os
import stat
import tempfile
from collections.abc import Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from coco.api.errors import ConfigError
from coco.api.yaml import YAMLTextError, dumps, loads


def read_yaml(path: Path | Traversable, *, what: str = "configuration") -> dict[str, Any]:
    """Read one YAML mapping, or ``{}`` if the file is not there.

    One reader for every file the core parses, so a malformed file is a
    configuration problem wherever it is found, reported the same way. An
    empty document is an empty mapping; a document that is not a mapping, or
    a non-string key anywhere inside it, is rejected.

    Parse errors never quote the offending line: a credential file's plaintext
    would otherwise land in a terminal or a log. The message keeps PyYAML's
    problem text and position only.
    """
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ConfigError(f"{path}: {what} is not valid UTF-8") from None
    try:
        data = loads(text)
    except YAMLTextError as exc:
        raise ConfigError(f"{path}: {what} is not valid YAML: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: {what} must be a mapping")
    try:
        _check_keys(data, path, what)
    except RecursionError:
        raise ConfigError(f"{path}: {what} contains a recursive alias") from None
    return data


def write_yaml(path: Path, table: Mapping[str, Any]) -> None:
    """Write one YAML mapping to ``path`` as UTF-8 text.

    Preserves nothing itself: whatever should survive the write must already
    sit in ``table`` -- callers read, merge, then hand over the whole file
    content. Insertion order is kept, so a rewrite does not reshuffle the file.

    The write goes through a sibling temp file and ``os.replace``: a crash
    mid-write leaves the previous file intact, and a reader never sees a
    truncated one. An existing file keeps its mode; a new one is 0600.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dumps(dict(table))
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


def _check_keys(value: Any, path: Path | Traversable, what: str) -> None:
    """Walk the whole document, turning a recursive alias into a config error.

    Non-string keys are refused at construction, so this only has to reach
    every container: an alias that contains itself recurses until Python's
    recursion limit, which is caught in ``read_yaml``.
    """
    if isinstance(value, dict):
        for item in value.values():
            _check_keys(item, path, what)
    elif isinstance(value, list):
        for item in value:
            _check_keys(item, path, what)
