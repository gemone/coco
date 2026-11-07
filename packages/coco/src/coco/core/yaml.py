"""One place for the core's own YAML reading and writing."""

import contextlib
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import yaml
from coco.api.errors import ConfigError


class _Loader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 scalar rules and duplicate-key rejection.

    PyYAML's SafeLoader follows YAML 1.1: ``yes``/``no``/``on``/``off`` are
    booleans, ``0123`` is octal, ``12:34`` is sexagesimal and dates become
    date objects. Configuration and credentials need their written text:
    a secret ``yes`` must stay the string ``yes``. The implicit resolvers are
    rebuilt for the YAML 1.2 core forms; everything that does not resolve is a
    string.
    """


class _Dumper(yaml.SafeDumper):
    """The writer's counterpart: quotes exactly what ``_Loader`` would re-type."""


#: The YAML 1.1 tags replaced with the 1.2 core forms. Timestamps are dropped
#: outright: a date in a configuration file is text, not a ``date`` object.
_REPLACED_TAGS = frozenset(
    {
        "tag:yaml.org,2002:bool",
        "tag:yaml.org,2002:int",
        "tag:yaml.org,2002:float",
        "tag:yaml.org,2002:timestamp",
    }
)


def _install_yaml12_resolvers(cls: type[yaml.resolver.Resolver]) -> None:
    """Give a loader or a dumper the same scalar rules.

    Both directions must agree. PyYAML's dumper decides what to quote with the
    YAML 1.1 resolver table; left alone, it writes the string ``1e3`` unquoted
    because 1.1 calls that a string, while the loader here reads it as a float
    -- so a written value would change type on the way back. One table on both
    sides makes quoting and parsing symmetric.
    """
    cls.yaml_implicit_resolvers = {
        character: [
            (tag, regexp) for tag, regexp in resolvers if tag not in _REPLACED_TAGS
        ]
        for character, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    cls.add_implicit_resolver(
        "tag:yaml.org,2002:bool",
        re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
        list("tTfF"),
    )
    cls.add_implicit_resolver(
        "tag:yaml.org,2002:int",
        re.compile(r"^(?:[-+]?(?:0|[1-9][0-9_]*)|0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+)$"),
        list("-+0123456789"),
    )
    cls.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            r"^[-+]?(?:"
            r"[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?"
            r"|\.[0-9]+(?:[eE][-+]?[0-9]+)?"
            r"|[0-9][0-9_]*[eE][-+]?[0-9]+"
            r"|\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)"
            r")$"
        ),
        list("-+0123456789."),
    )


_install_yaml12_resolvers(_Loader)
_install_yaml12_resolvers(_Dumper)


def _construct_mapping(loader: _Loader, node: Any, deep: bool = False) -> dict[Any, Any]:
    """Build one mapping, refusing a key the document already set."""
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        # Reject a non-string key here, before it is used as a dict key: an
        # unhashable key such as a list would otherwise raise TypeError out of
        # the loader instead of a configuration error.
        if not isinstance(key, str):
            raise yaml.constructor.ConstructorError(
                None, None, f"non-string key {key!r}", key_node.start_mark
            )
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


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
        data = yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or "invalid YAML"
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"{path}: {what} is not valid YAML: {problem}{where}") from None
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
    data = yaml.dump(
        dict(table),
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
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
