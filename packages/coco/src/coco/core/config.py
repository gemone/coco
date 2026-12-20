"""Layered configuration.

Each file may import further files through a top-level ``import:`` list: the
imported documents merge first (later entries overriding earlier ones), then
the importing file's own keys override all of them. Layers stack low to high:
global, then project. A key present in both layers merges one level deep when
both values are mappings, and any other collision takes the later layer's value.
"""

from collections.abc import Mapping
from pathlib import Path, PurePath, PureWindowsPath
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

#: The characters that make an import entry a pattern rather than a path.
_GLOB_MARKS = ("*", "?", "[")


def merge_tables(low: Mapping[str, Any], high: Mapping[str, Any]) -> dict[str, Any]:
    """One level of merge: a key both tables carry merges when both values are
    mappings, and any other collision takes ``high``. The one merge every
    layering in coco uses -- files, imports, and the plugin tables below."""
    out = dict(low)
    for key, value in high.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def plugin_tables(config: AppConfig, carried: Mapping[str, Any], profile: str) -> dict[str, Any]:
    """The plugin tables one assembly reads, merged low to high: the sections
    the profile file carries, the global sections, then the ``profiles.<name>``
    overrides -- each through the same one-level merge, so a higher layer wins
    a key and leaves the rest of a table alone.

    The one place the chain is computed. ``plan_for`` builds the plan's tables
    from here and a context's ``reload`` rebuilds them the same way, so neither
    can layer them differently from the other.
    """
    return merge_tables(merge_tables(carried, config.plugin_config), config.profiles.get(profile, {}))


def _has_anchor(entry: str) -> bool:
    """Whether an import entry carries an anchor in either platform's spelling:
    a POSIX root, a Windows drive (``C:\\...`` or drive-relative ``C:foo``), a
    UNC share, or a leading backslash. ``PureWindowsPath`` reads all of them
    whatever host this runs on, so a config written on Windows is refused on
    Linux too."""
    return bool(PureWindowsPath(entry).anchor) or PurePath(entry).is_absolute()


def _imported(path: Path, entries: list[str]) -> list[Path]:
    """The files one ``import:`` list names, each relative to ``path``'s directory.

    A pattern entry expands to its matches in sorted order -- an empty list when
    nothing matches -- so the order is the file names', never the directory's.
    A plain entry must name an existing file; a missing one is the operator's
    typo and is refused here rather than read as an empty document. An absolute
    entry is refused in both forms: it would escape the layer's directory, and
    a plain one would silently work where a pattern cannot.
    """
    found: list[Path] = []
    for entry in entries:
        if _has_anchor(entry):
            raise ConfigError(f"{path}: import must be relative to the importing file: {entry}")
        if any(mark in entry for mark in _GLOB_MARKS):
            try:
                matches = path.parent.glob(entry)
                found.extend(sorted(p for p in matches if p.is_file()))
            except NotImplementedError as exc:
                raise ConfigError(f"{path}: unsupported import pattern: {entry}: {exc}") from exc
            continue
        target = path.parent / entry
        if not target.is_file():
            raise ConfigError(f"{path}: imported path does not exist: {entry}")
        found.append(target)
    return found


def _document(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    """One file as a merged layer: its imports' documents, then its own keys.

    Imports are followed depth-first; each imported file is read with the same
    guards and its own ``import:`` resolved relative to *that* file. ``stack``
    is the chain of files being read, so a file that imports its own ancestor
    is a cycle. The ``import`` key is consumed here and never reaches the
    merged result -- it is the reader's instruction, not a section.
    """
    resolved = path.resolve()
    if resolved in stack:
        chain = (*stack[stack.index(resolved) :], resolved)
        raise ConfigError("import cycle: " + " -> ".join(str(p) for p in chain))
    document = read_yaml(path)
    entries = document.pop("import", [])
    if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
        raise ConfigError(f"{path}: import must be a list of strings")
    merged: dict[str, Any] = {}
    for target in _imported(path, entries):
        merged = merge_tables(merged, _document(target, (*stack, resolved)))
    return merge_tables(merged, document)


def load(root: Path | None = None) -> AppConfig:
    """Stack the layers, then validate once so every error surfaces together.

    ``root`` selects the project layer's working tree; ``None`` keeps the
    process cwd for every existing caller.  Unknown top-level sections are
    collected into ``plugin_config`` rather than rejected: the core has no
    business knowing a plugin's fields.  Unknown keys *inside* a known section
    are still rejected, which is where typos show up.
    """
    merged: dict[str, Any] = {}
    project = paths.project_config_file(root)
    # Low to high: the user's config, then the project's. Resolved per call, not
    # at import, so a test or container can still set COCO_CONFIG_HOME.
    for layer in (paths.config_file(), project):
        merged = merge_tables(merged, _document(layer, ()))

    known = {k: v for k, v in merged.items() if k in CORE_SECTIONS}
    known["plugin_config"] = {k: v for k, v in merged.items() if k not in CORE_SECTIONS}

    try:
        return msgspec.convert(known, AppConfig, strict=False)
    except msgspec.ValidationError as exc:
        raise ConfigError(
            f"configuration failed validation ({paths.config_file()}, "
            f"{project}): {exc}"
        ) from exc
