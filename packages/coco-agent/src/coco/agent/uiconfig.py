"""Shared UI configuration and front capabilities.

Both the TUI and the Flet GUI load the same status layout and action
vocabulary; each front layers its own ``fronts.<id>`` keymap overrides and
front-specific settings on top. This module keeps the shared loaders and the
enumerations of what a front may configure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from typing import Any

from coco.agent import keymap, state, statusbar
from coco.api.errors import CocoError
from coco.api.ui import UiCapabilities
from coco.core.paths import gui_file
from coco.core.yaml import read_yaml

#: The configurable actions, in the order they appear in the front's keymap
#: table. Both fronts reference these names from projected action keys and gesture
#: handlers.
ACTION_NAMES: tuple[str, ...] = tuple(entry.action for entry in keymap.DEFAULTS)

#: The status-bar segment names shared by every front.
STATUS_SEGMENTS: tuple[str, ...] = statusbar.SEGMENTS


def status_layout(path: Path | None = None) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The shared status-bar layout and any problems reading it."""
    return statusbar.read(path)


def key_overrides(
    front: str, path: Path | None = None
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """The keymap overrides for one front: shared root followed by its
    ``fronts.<id>`` block. The front applies its own built-in defaults."""
    return keymap.read_actions(path, front=front)


def gui_config_path() -> Path:
    """Where the GUI's own settings live."""
    return gui_file()


def read_gui_file(path: Path | None = None) -> tuple[Any, tuple[str, ...]]:
    """The raw ``gui.yaml`` table and any read problem; a missing file is an
    empty table with no problem."""
    target = path or gui_file()
    try:
        raw = read_yaml(target, what="gui")
    except (CocoError, OSError) as exc:
        return {}, (f"cannot read {target}: {exc}",)
    return raw, ()


def read_gui_preferences() -> dict[str, Any]:
    """Runtime GUI preferences persisted in ``state.yaml``."""
    return state.read_gui()


def write_gui_preferences(values: dict[str, Any]) -> None:
    """Persist runtime GUI preferences without touching the chat section."""
    state.write_gui(values)


def resolve_keys(
    defaults: Mapping[str, Sequence[str]],
    overrides: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    """Each action's chords after shared/front overrides replace the default."""
    merged: dict[str, tuple[str, ...]] = {
        name: tuple(keys) for name, keys in defaults.items()
    }
    merged.update({name: tuple(keys) for name, keys in overrides.items()})
    return merged


__all__ = [
    "ACTION_NAMES",
    "STATUS_SEGMENTS",
    "UiCapabilities",
    "gui_config_path",
    "key_overrides",
    "read_gui_file",
    "read_gui_preferences",
    "resolve_keys",
    "status_layout",
    "write_gui_preferences",
]
