"""Shared UI configuration and front capabilities.

The terminal front loads the status layout and action vocabulary; a front
layers its own ``fronts.<id>`` keymap overrides on top. This module keeps the
shared loaders and the enumerations of what a front may configure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from coco.agent import keymap, statusbar

#: The configurable actions, in the order they appear in the front's keymap
#: table. Fronts reference these names from projected action keys and gesture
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
    "key_overrides",
    "resolve_keys",
    "status_layout",
]
