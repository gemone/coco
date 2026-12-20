"""GUI keyboard actions: defaults, chord parsing and keymap overrides."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coco.agent.uiconfig import ACTION_NAMES, key_overrides, resolve_keys

#: The GUI's default chords, keyed by the shared action vocabulary.
GUI_DEFAULTS: dict[str, tuple[str, ...]] = {
    "submit_prompt": ("enter",),
    "prompt_newline": ("shift+enter",),
    "cancel_turn": ("escape",),
    "approve": ("y",),
    "refuse": ("n",),
    "always": ("a",),
    "quit": (),
    "history_prev": ("ctrl+p",),
    "history_next": ("alt+n",),
    "detail_up": ("alt+up",),
    "detail_down": ("alt+down",),
    "toggle_detail": ("ctrl+t",),
    "open_detail": ("ctrl+o",),
    "open_usage": ("ctrl+u",),
    "open_changes": ("ctrl+g",),
    "paste_image": ("ctrl+v",),
    # Session workbench defaults.
    "command_palette": ("ctrl+k",),
    "new_session": ("ctrl+n",),
    "new_project": ("ctrl+shift+n",),
    "focus_center": ("ctrl+1",),
    "focus_right": ("ctrl+2",),
    "focus_input": ("ctrl+3",),
    "next_decision": ("ctrl+shift+a",),
    "focus_cycle": ("f6",),
    "toggle_sidebar": ("ctrl+b",),
    "toggle_inspector": ("ctrl+g",),
    # Workspace pane and tab shortcuts.
    "close_tab": ("ctrl+w",),
    "next_tab": ("ctrl+tab",),
    "prev_tab": ("ctrl+shift+tab",),
    "focus_pane_next": ("ctrl+alt+right",),
    "focus_pane_prev": ("ctrl+alt+left",),
    "split_toggle": ("ctrl+shift+s",),
}

_CHORD = re.compile(r"^(?:(?:ctrl|alt|shift)\+)*[a-z0-9]+$")
_ARROWS = {
    "arrow up": "up",
    "arrow down": "down",
    "arrow left": "left",
    "arrow right": "right",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
}


def playable(chord: str) -> bool:
    """Whether a chord can be represented by the GUI key event model."""
    return bool(_CHORD.match(chord.strip().lower()))


def load(path: Path | None = None) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """The GUI's effective action map and any problems.

    The shared root and ``fronts.gui`` overrides are layered over the GUI
    defaults; terminal-only chords that the GUI cannot map are reported and
    the action keeps its default.
    """
    overrides, problems = key_overrides("gui", path)
    found = list(problems)
    kept: dict[str, tuple[str, ...]] = {}
    for action, chords in overrides.items():
        if action not in ACTION_NAMES:
            continue
        good = tuple(chord.strip().lower() for chord in chords if playable(chord))
        if not good:
            found.append(f"keymap: {action} has no GUI-compatible chord: {list(chords)}")
            continue
        kept[action] = good
    return resolve_keys(GUI_DEFAULTS, kept), tuple(found)


def chord_from_event(key: str, *, ctrl: bool = False, alt: bool = False, shift: bool = False) -> str:
    """Normalize a Flet keyboard event to the chord spelling used in keymaps."""
    name = key.strip().lower()
    name = _ARROWS.get(name, name)
    parts: list[str] = []
    if ctrl:
        parts.append("ctrl")
    if alt:
        parts.append("alt")
    if shift:
        parts.append("shift")
    parts.append(name)
    return "+".join(parts)


def action_for(chords: Mapping[str, Sequence[str]], pressed: str) -> str | None:
    """The first action bound to a normalized chord, or None."""
    for action, action_chords in chords.items():
        if pressed in action_chords:
            return action
    return None


def key_hints(chords: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """The first chord per action, used for button key hints and tooltips."""
    return {action: values[0] for action, values in chords.items() if values}


def default_action(event_key: str, *, ctrl: bool = False, alt: bool = False, shift: bool = False) -> str | None:
    """The action a key event maps to under the built-in defaults."""
    return action_for(GUI_DEFAULTS, chord_from_event(event_key, ctrl=ctrl, alt=alt, shift=shift))


__all__ = [
    "GUI_DEFAULTS",
    "action_for",
    "chord_from_event",
    "default_action",
    "key_hints",
    "load",
    "playable",
]
