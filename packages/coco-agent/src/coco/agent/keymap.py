"""The terminal front's keymap: defaults, and ``keymap.yaml`` overrides.

The bindings live in one table so a user can rebind the front without a code
change. The file is the agent's own, beside the configuration: absent means
the defaults, and a malformed entry is reported and ignored rather than keeping
the app from starting. Only actions are overridable -- each maps to one key or
a list of keys, replacing the default chords for that action.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coco.api.errors import CocoError
from coco.core.paths import keymap_file
from coco.core.yaml import read_yaml
lazy from textual.binding import Binding, BindingType


@dataclass(frozen=True)
class Action:
    """One bindable action and its defaults."""

    action: str
    keys: tuple[str, ...]
    description: str = ""
    priority: bool = False
    show: bool = False


#: The default table, in binding order. A ``keymap.yaml`` entry names one of
#: these actions and replaces its chords.
#:
#: The priority lane matters: while the prompt is focused, a key the editor or
#: screen also handles (ctrl+c for copy, arrows for cursor movement, tab for
#: focus traversal) would otherwise reach the focused widget first.
#: ``prompt_newline`` carries three chords because terminals differ: kitty
#: sends shift+enter distinctly, legacy terminals send ctrl+j as the LF key,
#: and alt+enter is the portable third.
#:
#: ``quit`` ships with no chord: leaving is the second ctrl+c, and a one-key
#: exit beside it would fire on muscle memory. A ``keymap.yaml`` entry can
#: still bind it.
DEFAULTS: tuple[Action, ...] = (
    Action("swallow_tab", ("tab",), priority=True),
    Action("command_down", ("down",), priority=True),
    Action("command_up", ("up",), priority=True),
    Action("close_commands", ("escape",)),
    Action("submit_prompt", ("enter",), "send", priority=True, show=True),
    Action("prompt_newline", ("shift+enter", "ctrl+j", "alt+enter"), "newline", priority=True, show=True),
    Action("cancel_turn", ("ctrl+c",), "cancel", priority=True, show=True),
    Action("approve", ("y",), "allow", priority=True, show=False),
    Action("refuse", ("n",), "deny", priority=True, show=False),
    Action("refuse_note", ("N",), "deny with note", priority=True, show=False),
    Action("always", ("a",), "always allow", priority=True, show=False),
    Action("quit", (), "quit", priority=True, show=True),
    Action("history_prev", ("ctrl+p",), "prev", priority=True, show=True),
    Action("history_next", ("ctrl+n",), "next", priority=True, show=True),
    Action("detail_up", ("alt+up",), "older", priority=True, show=True),
    Action("detail_down", ("alt+down",), "newer", priority=True, show=True),
    Action("toggle_detail", ("ctrl+t",), "expand", priority=True, show=True),
    Action("open_detail", ("ctrl+o",), "view", priority=True, show=True),
    Action("open_usage", ("ctrl+u",), "usage", priority=True, show=True),
    Action("open_changes", ("ctrl+g",), "changes", priority=True, show=True),
    Action("paste_image", ("alt+v",), "image", priority=True, show=True),
    Action("stop_task", ("ctrl+x",), "stop", priority=True, show=True),
    Action("close_tab", ()),
    Action("next_tab", ()),
    Action("prev_tab", ()),
    Action("focus_pane_next", ()),
    Action("focus_pane_prev", ()),
    Action("split_toggle", ()),
)

_ACTIONS = {entry.action: entry for entry in DEFAULTS}


def bindings(overrides: Mapping[str, str | Sequence[str]] | None = None) -> list[BindingType]:
    """The binding list, with each overridden action's chords replaced.

    An override is a lone key or a sequence of them; a lone string is one
    chord, never its letters.
    """
    chosen = overrides or {}
    return [
        Binding(
            key,
            entry.action,
            entry.description,
            show=entry.show,
            priority=entry.priority,
        )
        for entry in DEFAULTS
        for key in _chords(chosen.get(entry.action, entry.keys))
    ]


def default_bindings() -> list[BindingType]:
    """The shipped bindings, with no file read."""
    return bindings()


def read(
    path: Path | None = None, *, front: str = "tui"
) -> tuple[list[BindingType], tuple[str, ...]]:
    """The TUI bindings and the problems found in ``keymap.yaml``.

    A missing file is the defaults. An unreadable or malformed file is one
    problem and the defaults; a bad entry is one problem and that entry is
    ignored, so a typo costs its line, not the front. ``front`` selects the
    ``fronts.<id>`` overrides layered over the root shared mapping.
    """
    if path is None:
        try:
            raw = read_yaml(keymap_file(), what="keymap")
        except (CocoError, OSError) as exc:
            return default_bindings(), (f"cannot read {keymap_file()}: {exc}",)
    else:
        try:
            raw = read_yaml(path, what="keymap")
        except (CocoError, OSError) as exc:
            return default_bindings(), (f"cannot read {path}: {exc}",)
    overrides, problems = parse(raw, front=front)
    return bindings(overrides), problems


def read_actions(
    path: Path | None = None, *, front: str
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """The validated action overrides for one front, shared root plus its
    ``fronts.<id>`` block layered on top. Defaults are the caller's."""
    target = path or keymap_file()
    try:
        raw = read_yaml(target, what="keymap")
    except (CocoError, OSError) as exc:
        return {}, (f"cannot read {target}: {exc}",)
    return parse(raw, front=front)


def parse(
    raw: Any, *, front: str = "tui"
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Validate the file's mapping, answering the merged overrides for
    ``front`` and the problems.

    Root-level entries are shared by every front; the optional ``fronts``
    table carries per-front overrides. Unknown front ids are kept out of the
    way; entries for the active front are validated the same way as the root.
    """
    if raw is None:
        return {}, ()
    if not isinstance(raw, Mapping):
        return {}, ("keymap: the file must be a table of action -> key(s)",)
    overrides: dict[str, tuple[str, ...]] = {}
    problems: list[str] = []
    root: dict[str, Any] = {}
    fronts: Any = None
    for name, value in raw.items():
        if str(name) == "fronts":
            fronts = value
        else:
            root[str(name)] = value
    _collect(root, overrides, problems)
    if fronts is not None:
        if not isinstance(fronts, Mapping):
            problems.append("keymap: fronts must be a table of front -> actions")
        elif front in fronts:
            section = fronts[front]
            if not isinstance(section, Mapping):
                problems.append(f"keymap: fronts.{front} must be a table of action -> key(s)")
            else:
                _collect({str(k): v for k, v in section.items()}, overrides, problems)
    return overrides, tuple(problems)


def _collect(
    table: Mapping[str, Any],
    overrides: dict[str, tuple[str, ...]],
    problems: list[str],
) -> None:
    for name, value in table.items():
        action = str(name)
        if action not in _ACTIONS:
            problems.append(f"keymap: unknown action {action!r}")
            continue
        keys = _keys(value)
        if keys is None:
            problems.append(f"keymap: {action} must be a key or a list of keys")
            continue
        overrides[action] = keys


def _keys(value: Any) -> tuple[str, ...] | None:
    """One action's configured keys, or None when the value is unusable."""
    if isinstance(value, str):
        key = value.strip()
        return (key,) if key else None
    if isinstance(value, (list, tuple)):
        keys = tuple(str(item).strip() for item in value)
        return keys if keys and all(keys) else None
    return None


def _chords(value: str | Sequence[str]) -> tuple[str, ...]:
    """One action's chords: a lone key string is one chord, not its letters."""
    return (value,) if isinstance(value, str) else tuple(value)
