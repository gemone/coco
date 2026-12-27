"""Formatting and presentation helpers shared by every front.

These are pure functions over display data: counts, durations, file-change
extraction from a tool result, and action-label formatting. The TUI and GUI
call the same helpers so the two fronts agree on wording and math.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any
from dataclasses import dataclass

from coco.api.hooks import TOOL_REFUSAL_PREFIXES



def char_count(count: int) -> str:
    """A compact character count: plain below 1000, one decimal above."""
    return f"{count / 1000:.1f}k" if count >= 1000 else str(count)


def duration_text(seconds: float | None) -> str:
    """A call's wall time for the rail: nothing while it runs or under 0.05s,
    ``4.2s`` under a minute, ``m:ss`` beyond."""
    if seconds is None or seconds < 0.05:
        return ""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}:{rest:02d}"


def format_value(value: Any, fmt: str = "plain") -> str:
    """Display text for one projected value and its closed format."""
    if value is None:
        return ""
    if fmt == "timestamp":
        try:
            number = float(value)
        except TypeError, ValueError:
            return str(value)
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(number))
    if fmt == "duration":
        try:
            seconds = float(value)
        except TypeError, ValueError:
            return str(value)
        if seconds < 0.05:
            return ""
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, rest = divmod(int(seconds), 60)
        return f"{minutes}:{rest:02d}"
    if fmt == "bytes":
        try:
            size = float(value)
        except TypeError, ValueError:
            return str(value)
        if size < 1024:
            return f"{int(size)} B"
        return f"{size / 1024:.1f} KB"
    if fmt == "tokens":
        try:
            count = int(value)
        except TypeError, ValueError:
            return str(value)
        return f"{count / 1000:.1f}k" if count >= 1000 else str(count)
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(item, "plain") for item in value)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@dataclass(frozen=True, slots=True)
class FileChange:
    """One file a turn's tool wrote or edited: the path, the verb, the patch,
    and the +/- counts read off the patch."""

    path: str
    verb: str
    diff: str
    added: int
    removed: int


#: The tools whose finished result is a file change.
_CHANGE_TOOLS = frozenset({"write_file", "edit_file"})


def file_change(detail: Mapping[str, str]) -> FileChange | None:
    """The change a finished ``write_file``/``edit_file`` result carries, or
    None: an error or refusal wrapper (``TOOL_REFUSAL_PREFIXES``), a one-line
    result without a patch, or arguments that do not name a path are not
    changes to review."""
    tool = detail.get("tool", "")
    result = detail.get("result")
    if tool not in _CHANGE_TOOLS or not result:
        return None
    if result.startswith(TOOL_REFUSAL_PREFIXES):
        return None
    try:
        arguments = json.loads(detail.get("args", ""))
    except ValueError:
        return None
    path = arguments.get("path") if isinstance(arguments, dict) else None
    if not isinstance(path, str) or not path:
        return None
    head, _, patch = result.partition("\n")
    patch = patch.strip("\n")
    if not patch:
        if tool == "write_file" and head.startswith("created "):
            lines = re.search(r"\((\d+) lines,", head)
            return FileChange(
                path=path,
                verb="created",
                diff="",
                added=int(lines[1]) if lines is not None else 0,
                removed=0,
            )
        return None
    added = sum(
        1 for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    removed = sum(
        1 for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")
    )
    verb = "wrote" if tool == "write_file" else "edited"
    if tool == "write_file" and head.startswith("created "):
        verb = "created"
    return FileChange(path=path, verb=verb, diff=patch, added=added, removed=removed)


def action_label(action: Any, action_keys: Mapping[str, str] | Sequence[tuple[str, str]]) -> str:
    """The button text for a bar action: its semantic label plus the first
    chord bound to its action key, unless the label already carries a hint."""
    if isinstance(action, Mapping):
        label = str(action.get("label") or action.get("name") or "")
        key = str(action.get("key") or "")
    else:
        label = str(getattr(action, "label", ""))
        key = str(getattr(action, "key", ""))
    if not key or "(" in label:
        return label
    keys = dict(action_keys)
    chord = keys.get(key, "")
    return f"{label} ({chord})" if chord else label
