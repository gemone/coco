"""Status-bar segment composition shared by the desktop front."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from coco.agent.present import char_count
from coco.flet.i18n import t


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    left: str
    right: str


def state_text(state: str, tool: str, elapsed: str) -> str:
    """The state segment's text: ready, running with elapsed, waiting for
    approval; thinking shows in the transcript row and leaves this blank."""
    if state == "ready":
        return "ready"
    if state == "running":
        return f"▸ running {tool}  {elapsed}".rstrip()
    if state == "waiting":
        return "⚠ waiting for approval"
    return ""


def segments(
    *,
    model: str,
    review: bool,
    usage: Sequence[tuple[int, int]],
    state: str,
    tool: str,
    elapsed: str,
) -> dict[str, str]:
    total = sum(i + o for i, o in usage)
    return {
        "model": model,
        "review": "🛡 auto-review" if review else "",
        "ctx": f"ctx {char_count(usage[-1][0])}" if usage else "",
        "tok": f"tok {char_count(total)}" if total else "",
        "state": state_text(state, tool, elapsed),
    }


def compose(
    left: Sequence[str],
    right: Sequence[str],
    *,
    model: str,
    review: bool,
    usage: Sequence[tuple[int, int]],
    state: str,
    tool: str,
    elapsed: str,
    narrow: bool = False,
) -> StatusSnapshot:
    values = segments(
        model=model, review=review, usage=usage, state=state, tool=tool, elapsed=elapsed
    )
    left_parts = [values[name] for name in left if values.get(name)]
    right_names = list(right)
    if narrow:
        right_names = [name for name in right_names if name == "state"]
    right_parts = [values[name] for name in right_names if values.get(name)]
    return StatusSnapshot(left="  ".join(left_parts), right="  ".join(right_parts))


def workbench_text(
    *,
    left: str,
    right: str,
    project: str = "",
    tasks: int = 0,
    pending: int = 0,
    hint: str = "Ctrl+K command",
) -> str:
    """The workbench status bar line built from shared status segments."""
    parts = [part for part in (left, right) if part]
    if project:
        parts.append(project)
    if tasks:
        parts.append(f"tasks {tasks}")
    if pending:
        parts.append(t("{pending} 待决定", pending=pending))
    if hint:
        parts.append(hint)
    return " · ".join(parts)


__all__ = [
    "StatusSnapshot",
    "compose",
    "segments",
    "state_text",
    "workbench_text",
]
