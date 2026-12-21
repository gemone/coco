"""Status-bar composition over projected ``status`` surface views.

Values come from resource definitions and projections; the front only orders
them by the local ``status.yaml`` layout and folds in its own workspace chrome
(project, task/decision counts and the key hint).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from coco.agent.front_kernel import KernelView
from coco.flet.i18n import t
from coco.flet.resource_views import status_control, status_text


def view_label(view: Any) -> str:
    label = str(view.data.get("label", "") or "")
    if label:
        return label
    kind = str(getattr(view, "kind", "") or "")
    return kind.rsplit("/", 1)[-1]


def ordered_status_views(
    views: Sequence[KernelView],
    left: Sequence[str] = (),
    right: Sequence[str] = (),
    *,
    narrow: bool = False,
) -> tuple[KernelView, ...]:
    """Order projected status views by the local layout, keeping extras."""
    by_label: dict[str, KernelView] = {}
    for item in views:
        by_label.setdefault(view_label(item.view), item)
    # Narrow bars keep the left identity segments and the primary trailing
    # state segment; the remaining right-side/extra segments hide.
    order = (
        [*left, *(right[-1:] if right else ())]
        if narrow
        else [*left, *right]
    )
    chosen: list[KernelView] = []
    seen: set[str] = set()
    for label in order:
        item = by_label.get(label)
        if item is not None and label not in seen:
            seen.add(label)
            chosen.append(item)
    if not narrow:
        extras = [
            item
            for item in views
            if view_label(item.view) not in seen
        ]
        extras.sort(
            key=lambda item: (
                _order(item.view),
                str(item.view.kind),
                str(item.view.name),
            )
        )
        chosen.extend(extras)
    return tuple(chosen)


def _order(view: Any) -> int:
    value = view.data.get("order", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def status_line(
    views: Sequence[KernelView],
    left: Sequence[str] = (),
    right: Sequence[str] = (),
    *,
    narrow: bool = False,
) -> str:
    return "  ".join(
        status_text(item.view)
        for item in ordered_status_views(views, left, right, narrow=narrow)
        if status_text(item.view)
    )


def status_controls(
    views: Sequence[KernelView],
    tokens: Any,
    left: Sequence[str] = (),
    right: Sequence[str] = (),
    *,
    narrow: bool = False,
) -> list[Any]:
    return [
        status_control(item.view, tokens=tokens)
        for item in ordered_status_views(views, left, right, narrow=narrow)
        if status_text(item.view)
    ]


def workbench_text(
    *,
    left: str,
    right: str,
    project: str = "",
    tasks: int = 0,
    pending: int = 0,
    hint: str = "Ctrl+K command",
) -> str:
    """The workbench status bar line with local workspace chrome."""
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
    "ordered_status_views",
    "status_controls",
    "status_line",
    "view_label",
    "workbench_text",
]
