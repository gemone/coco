"""The Ctrl+K command and search palette."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import flet as ft
from coco.flet import icons
from coco.flet.i18n import t


@dataclass(frozen=True, slots=True)
class PaletteItem:
    """One searchable command, project or session row."""

    kind: str  # command | project | session
    key: str
    label: str
    summary: str


def palette_items(controller: Any, query: str) -> list[PaletteItem]:
    """Commands, known projects and runtimes filtered by a case-insensitive query."""
    needle = query.strip().lower()
    items: list[PaletteItem] = [
        PaletteItem("command", f"command:{name}", f"/{name}", summary)
        for name, summary in controller.command_catalog()
    ]
    items.extend(
        PaletteItem(
            "project",
            f"project:{entry.key}",
            entry.name,
            str(entry.root),
        )
        for entry in controller.registry.projects
    )
    for summary in controller.summaries():
        title = summary.title
        if title == "当前会话":
            title = t(title)
        if summary.project_name and not title:
            title = summary.project_name
        items.append(
            PaletteItem(
                "session",
                f"session:{summary.runtime}",
                title,
                f"{summary.project_name} · {summary.state}",
            )
        )
    if not needle:
        return items
    return [
        item
        for item in items
        if needle in item.label.lower() or needle in item.summary.lower()
    ]


def palette_list(
    items: list[PaletteItem],
    selected: int,
    on_activate: Callable[[int], None],
    *,
    tokens: Any = None,
) -> ft.Column:
    """The palette result rows with the selected row highlighted."""
    bg = getattr(tokens, "bg_subtle", ft.Colors.SURFACE_CONTAINER_HIGH)
    accent = getattr(tokens, "accent", ft.Colors.PRIMARY)
    muted = getattr(tokens, "text_secondary", ft.Colors.ON_SURFACE_VARIANT)
    rows: list[ft.Control] = []
    for index, item in enumerate(items[:12]):
        active = index == selected
        glyph_role = {
            "command": "command",
            "project": "palette_project",
            "session": "palette_session",
        }.get(item.kind, "palette_other")
        rows.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        icons.glyph(
                            glyph_role,
                            size=12,
                            color=accent if active else muted,
                            width=16,
                        ),
                        ft.Text(
                            item.label,
                            size=12.5,
                            color=ft.Colors.ON_SURFACE,
                            weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                        ),
                        ft.Text(
                            item.summary,
                            size=11.5,
                            color=muted,
                            overflow=ft.TextOverflow.ELLIPSIS,
                            expand=True,
                        ),
                    ],
                    spacing=8,
                ),
                padding=ft.Padding.symmetric(horizontal=8, vertical=6),
                border_radius=6,
                bgcolor=bg if active else None,
                on_click=lambda _e, index=index: on_activate(index),
            )
        )
    if not rows:
        rows.append(
            ft.Container(
                content=ft.Text("no matches", size=12, color=muted),
                padding=ft.Padding.symmetric(horizontal=8, vertical=10),
            )
        )
    return ft.Column(rows, spacing=2, tight=True)


__all__ = ["PaletteItem", "palette_items", "palette_list"]
