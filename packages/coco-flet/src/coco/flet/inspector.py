"""The desktop changes inspector: one collapsible card per write/edit."""

from __future__ import annotations

from collections.abc import Callable

import flet as ft
from coco.agent.present import FileChange
from coco.flet import icons
from coco.flet.render import diff_block


class ChangeCard:
    """One file change: header with counts and a foldable diff body."""

    def __init__(self, change: FileChange, *, expanded: bool = True) -> None:
        self.change = change
        self.expanded = expanded
        self.control = self._build()

    def _build(self) -> ft.Container:
        change = self.change
        header = ft.Row(
            controls=[
                ft.Text(change.verb, size=11, color=ft.Colors.ON_SURFACE_VARIANT),
                ft.Text(
                    change.path,
                    font_family="monospace",
                    size=11.5,
                    color=ft.Colors.ON_SURFACE,
                    expand=True,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
                ft.Text(
                    f"+{change.added} -{change.removed}",
                    font_family="monospace",
                    size=10.5,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                ),
            ],
            spacing=6,
        )
        body: ft.Control
        if change.diff:
            body = diff_block(change.diff, change.path)
            body.visible = self.expanded
        else:
            body = ft.Text("", visible=False)
        self._header = ft.Container(
            content=header,
            padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            on_click=lambda _e: self.toggle(),
        )
        self._body = body
        return ft.Container(
            content=ft.Column([self._header, self._body], spacing=0),
            bgcolor=ft.Colors.SURFACE_CONTAINER,
            border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
            border_radius=10,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )

    def toggle(self) -> None:
        self.expanded = not self.expanded
        self._body.visible = self.expanded


def inspector_column(
    changes: list[ChangeCard],
    *,
    on_close: Callable[[], None],
) -> ft.Column:
    cards: list[ft.Control] = [card.control for card in changes]
    header: list[ft.Control] = [
        ft.Text("Changes", size=12, weight=ft.FontWeight.W_600),
        ft.Text(str(len(cards)), size=10.5, color=ft.Colors.ON_SURFACE_VARIANT),
        ft.Container(expand=True),
        ft.IconButton(
            icon=icons.material("close"),
            icon_size=15,
            tooltip="close changes",
            on_click=lambda _e: on_close(),
        ),
    ]
    row: ft.Control = ft.Row(controls=header, spacing=6)
    body: ft.Control = ft.Column(cards, spacing=8, scroll=ft.ScrollMode.AUTO, expand=True)
    controls: list[ft.Control] = [
        row,
        ft.Divider(height=1, color=ft.Colors.OUTLINE_VARIANT),
        body,
    ]
    return ft.Column(controls=controls, spacing=8, expand=True)


__all__ = ["ChangeCard", "inspector_column"]
