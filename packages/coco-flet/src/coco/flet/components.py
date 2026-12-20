"""Reusable content primitives for the Flet desktop shell.

These are the visual building blocks that were previously rebuilt inline in
several views: tinted pills/badges, icon badges, panel headers, empty states,
cards, dock handles and draggable splitters.  Views keep their domain content
and compose these primitives with theme tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import flet as ft
from coco.flet import icons
from coco.flet.i18n import t


def _tint(color: Any, opacity: float) -> str:
    return ft.Colors.with_opacity(opacity, color)


def badge(
    label: str,
    tokens: Any,
    *,
    tone: str = "muted",
    mono: bool = False,
    size: float = 10,
    padding: ft.Padding | None = None,
) -> ft.Container:
    """A compact tinted status/count pill."""
    color = icons.tone_color(tokens, tone)
    return ft.Container(
        content=ft.Text(
            label,
            font_family="monospace" if mono else None,
            size=size,
            color=color,
        ),
        bgcolor=_tint(color, 0.12),
        border=ft.Border.all(1, _tint(color, 0.32)),
        border_radius=3,
        padding=padding or ft.Padding.symmetric(horizontal=5, vertical=1),
    )


def icon_badge(
    icon_name: str,
    tokens: Any,
    *,
    tone: str = "accent",
    size: float = 22,
    radius: float = 5,
) -> ft.Container:
    """A small tinted square containing a semantic glyph."""
    color = icons.tone_color(tokens, tone)
    return ft.Container(
        content=icons.glyph(icon_name, size=max(10, size * 0.52), color=color),
        width=size,
        height=size,
        alignment=ft.Alignment.CENTER,
        bgcolor=_tint(color, 0.12),
        border=ft.Border.all(1, _tint(color, 0.30)),
        border_radius=radius,
    )


def status_pill(
    icon_name: str,
    label: str,
    tokens: Any,
    *,
    tone: str = "ok",
    mono: bool = False,
    size: float = 11.5,
) -> ft.Container:
    """A tone-tinted pill with leading glyph, used for state and live badges."""
    color = icons.tone_color(tokens, tone)
    return ft.Container(
        content=ft.Row(
            controls=[
                icons.glyph(icon_name, size=max(8, size - 2), color=color),
                ft.Text(
                    label,
                    font_family="monospace" if mono else None,
                    size=size,
                    weight=ft.FontWeight.W_500,
                    color=color,
                ),
            ],
            spacing=5,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=_tint(color, 0.10),
        border=ft.Border.all(1, _tint(color, 0.26)),
        border_radius=5,
        padding=ft.Padding.symmetric(horizontal=7, vertical=3),
    )


def section_label(label: str, tokens: Any, *, size: float = 10.5) -> ft.Text:
    return ft.Text(
        label,
        size=size,
        weight=ft.FontWeight.W_600,
        color=tokens.text_tertiary,
    )


def card(
    content: ft.Control,
    tokens: Any,
    *,
    padding: float | ft.Padding = 10,
    radius: float = 10,
    tone: str | None = None,
) -> ft.Container:
    """A raised card surface; an optional tone adds a 2px left accent strip."""
    border: Any = ft.Border.all(1, tokens.line_subtle)
    if tone is not None:
        border = ft.Border.only(
            left=ft.BorderSide(2, icons.tone_color(tokens, tone)),
            top=ft.BorderSide(1, tokens.line_subtle),
            right=ft.BorderSide(1, tokens.line_subtle),
            bottom=ft.BorderSide(1, tokens.line_subtle),
        )
    return ft.Container(
        content=content,
        bgcolor=tokens.bg_raised,
        border=border,
        border_radius=radius,
        padding=padding,
    )


def empty_state(
    tokens: Any,
    *,
    icon_name: str,
    title: str,
    subtitle: str = "",
    actions: Sequence[ft.Control] = (),
    icon_tone: str = "accent",
    top_padding: float = 48,
    bottom_padding: float = 20,
) -> ft.Container:
    """Centered icon + title + subtitle + optional actions."""
    controls: list[ft.Control] = [
        icon_badge(icon_name, tokens, tone=icon_tone, size=38, radius=10),
        ft.Text(
            title,
            size=15,
            weight=ft.FontWeight.W_600,
            color=tokens.text_primary,
        ),
    ]
    if subtitle:
        controls.append(
            ft.Text(
                subtitle,
                size=12,
                color=tokens.text_secondary,
                text_align=ft.TextAlign.CENTER,
            )
        )
    if actions:
        controls.append(
            ft.Row(
                controls=list(actions),
                spacing=6,
                alignment=ft.MainAxisAlignment.CENTER,
                wrap=True,
            )
        )
    return ft.Container(
        content=ft.Column(
            controls=controls,
            spacing=8,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            tight=True,
        ),
        padding=ft.Padding.only(top=top_padding, bottom=bottom_padding),
        alignment=ft.Alignment.TOP_CENTER,
    )


def splitter(
    tokens: Any,
    *,
    on_start: Callable[[Any], None],
    on_update: Callable[[Any], None],
    on_end: Callable[[Any], None],
    tooltip: str = "",
    width: float = 4,
    vertical: bool = False,
) -> ft.GestureDetector:
    """A draggable divider used between panes and split views."""
    tooltip = tooltip or t("拖动调整宽度")
    if vertical:
        return ft.GestureDetector(
            mouse_cursor=ft.MouseCursor.RESIZE_UP_DOWN,
            drag_interval=16,
            tooltip=tooltip,
            on_vertical_drag_start=lambda event: on_start(event),
            on_vertical_drag_update=lambda event: on_update(event),
            on_vertical_drag_end=lambda event: on_end(event),
            content=ft.Container(height=width, bgcolor=tokens.line_subtle, opacity=0.45),
        )
    return ft.GestureDetector(
        mouse_cursor=ft.MouseCursor.RESIZE_LEFT_RIGHT,
        drag_interval=16,
        tooltip=tooltip,
        on_horizontal_drag_start=lambda event: on_start(event),
        on_horizontal_drag_update=lambda event: on_update(event),
        on_horizontal_drag_end=lambda event: on_end(event),
        content=ft.Container(width=width, bgcolor=tokens.line_subtle, opacity=0.45),
    )


def drag_handle(
    data: str,
    label: str,
    tokens: Any,
    *,
    group: str = "dock",
    axis: ft.Axis | None = ft.Axis.HORIZONTAL,
) -> ft.Draggable:
    """A compact ``⋮⋮`` drag grip with a labelled floating chip."""
    handle = ft.Container(
        content=icons.glyph("dragging", size=11, color=tokens.text_tertiary),
        width=20,
        height=20,
        alignment=ft.Alignment.CENTER,
        border_radius=3,
        tooltip=t("拖动停靠或换位"),
    )
    feedback = ft.Container(
        content=ft.Text(t("移动{label}", label=label), size=11, color=tokens.text_primary),
        width=88,
        height=28,
        alignment=ft.Alignment.CENTER,
        bgcolor=tokens.bg_raised,
        border=ft.Border.all(1, tokens.accent),
        border_radius=6,
        opacity=0.92,
    )
    return ft.Draggable(
        group=group,
        data=data,
        content=handle,
        content_feedback=feedback,
        max_simultaneous_drags=1,
        axis=axis,
    )


__all__ = [
    "badge",
    "card",
    "drag_handle",
    "empty_state",
    "icon_badge",
    "section_label",
    "splitter",
    "status_pill",
]
