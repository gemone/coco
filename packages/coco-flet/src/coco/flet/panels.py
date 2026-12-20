"""Generic panel surfaces for the Flet front.

The surfaces know only ``PanelView`` data: rows, fields, actions, question and
body. They never import a concrete panel; callbacks report a value or the
field mapping back to the host, which routes it to the panel server.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import flet as ft
from coco.api.ui import PanelView
from coco.flet import icons, theme, widgets
from coco.flet.render import TONE_COLORS, action_button


def _tokens(tokens: Any) -> Any:
    return tokens if tokens is not None else theme.DARK


def option_rows(view: PanelView, on_choose: Callable[[str], None], *, tokens: Any = None) -> ft.Column:
    colors = _tokens(tokens)
    rows: list[ft.Control] = []
    for option in view.options:
        label = option.label + ("  ← current" if option.current else "")
        texts: list[ft.Control] = [
            ft.Text(
                label,
                size=12.5,
                weight=ft.FontWeight.W_500 if option.current else ft.FontWeight.W_400,
                color=colors.accent if option.current else colors.text_primary,
            )
        ]
        if option.hint:
            texts.append(ft.Text(option.hint, size=11, color=colors.text_secondary))
        rows.append(
            ft.Container(
                content=ft.Column(texts, spacing=2, tight=True),
                padding=ft.Padding.symmetric(horizontal=10, vertical=7),
                border=ft.Border.all(
                    1,
                    ft.Colors.with_opacity(0.28, colors.accent) if option.current else "#00000000",
                ),
                border_radius=6,
                bgcolor=ft.Colors.with_opacity(0.10, colors.accent) if option.current else None,
                on_click=lambda _e, value=option.value: on_choose(value),
            )
        )
    return ft.Column(rows, spacing=3, tight=True)


def form_fields(
    view: PanelView,
    *,
    tokens: Any = None,
    width: int = 460,
    on_submit: Callable[[], None] | None = None,
) -> tuple[ft.Column, dict[str, ft.TextField]]:
    colors = _tokens(tokens)
    fields: dict[str, ft.TextField] = {}
    rows: list[ft.Control] = []
    if view.body:
        rows.append(ft.Text(view.body, size=12, color=colors.text_secondary))
    for field in view.fields:
        control = widgets.text_field(
            colors,
            value=field.value,
            label=field.label,
            hint=field.placeholder or "",
            password=field.secret,
            autofocus=not fields,
            on_submit=(lambda _e: on_submit()) if on_submit is not None else None,
        )
        fields[field.name] = control
        rows.append(control)
    if view.error:
        rows.append(ft.Text(view.error, size=12, color=colors.error))
    return ft.Column(rows, spacing=10, tight=True, width=width), fields


def info_body(view: PanelView, *, tokens: Any = None, width: int = 520) -> ft.Column:
    colors = _tokens(tokens)
    rows: list[ft.Control] = []
    if view.question:
        rows.append(ft.Text(view.question, selectable=True, size=12.5, color=colors.text_primary))
    if view.body:
        rows.append(ft.Text(view.body, selectable=True, size=12, color=colors.text_secondary))
    return ft.Column(rows, spacing=8, tight=True, width=width)


def bar_card(
    view: PanelView,
    *,
    chords: Mapping[str, str],
    on_action: Callable[[str], None],
    tokens: Any = None,
) -> ft.Container:
    """The docked bar card: title, question preview, action buttons."""
    colors = _tokens(tokens)
    preview = ft.Container(
        content=ft.Text(
            view.question,
            selectable=True,
            font_family="monospace",
            size=12,
            color=colors.text_primary,
        ),
        bgcolor=colors.bg_pane,
        border=ft.Border.all(1, colors.line_subtle),
        border_radius=6,
        padding=ft.Padding.symmetric(horizontal=10, vertical=8),
    )
    actions = ft.Row(
        controls=[
            action_button(action, chords=dict(chords), on_click=lambda a: on_action(a.value))
            for action in view.actions
        ],
        spacing=6,
    )
    return ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(
                    f"{icons.symbol('warning')} {view.title.upper()}",
                    size=11,
                    weight=ft.FontWeight.W_600,
                    color=TONE_COLORS["warning"],
                ),
                preview,
                actions,
            ],
            spacing=8,
            tight=True,
        ),
        bgcolor=colors.bg_raised,
        border=ft.Border.all(1, colors.warn),
        border_radius=8,
        padding=10,
    )


def dialog_for(
    view: PanelView,
    content: ft.Control,
    *,
    tokens: Any = None,
    on_dismiss: Callable[[], None] | None = None,
) -> ft.AlertDialog:
    colors = _tokens(tokens)
    return widgets.dialog(
        view.title or view.kind,
        content,
        [
            widgets.flat_button(
                "close",
                on_dismiss or (lambda: None),
                colors,
                compact=True,
            )
        ],
        colors,
        on_dismiss=on_dismiss,
    )


__all__ = ["bar_card", "dialog_for", "form_fields", "info_body", "option_rows"]
