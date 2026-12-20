"""Small token-styled control helpers shared by the Flet shell.

Flet's Material defaults bring their own heights, paddings and surface
elevation; the AB design uses compact 1px-bordered controls and flat dialogs.
Building the few recurring pieces here keeps every surface on the same tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import flet as ft
from coco.flet import icons


def flat_button(
    label: str,
    on_click: Callable[[], Any] | None,
    tokens: Any,
    *,
    primary: bool = False,
    danger: bool = False,
    disabled: bool = False,
    compact: bool = False,
    active: bool = False,
    tooltip: str = "",
) -> ft.Container:
    """A compact bordered button matching the app-bar actions."""
    enabled = on_click is not None and not disabled
    if primary:
        bg = tokens.accent
        fg = tokens.bg_base
        border = tokens.accent
    elif active:
        bg = ft.Colors.with_opacity(0.12, tokens.accent)
        fg = tokens.accent
        border = ft.Colors.with_opacity(0.40, tokens.accent)
    else:
        bg = tokens.bg_raised
        fg = tokens.error if danger else tokens.text_primary
        border = tokens.line_subtle
    handler: Callable[[Any], Any] | None = None
    if enabled:
        callback = cast(Callable[[], Any], on_click)
        handler = lambda _e: callback()
    return ft.Container(
        content=ft.Row(
            controls=[
                ft.Text(
                    label,
                    size=11 if compact else 11.5,
                    weight=ft.FontWeight.W_500,
                    color=fg,
                )
            ],
            spacing=0,
            tight=True,
            alignment=ft.MainAxisAlignment.CENTER,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        height=22 if compact else 26,
        padding=ft.Padding.symmetric(horizontal=7 if compact else 9),
        bgcolor=bg,
        border=ft.Border.all(1, border),
        border_radius=5 if compact else 6,
        opacity=1.0 if enabled else 0.45,
        tooltip=tooltip or None,
        on_click=handler,
    )


def icon_button(
    icon: Any,
    on_click: Callable[[], Any] | None,
    tokens: Any,
    *,
    tooltip: str = "",
    size: int = 15,
    color: Any = None,
    disabled: bool = False,
) -> ft.Container:
    """A 24px flat icon action, smaller and quieter than Material's IconButton."""
    active = on_click is not None and not disabled
    handler: Callable[[Any], Any] | None = None
    if active:
        callback = cast(Callable[[], Any], on_click)
        handler = lambda _e: callback()
    return ft.Container(
        content=icons.material_icon(
            icon,
            size=size,
            color=color or tokens.text_secondary,
        ),
        width=24,
        height=24,
        alignment=ft.Alignment.CENTER,
        border_radius=4,
        opacity=1.0 if active else 0.45,
        tooltip=tooltip or None,
        on_click=handler,
    )


def popup_menu(
    items: Sequence[tuple[str, Callable[[], Any]]],
    tokens: Any,
    *,
    tooltip: str = "",
    icon: Any = None,
    content: ft.Control | None = None,
) -> ft.PopupMenuButton:
    """An anchored dropdown menu styled from the shell's tokens.

    Menus are true popup menus, never modal dialogs: the host keeps its
    context while an action is chosen and the menu surface shares the app's
    raised background, borderless elevation-zero shape and item typography.
    """
    menu_items = [
        ft.PopupMenuItem(
            content=ft.Text(label, size=12.5, color=tokens.text_primary),
            height=34,
            padding=ft.Padding.symmetric(horizontal=10),
            on_click=(lambda _e, callback=callback: callback()),
        )
        for label, callback in items
    ]
    anchor = content or ft.Container(
        content=icons.material_icon(
            icon or "more",
            size=16,
            color=tokens.text_secondary,
        ),
        width=24,
        height=24,
        alignment=ft.Alignment.CENTER,
        border_radius=4,
        tooltip=tooltip or None,
    )
    return ft.PopupMenuButton(
        content=anchor,
        items=menu_items,
        bgcolor=tokens.bg_raised,
        elevation=0,
        shadow_color="#00000000",
        shape=ft.RoundedRectangleBorder(radius=10),
        menu_padding=ft.Padding.symmetric(horizontal=4, vertical=6),
        menu_position=ft.PopupMenuPosition.UNDER,
        padding=0,
        border_radius=4,
        style=ft.ButtonStyle(
            padding=0,
            overlay_color=ft.Colors.with_opacity(0.10, tokens.accent),
            shape=ft.RoundedRectangleBorder(radius=4),
        ),
    )


def sidebar_icon(color: Any, *, active: bool = True) -> ft.Container:
    """A crisp drawn sidebar glyph: a framed window with a filled left rail."""
    rail_color = color if active else ft.Colors.with_opacity(0.75, color)
    return ft.Container(
        content=ft.Row(
            controls=[
                ft.Container(width=5, height=10, bgcolor=rail_color),
                ft.Container(expand=True),
            ],
            spacing=0,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        width=17,
        height=13,
        border=ft.Border.all(1.5, color),
        border_radius=3,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
    )


def dialog(
    title: str,
    content: ft.Control,
    actions: Sequence[ft.Control],
    tokens: Any,
    *,
    inset: ft.Padding | None = None,
    on_dismiss: Callable[[], Any] | None = None,
) -> ft.AlertDialog:
    """A flat raised-surface dialog constrained to the available workspace."""
    return ft.AlertDialog(
        modal=True,
        scrollable=True,
        bgcolor=tokens.bg_raised,
        elevation=0,
        shadow_color="#00000000",
        shape=ft.RoundedRectangleBorder(radius=10),
        barrier_color=ft.Colors.with_opacity(0.62, "#000000"),
        inset_padding=inset or ft.Padding.all(24),
        title_padding=ft.Padding.only(left=16, right=16, top=14, bottom=6),
        content_padding=ft.Padding.only(left=16, right=16, top=0, bottom=6),
        actions_padding=ft.Padding.only(left=12, right=12, top=4, bottom=12),
        actions_alignment=ft.MainAxisAlignment.END,
        title=ft.Text(
            title,
            size=14,
            weight=ft.FontWeight.W_600,
            color=tokens.text_primary,
        ),
        content=content,
        actions=list(actions),
        on_dismiss=(lambda _e: on_dismiss()) if on_dismiss is not None else None,
    )


def text_field(
    tokens: Any,
    *,
    value: str = "",
    label: str = "",
    hint: str = "",
    password: bool = False,
    autofocus: bool = False,
    bare: bool = False,
    multiline: bool = False,
    min_lines: int = 1,
    max_lines: int = 1,
    shift_enter: bool = False,
    expand: bool = False,
    on_submit: Callable[[Any], Any] | None = None,
    on_change: Callable[[Any], Any] | None = None,
    on_focus: Callable[[Any], Any] | None = None,
    on_blur: Callable[[Any], Any] | None = None,
) -> ft.TextField:
    """A token-styled text field; ``bare`` drops the outline for inline search/editor use."""
    common: dict[str, Any] = {
        "value": value,
        "multiline": multiline,
        "min_lines": min_lines,
        "max_lines": max_lines,
        "shift_enter": shift_enter,
        "filled": not bare,
        "fill_color": tokens.bg_pane,
        "border": ft.NoInputBorder() if bare else ft.OutlineInputBorder(
            border_radius=6,
            side=ft.BorderSide(1, tokens.line_strong),
        ),
        "border_radius": 0 if bare else 6,
        "border_width": 0 if bare else 1,
        "border_color": tokens.line_strong,
        "focused_border_color": tokens.accent,
        "focused_border_width": 0 if bare else 1,
        "text_size": 12.5,
        "color": tokens.text_primary,
        "cursor_color": tokens.accent,
        "selection_color": ft.Colors.with_opacity(0.25, tokens.accent),
        "content_padding": (
            ft.Padding.symmetric(horizontal=0, vertical=4)
            if bare
            else ft.Padding.symmetric(horizontal=10, vertical=8)
        ),
        "autofocus": autofocus,
        "expand": expand,
        "on_submit": on_submit,
        "on_change": on_change,
        "on_focus": on_focus,
        "on_blur": on_blur,
    }
    if label:
        common["label"] = label
        common["label_style"] = ft.TextStyle(size=11.5, color=tokens.text_secondary)
    if hint:
        common["hint_text"] = hint
        common["hint_style"] = ft.TextStyle(size=12, color=tokens.text_tertiary)
    if password:
        common["password"] = True
    return ft.TextField(**common)


__all__ = ["dialog", "flat_button", "icon_button", "popup_menu", "sidebar_icon", "text_field"]
