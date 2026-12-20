"""Visual tokens and Material theming for the Flet session workbench.

The palette follows the redesign spec's desktop tokens.  Semantic tone colors
stay aligned with :data:`coco.flet.render.TONE_COLORS`, while Flet's Material
color scheme is mapped from the same tokens so dialogs, buttons, fields,
menus and scrollbars share one coherent surface instead of falling back to
the default blue-grey scheme.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import flet as ft


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    mode: str
    bg_base: str
    bg_pane: str
    bg_raised: str
    bg_subtle: str
    line_subtle: str
    line_strong: str
    text_primary: str
    text_secondary: str
    text_tertiary: str
    accent: str
    ok: str
    warn: str
    error: str


DARK = ThemeTokens(
    mode="dark",
    bg_base="#101216",
    bg_pane="#14171C",
    bg_raised="#1A1E25",
    bg_subtle="#1E232B",
    line_subtle="#262C36",
    line_strong="#3A4250",
    text_primary="#E7EAF0",
    text_secondary="#A0A9B7",
    text_tertiary="#707A89",
    accent="#74A8FF",
    ok="#4BC38C",
    warn="#E3B341",
    error="#F07178",
)

LIGHT = ThemeTokens(
    mode="light",
    bg_base="#F4F6FA",
    bg_pane="#FFFFFF",
    bg_raised="#FFFFFF",
    bg_subtle="#EDF0F5",
    line_subtle="#D8DEE8",
    line_strong="#B6C0CF",
    text_primary="#1A2029",
    text_secondary="#4C5666",
    text_tertiary="#7E8898",
    accent="#2F6FDE",
    ok="#1F8A5B",
    warn="#9A6A00",
    error="#C43D48",
)

#: Semantic tones shared with ``render.TONE_COLORS``; the dark palette is the
#: default because the redesign's reference surface is the dark desktop shell.
TONES_DARK: dict[str, str] = {
    "neutral": DARK.text_primary,
    "accent": DARK.accent,
    "success": DARK.ok,
    "warning": DARK.warn,
    "error": DARK.error,
    "muted": DARK.text_secondary,
}

TONES_LIGHT: dict[str, str] = {
    "neutral": LIGHT.text_primary,
    "accent": LIGHT.accent,
    "success": LIGHT.ok,
    "warning": LIGHT.warn,
    "error": LIGHT.error,
    "muted": LIGHT.text_secondary,
}


def resolve(mode: str | None) -> ThemeTokens:
    """Tokens for a ``gui.yaml``/state theme name."""
    return LIGHT if mode == "light" else DARK


def tint(color: str, opacity: float) -> str:
    """One token at reduced opacity for hover and selection washes."""
    return ft.Colors.with_opacity(opacity, color)


def _is_light_brightness(brightness: Any) -> bool:
    value = getattr(brightness, "value", brightness)
    return isinstance(value, str) and value.lower() == "light"


def resolve_for_page(mode: str | None, brightness: Any = None) -> ThemeTokens:
    """Resolve the effective tokens for a config mode and platform brightness."""
    if mode == "system":
        return LIGHT if _is_light_brightness(brightness) else DARK
    return resolve(mode)


def color_scheme(tokens: ThemeTokens) -> ft.ColorScheme:
    """Map shell tokens onto Material's color roles so controls stay coherent."""
    return ft.ColorScheme(
        primary=tokens.accent,
        on_primary=tokens.bg_base,
        primary_container=tokens.bg_subtle,
        on_primary_container=tokens.text_primary,
        secondary=tokens.text_secondary,
        on_secondary=tokens.bg_base,
        secondary_container=tokens.bg_subtle,
        on_secondary_container=tokens.text_primary,
        tertiary=tokens.ok,
        on_tertiary=tokens.bg_base,
        tertiary_container=tokens.bg_subtle,
        on_tertiary_container=tokens.text_primary,
        error=tokens.error,
        on_error=tokens.bg_base,
        error_container=tokens.bg_subtle,
        on_error_container=tokens.error,
        surface=tokens.bg_raised,
        on_surface=tokens.text_primary,
        on_surface_variant=tokens.text_secondary,
        outline=tokens.line_strong,
        outline_variant=tokens.line_subtle,
        shadow="#000000",
        scrim="#000000",
        inverse_surface=tokens.text_primary,
        on_inverse_surface=tokens.bg_base,
        inverse_primary=tokens.accent,
        surface_tint=tokens.accent,
        surface_dim=tokens.bg_base,
        surface_bright=tokens.bg_raised,
        surface_container_lowest=tokens.bg_base,
        surface_container_low=tokens.bg_pane,
        surface_container=tokens.bg_raised,
        surface_container_high=tokens.bg_subtle,
        surface_container_highest=tokens.bg_subtle,
    )


def _button_style(
    tokens: ThemeTokens,
    *,
    filled: bool = False,
    outlined: bool = False,
) -> ft.ButtonStyle:
    fg = tokens.bg_base if filled else tokens.text_primary
    bg = tokens.accent if filled else None
    side = (
        ft.BorderSide(1, tokens.accent)
        if filled
        else (ft.BorderSide(1, tokens.line_subtle) if outlined else None)
    )
    return ft.ButtonStyle(
        color=fg,
        bgcolor=bg,
        side=side,
        elevation=0,
        shadow_color="#00000000",
        padding=ft.Padding.symmetric(horizontal=10, vertical=6),
        shape=ft.RoundedRectangleBorder(radius=6),
        text_style=ft.TextStyle(size=12, weight=ft.FontWeight.W_500),
        overlay_color=tint(tokens.accent, 0.10),
    )


def _flet_theme(tokens: ThemeTokens) -> ft.Theme:
    return ft.Theme(
        color_scheme=color_scheme(tokens),
        use_material3=True,
        visual_density=ft.VisualDensity.COMPACT,
        scaffold_bgcolor=tokens.bg_base,
        card_bgcolor=tokens.bg_raised,
        divider_color=tokens.line_subtle,
        hint_color=tokens.text_tertiary,
        hover_color=tint(tokens.accent, 0.06),
        highlight_color=tint(tokens.accent, 0.10),
        splash_color=tint(tokens.accent, 0.08),
        focus_color=tint(tokens.accent, 0.14),
        dialog_theme=ft.DialogTheme(
            bgcolor=tokens.bg_raised,
            elevation=0,
            shadow_color="#00000000",
            shape=ft.RoundedRectangleBorder(radius=10),
            barrier_color=ft.Colors.with_opacity(0.55, "#000000"),
            title_text_style=ft.TextStyle(
                size=14,
                weight=ft.FontWeight.W_600,
                color=tokens.text_primary,
            ),
            content_text_style=ft.TextStyle(size=12.5, color=tokens.text_secondary),
        ),
        text_button_theme=ft.TextButtonTheme(style=_button_style(tokens)),
        outlined_button_theme=ft.OutlinedButtonTheme(
            style=_button_style(tokens, outlined=True)
        ),
        filled_button_theme=ft.FilledButtonTheme(style=_button_style(tokens, filled=True)),
        icon_button_theme=ft.IconButtonTheme(
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=4),
                overlay_color=tint(tokens.accent, 0.10),
            )
        ),
        popup_menu_theme=ft.PopupMenuTheme(
            color=tokens.bg_raised,
            shadow_color="#00000000",
            elevation=0,
            icon_color=tokens.text_secondary,
            label_text_style=ft.TextStyle(size=12.5, color=tokens.text_primary),
            shape=ft.RoundedRectangleBorder(radius=10),
            menu_padding=ft.Padding.symmetric(horizontal=4, vertical=6),
            menu_position=ft.PopupMenuPosition.UNDER,
        ),
        scrollbar_theme=ft.ScrollbarTheme(
            thickness=6,
            radius=3,
            thumb_color=tokens.line_strong,
            track_color="#00000000",
            track_border_color="#00000000",
            thumb_visibility=True,
            track_visibility=False,
        ),
    )


def apply_page(page: Any, mode: str) -> ThemeTokens:
    """Configure Flet's Material theme and page surface from our tokens."""
    requested = mode if mode in ("light", "dark", "system") else "system"
    brightness = getattr(page, "platform_brightness", None)
    tokens = resolve_for_page(requested, brightness)
    page.theme_mode = {
        "light": ft.ThemeMode.LIGHT,
        "dark": ft.ThemeMode.DARK,
        "system": ft.ThemeMode.SYSTEM,
    }[requested]
    page.theme = _flet_theme(LIGHT)
    page.dark_theme = _flet_theme(DARK)
    page.bgcolor = tokens.bg_base
    return tokens


def sync_tone_colors(mode: str) -> None:
    """Update the shared semantic tone map in place for the active mode."""
    from coco.flet import render

    palette = TONES_LIGHT if mode == "light" else TONES_DARK
    render.TONE_COLORS.update(cast(Any, palette))
    render.set_theme_tokens(LIGHT if mode == "light" else DARK)


__all__ = [
    "DARK",
    "LIGHT",
    "TONES_DARK",
    "TONES_LIGHT",
    "ThemeTokens",
    "apply_page",
    "color_scheme",
    "resolve",
    "resolve_for_page",
    "sync_tone_colors",
    "tint",
]
