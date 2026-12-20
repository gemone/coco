"""Semantic icon and glyph vocabulary shared by Flet views.

Views refer to icon roles (``inbox``, ``warning``, ``file``, ``split`` ...)
instead of repeating Unicode symbols or Material icon constants.  Keeping the
glyphs and tones in one table makes state rendering and icon buttons consistent
across the shell, transcript, editor and dialogs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import flet as ft


@dataclass(frozen=True, slots=True)
class Glyph:
    symbol: str
    tone: str = "muted"


GLYPHS: dict[str, Glyph] = {
    # Shell / app chrome.
    "brand": Glyph("\u276f", "accent"),
    "search": Glyph("\u2315", "muted"),
    "inbox": Glyph("\u25a4", "muted"),
    "inbox_active": Glyph("\u25ce", "accent"),
    "model": Glyph("\u25c8", "muted"),
    "dragging": Glyph("\u22ee\u22ee", "muted"),
    "more": Glyph("\u22ef", "muted"),
    "add": Glyph("+", "muted"),
    "close": Glyph("\u2715", "muted"),
    "chevron_right": Glyph("\u203a", "muted"),
    "chevron_down": Glyph("\u25be", "muted"),
    "chevron_right_small": Glyph("\u25b8", "muted"),
    "project": Glyph("\u25c6", "accent"),
    "hidden": Glyph("\u00b7", "muted"),
    # Session states.
    "idle": Glyph("\u25cb", "muted"),
    "running": Glyph("\u25cf", "ok"),
    "waiting": Glyph("\u26a0", "warn"),
    "failed": Glyph("\u2715", "error"),
    "exited": Glyph("\u25c7", "muted"),
    # Files / editor.
    "folder_open": Glyph("\u25be", "muted"),
    "folder_closed": Glyph("\u25b8", "muted"),
    "file": Glyph("\u00b7", "muted"),
    "edit": Glyph("\u270e", "accent"),
    "model_star": Glyph("\u2733", "warn"),
    "context_ring": Glyph("\u25ef", "muted"),
    "dirty": Glyph("\u25cf", "warn"),
    # Status and attention.
    "warning": Glyph("\u26a0", "warn"),
    "error": Glyph("\u2715", "error"),
    "success": Glyph("\u2713", "ok"),
    "live": Glyph("\u25cf", "ok"),
    "user": Glyph("\u276f", "accent"),
    "reasoning": Glyph("\u25b8", "muted"),
    "tool_running": Glyph("\u25b8", "accent"),
    "tool_done": Glyph("\u25cf", "success"),
    "tool_failed": Glyph("\u2715", "error"),
    "notice": Glyph("\u00b7", "muted"),
    "detail_prefix": Glyph("\u2502", "muted"),
    # Palette / menu rows.
    "command": Glyph("/", "muted"),
    "palette_project": Glyph("\u25b8", "muted"),
    "palette_session": Glyph("\u25cf", "muted"),
    "palette_other": Glyph("\u2022", "muted"),
}

#: Material icons used by icon buttons and action controls.
MATERIAL_ICONS: dict[str, Any] = {
    "sidebar": ft.Icons.VIEW_SIDEBAR,
    "more": ft.Icons.MORE_VERT,
    "close": ft.Icons.CLOSE,
    "add": ft.Icons.ADD,
    "refresh": ft.Icons.REFRESH,
    "split": ft.Icons.VERTICAL_SPLIT,
    "send": ft.Icons.SEND,
    "stop": ft.Icons.STOP,
    "attach": ft.Icons.ATTACH_FILE,
    "copy": ft.Icons.CONTENT_COPY,
    "shield": ft.Icons.SHIELD_OUTLINED,
    "mic": ft.Icons.MIC_NONE,
    "arrow_up": ft.Icons.ARROW_UPWARD,
    "computer": ft.Icons.COMPUTER,
    "folder": ft.Icons.FOLDER_OUTLINED,
    "branch": ft.Icons.CALL_SPLIT,
    "image": ft.Icons.IMAGE_OUTLINED,
    "new_file": ft.Icons.NOTE_ADD_OUTLINED,
    "new_folder": ft.Icons.CREATE_NEW_FOLDER_OUTLINED,
    "rename": ft.Icons.DRIVE_FILE_RENAME_OUTLINE,
    "delete": ft.Icons.DELETE_OUTLINE,
    "search": ft.Icons.SEARCH,
    "inbox": ft.Icons.INBOX_OUTLINED,
    "chevron_down": ft.Icons.EXPAND_MORE,
}

#: Runtime/inbox states to (glyph role, token tone).
STATE_GLYPHS: dict[str, tuple[str, str]] = {
    "idle": ("idle", "muted"),
    "starting": ("running", "accent"),
    "running": ("running", "ok"),
    "waiting": ("waiting", "warn"),
    "failed": ("failed", "error"),
    "exited": ("exited", "muted"),
}

_TONE_FIELDS = {
    "accent": "accent",
    "ok": "ok",
    "success": "ok",
    "warn": "warn",
    "warning": "warn",
    "error": "error",
    "muted": "text_secondary",
    "neutral": "text_primary",
    "tertiary": "text_tertiary",
}


def symbol(name: str) -> str:
    """The raw glyph text for a semantic icon name."""
    return GLYPHS.get(name, GLYPHS["hidden"]).symbol


def tone_color(tokens: Any, tone: str) -> Any:
    """Resolve a semantic tone name to a token color."""
    field = _TONE_FIELDS.get(tone, "text_secondary")
    return getattr(tokens, field, tokens.text_secondary)


def glyph(
    name: str,
    *,
    size: float = 12,
    color: Any = None,
    tokens: Any = None,
    width: float | None = None,
    font_family: str | None = None,
    **kwargs: Any,
) -> ft.Text:
    """A semantic text glyph as a Flet Text control."""
    spec = GLYPHS.get(name, GLYPHS["hidden"])
    if color is None:
        color = tone_color(tokens, spec.tone) if tokens is not None else None
    if width is not None:
        kwargs["width"] = width
    if font_family is not None:
        kwargs["font_family"] = font_family
    return ft.Text(spec.symbol, size=size, color=color, **kwargs)


def material(name: str | Any) -> Any:
    """Resolve a semantic icon name (or pass through a Flet icon)."""
    if isinstance(name, str):
        return MATERIAL_ICONS.get(name, ft.Icons.CIRCLE)
    return name


def material_icon(
    name: str | Any,
    *,
    size: float = 15,
    color: Any = None,
    **kwargs: Any,
) -> ft.Icon:
    return ft.Icon(material(name), size=size, color=color, **kwargs)


def state_glyph(state: str) -> tuple[str, str]:
    """The glyph role and tone name for a runtime state."""
    return STATE_GLYPHS.get(state, STATE_GLYPHS["idle"])


def state_glyph_text(state: str, tokens: Any, *, size: float = 12, width: float | None = None) -> ft.Text:
    """A state glyph Text control colored from the current tokens."""
    role, _tone = state_glyph(state)
    return glyph(role, size=size, tokens=tokens, width=width)


__all__ = [
    "GLYPHS",
    "MATERIAL_ICONS",
    "STATE_GLYPHS",
    "Glyph",
    "glyph",
    "material",
    "material_icon",
    "state_glyph",
    "state_glyph_text",
    "symbol",
    "tone_color",
]
