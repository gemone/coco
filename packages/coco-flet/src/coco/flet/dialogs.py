"""High-level dialog surfaces built on the low-level :func:`widgets.dialog`.

Views describe the dialog semantically (options, form, info, menu, alert) and
pass a :class:`DialogBounds`; this module owns responsive width/height,
workspace inset padding, scroll behavior, title styling and standard actions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import flet as ft
from coco.flet import widgets


@dataclass(frozen=True, slots=True)
class DialogBounds:
    """Responsive sizing policy for dialogs in the current workspace layout."""

    tokens: Any
    inset: ft.Padding
    width: Callable[[int], int]
    height: Callable[[int], int]

    def fit_width(self, preferred: int) -> int:
        return self.width(preferred)

    def fit_height(self, preferred: int) -> int:
        return self.height(preferred)


def _body(
    bounds: DialogBounds,
    content: ft.Control,
    preferred_width: int,
    preferred_height: int | None,
    *,
    padding: ft.Padding | None = None,
) -> ft.Container:
    return ft.Container(
        content=content,
        width=bounds.fit_width(preferred_width),
        height=bounds.fit_height(preferred_height) if preferred_height is not None else None,
        padding=padding,
    )


def alert(
    bounds: DialogBounds,
    *,
    title: str,
    content: ft.Control,
    actions: Sequence[ft.Control] = (),
    preferred_width: int = 520,
    preferred_height: int | None = None,
    wrap: bool = True,
    body_padding: ft.Padding | None = None,
    on_dismiss: Callable[[], Any] | None = None,
) -> ft.AlertDialog:
    """The base flat surface dialog; ``wrap`` sizes arbitrary content."""
    body = (
        _body(bounds, content, preferred_width, preferred_height, padding=body_padding)
        if wrap
        else content
    )
    return widgets.dialog(
        title,
        body,
        list(actions),
        bounds.tokens,
        inset=bounds.inset,
        on_dismiss=on_dismiss,
    )


def _close_action(bounds: DialogBounds, on_close: Callable[[], Any], label: str = "close") -> ft.Control:
    return widgets.flat_button(label, on_close, bounds.tokens, compact=True)


def options(
    bounds: DialogBounds,
    *,
    title: str,
    content: ft.Control,
    on_close: Callable[[], Any],
    preferred_width: int = 480,
    preferred_height: int | None = None,
) -> ft.AlertDialog:
    """An option list dialog with a single close action."""
    return alert(
        bounds,
        title=title,
        content=content,
        actions=[_close_action(bounds, on_close)],
        preferred_width=preferred_width,
        preferred_height=preferred_height,
        on_dismiss=on_close,
    )


def form(
    bounds: DialogBounds,
    *,
    title: str,
    content: ft.Control,
    on_cancel: Callable[[], Any],
    on_save: Callable[[], Any],
    preferred_width: int = 460,
) -> ft.AlertDialog:
    """A form dialog with cancel/save actions."""
    return alert(
        bounds,
        title=title,
        content=content,
        actions=[
            _close_action(bounds, on_cancel, "cancel"),
            widgets.flat_button("save", on_save, bounds.tokens, primary=True, compact=True),
        ],
        preferred_width=preferred_width,
        on_dismiss=on_cancel,
    )


def info(
    bounds: DialogBounds,
    *,
    title: str,
    content: ft.Control,
    on_close: Callable[[], Any],
    preferred_width: int = 520,
) -> ft.AlertDialog:
    return options(
        bounds,
        title=title,
        content=content,
        on_close=on_close,
        preferred_width=preferred_width,
    )


def menu(
    bounds: DialogBounds,
    *,
    title: str,
    content: ft.Control,
    on_close: Callable[[], Any],
    preferred_width: int = 320,
) -> ft.AlertDialog:
    return options(
        bounds,
        title=title,
        content=content,
        on_close=on_close,
        preferred_width=preferred_width,
    )


__all__ = ["DialogBounds", "alert", "form", "info", "menu", "options"]
