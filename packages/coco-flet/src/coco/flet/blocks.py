"""Transcript blocks for the Flet front.

Each block owns a Flet control tree and the small amount of state a live
update needs (streamed text, fold state, tool result). The controls stay free
of metadata branching: bodies come from :mod:`coco.flet.render`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import flet as ft
from coco.agent.present import char_count
from coco.api.models import ImagePart
from coco.flet import icons
from coco.flet.render import TONE_COLORS, markdown, tone_color

_MONO = "monospace"
_LIVE_TAIL = 12_000
_LIVE_TAIL_MARK = "…\n\n"


def live_tail(text: str) -> str:
    if len(text) <= _LIVE_TAIL:
        return text
    return _LIVE_TAIL_MARK + text[-_LIVE_TAIL:]


def _centered(content: ft.Control, width: int) -> ft.Row:
    del width
    return ft.Row(
        controls=[ft.Container(content=content, expand=True)],
        spacing=0,
    )


def _block_row(
    glyph: str,
    glyph_color: Any,
    content: ft.Control,
    width: int,
    *,
    on_click: Callable[[], None] | None = None,
) -> ft.Row:
    row = ft.Row(
        controls=[
            ft.Container(
                content=ft.Text(glyph, font_family=_MONO, size=14, color=glyph_color),
                width=18,
                padding=ft.Padding.only(top=2),
            ),
            ft.Container(content=content, expand=True),
        ],
        spacing=10,
        vertical_alignment=ft.CrossAxisAlignment.START,
    )
    inner: ft.Control = ft.Container(content=row, on_click=(lambda _e: on_click()) if on_click else None)
    return _centered(inner, width)


def _totals(images: Sequence[ImagePart], size: Callable[[ImagePart], int] | None = None) -> str:
    parts = []
    for image in images:
        size_value = size(image) if size is not None else len(image.data) * 3 // 4
        parts.append(f"{image.name or 'image'} · {_human_size(size_value)}")
    return ", ".join(parts)


def _human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


class UserBlock:
    def __init__(
        self,
        text: str,
        *,
        images: Sequence[ImagePart] = (),
        width: int = 880,
    ) -> None:
        self.text = text
        self.images = tuple(images)
        children: list[ft.Control] = [
            ft.Text(text, selectable=True, size=13.5, color=ft.Colors.ON_SURFACE)
        ]
        if images:
            chips: list[ft.Control] = [
                ft.Container(
                    content=ft.Text(
                        f"{image.name or 'image'} · {_human_size(len(image.data) * 3 // 4)}",
                        size=11.5,
                        color=ft.Colors.ON_SURFACE_VARIANT,
                    ),
                    bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
                    border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                    border_radius=6,
                    padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                )
                for image in images
            ]
            children.append(ft.Row(controls=chips, wrap=True, spacing=6))
        self.control = _block_row(
            icons.symbol("user"), TONE_COLORS["accent"], ft.Column(children, spacing=6), width
        )


class AgentBlock:
    """A streamed reply block; the authoritative finish replaces the text."""

    def __init__(self, *, code_theme: str = "auto", width: int = 880) -> None:
        self._code_theme = code_theme
        self._text = ""
        self._md = markdown("", code_theme=code_theme)
        self._caret = ft.Text("▍", color=TONE_COLORS["accent"], size=14)
        self._column = ft.Column(
            controls=[self._md, self._caret],
            spacing=4,
        )
        self.control = _block_row("", TONE_COLORS["muted"], self._column, width)

    @property
    def text(self) -> str:
        return self._text

    def extend(self, chunk: str) -> None:
        self._text += chunk

    def repaint(self) -> None:
        self._md.value = live_tail(self._text)
        self._caret.visible = True

    def finalize(self, text: str) -> None:
        self._text = text or self._text
        self._md.value = self._text
        self._caret.visible = False

    def set_streaming(self, streaming: bool) -> None:
        self._caret.visible = streaming

    def close(self) -> None:
        self._caret.visible = False


class ReasoningBlock:
    """A collapsible thinking block rendered as plain muted text."""

    def __init__(
        self,
        *,
        on_toggle: Callable[[ReasoningBlock], None] | None = None,
        width: int = 880,
    ) -> None:
        self.result = ""
        self.expanded = False
        self.selected = False
        self._on_toggle = on_toggle
        self._chev = ft.Text(icons.symbol("reasoning"), size=11, color=ft.Colors.ON_SURFACE_VARIANT)
        self._label = ft.Text("thinking", size=13, color=ft.Colors.ON_SURFACE_VARIANT)
        self._summary = ft.Text("", size=13, color=ft.Colors.ON_SURFACE_VARIANT)
        self._body = ft.Text(
            "",
            selectable=True,
            size=13,
            color=ft.Colors.ON_SURFACE_VARIANT,
            visible=False,
        )
        header = ft.Container(
            content=ft.Row(
                controls=[self._chev, self._label, self._summary],
                spacing=6,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            on_click=lambda _e: self._click(),
        )
        self.control = _block_row(
            "",
            TONE_COLORS["muted"],
            ft.Column([header, self._body], spacing=4),
            width,
        )

    def extend(self, chunk: str) -> None:
        self.result += chunk

    def collapse(self) -> None:
        self.expanded = False
        self._summary.value = f"{icons.symbol('hidden')} {char_count(len(self.result))} chars"
        self._body.visible = False
        self._chev.value = icons.symbol("reasoning")

    def toggle(self) -> None:
        self.expanded = not self.expanded
        self._body.value = self.result
        self._body.visible = self.expanded
        self._chev.value = icons.symbol("folder_open" if self.expanded else "folder_closed")
        if self._on_toggle is not None:
            self._on_toggle(self)

    def _click(self) -> None:
        self.toggle()

    @property
    def label(self) -> str:
        return "thinking"

    @property
    def fold_text(self) -> str:
        return self.result

    @property
    def has_detail(self) -> bool:
        return len(self.result.splitlines()) > 1 or len(self.result) > 0


class NoticeBlock:
    def __init__(
        self,
        text: str,
        *,
        glyph: str = icons.symbol("warning"),
        tone: str = "warning",
        width: int = 880,
        on_click: Callable[[], None] | None = None,
    ) -> None:
        self.text = text
        color = tone_color(tone) if tone in TONE_COLORS else TONE_COLORS["warning"]
        self.control = _block_row(
            glyph,
            color,
            ft.Text(text, selectable=True, size=13.5, color=color),
            width,
            on_click=on_click,
        )


class ThinkingRow:
    """The in-place status row at the transcript tail while thinking."""

    def __init__(self, width: int = 880) -> None:
        self._spinner = ft.ProgressRing(width=12, height=12, stroke_width=1.6, color=TONE_COLORS["accent"])
        self._label = ft.Text("thinking", size=12.5, color=ft.Colors.ON_SURFACE_VARIANT)
        self._right = ft.Text("", font_family=_MONO, size=11.5, color=ft.Colors.ON_SURFACE_VARIANT)
        self.control = _centered(
            ft.Container(
                content=ft.Row(
                    controls=[self._spinner, self._label, ft.Container(expand=True), self._right],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                padding=ft.Padding.only(left=28, top=2, bottom=8),
            ),
            width,
        )

    def update(self, elapsed: str, tokens: int) -> None:
        self._right.value = f"{elapsed} · {char_count(tokens)} tok" if tokens else elapsed


__all__ = [
    "AgentBlock",
    "NoticeBlock",
    "ReasoningBlock",
    "ThinkingRow",
    "UserBlock",
    "live_tail",
]
