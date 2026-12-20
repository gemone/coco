"""Transcript blocks for the Flet front.

Each block owns a Flet control tree and the small amount of state a live
update needs (streamed text, fold state, tool result). The controls stay free
of metadata branching: bodies come from :mod:`coco.flet.render`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import flet as ft
from coco.agent.present import FileChange, char_count, duration_text, file_change
from coco.api.models import ImagePart
from coco.api.ui import ToolView, node_fallback
from coco.flet import icons
from coco.flet.render import (
    TONE_COLORS,
    code_block,
    diff_block,
    markdown,
    tone_color,
    tool_body_controls,
)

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
        self.change: FileChange | None = None
        color = tone_color(tone) if tone in TONE_COLORS else TONE_COLORS["warning"]
        self.control = _block_row(
            glyph,
            color,
            ft.Text(text, selectable=True, size=13.5, color=color),
            width,
            on_click=on_click,
        )


def change_notice_block(change: FileChange, *, on_click: Callable[[], None], width: int = 880) -> NoticeBlock:
    block = NoticeBlock(
        f"{change.verb} {change.path} (+{change.added} -{change.removed}) — /changes",
        glyph=icons.symbol("edit"),
        tone="accent",
        width=width,
        on_click=on_click,
    )
    block.change = change
    return block


class ToolBlock:
    """One tool call in the rail, walking running -> done/failed in place."""

    def __init__(
        self,
        tool: str,
        arguments: str = "",
        *,
        call: str | None = None,
        result: str | None = None,
        view: ToolView | None = None,
        code_theme: str = "auto",
        width: int = 880,
        on_toggle: Callable[[ToolBlock], None] | None = None,
    ) -> None:
        self.tool = tool
        self.call_id = call
        self.arguments = arguments
        self.result = result or ""
        self.view = view
        self.expanded = False
        self.selected = False
        self.state = "running"
        self.headline = ""
        self._code_theme = code_theme
        self._width = width
        self._on_toggle = on_toggle
        self._settle(result, view)

        self._gutter = ft.Text(icons.symbol("tool_running"), font_family=_MONO, size=14, color=TONE_COLORS["accent"])
        self._name = ft.Text(tool, font_family=_MONO, size=13, weight=ft.FontWeight.W_600)
        self._headline = ft.Text(
            self.headline,
            font_family=_MONO,
            size=12.5,
            color=ft.Colors.ON_SURFACE_VARIANT,
            expand=True,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._meta = ft.Text("", font_family=_MONO, size=11.5, color=ft.Colors.ON_SURFACE_VARIANT)
        self._detail = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT, visible=False)
        self._body_column = ft.Column(controls=[], spacing=6, visible=False)
        row = ft.Container(
            content=ft.Row(
                controls=[self._gutter, self._name, self._headline, self._meta],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.BASELINE,
            ),
            on_click=lambda _e: self._click(),
        )
        self.control = _block_row(
            "",
            TONE_COLORS["muted"],
            ft.Column([row, self._detail, self._body_column], spacing=4),
            width,
        )
        self._paint()

    def _settle(self, result: str | None, view: ToolView | None) -> None:
        self.result = result or ""
        self.view = view
        if result is None:
            self.state = "running"
        elif view is not None:
            self.state = "failed" if view.failed else "done"
        else:
            self.state = _tool_state(result)
        if view is not None:
            self.headline = view.headline or self.headline
        else:
            self.headline = self.headline or _args_summary(self.arguments)

    def _click(self) -> None:
        if not self.has_detail:
            return
        self.toggle()

    def toggle(self) -> None:
        if not self.has_detail:
            return
        self.expanded = not self.expanded
        self._paint()
        if self._on_toggle is not None:
            self._on_toggle(self)

    def update_running(self) -> None:
        self._settle(None, None)
        self.expanded = False
        self._paint()

    def update_finished(self, result: str, view: ToolView | None = None) -> None:
        self._settle(result, view)
        self._paint()

    def repaint(self) -> None:
        self._paint()

    @property
    def label(self) -> str:
        return self.tool

    @property
    def fold_text(self) -> str:
        if self.view is not None and self.view.content:
            return "\n".join(node_fallback(node) for node in self.view.content)
        if self.view is not None and self.view.body is not None:
            return self.view.body
        return self.result

    @property
    def has_detail(self) -> bool:
        return self.state != "running" and len(self.fold_text.splitlines()) > 1

    @property
    def syntax(self) -> str:
        if self.view is not None and self.view.syntax:
            return self.view.syntax
        if self.tool in ("write_file", "edit_file"):
            return "diff"
        if self.tool == "run_command":
            return "text"
        return ""

    def _meta_text(self) -> str:
        if self.view is not None:
            parts = [part for part in (self.view.meta, duration_text(self.view.duration)) if part]
            meta = " · ".join(parts)
            if not self.has_detail and self.view.detail:
                meta = " · ".join(part for part in (meta, self.view.detail) if part)
            return meta
        if self.result:
            lines = self.result.splitlines()
            if not self.has_detail:
                return lines[0]
            return ""
        return ""

    def _paint(self) -> None:
        colors = {"running": TONE_COLORS["accent"], "done": TONE_COLORS["success"], "failed": TONE_COLORS["error"]}
        glyphs = {
            "running": icons.symbol("tool_running"),
            "done": icons.symbol("tool_done"),
            "failed": icons.symbol("tool_failed"),
        }
        self._gutter.value = glyphs.get(self.state, icons.symbol("tool_running"))
        self._gutter.color = colors.get(self.state, TONE_COLORS["accent"])
        self._name.color = tones = TONE_COLORS["error"] if self.state == "failed" else TONE_COLORS["neutral"]
        del tones
        self._headline.value = self.headline
        meta = self._meta_text()
        self._meta.value = meta
        self._meta.visible = bool(meta)
        self._meta.color = TONE_COLORS["error"] if self.state == "failed" else TONE_COLORS["muted"]
        if self.has_detail:
            summary = self.view.detail if self.view is not None else ""
            count = f"{len(self.fold_text.splitlines())} lines"
            self._detail.value = f"{icons.symbol('detail_prefix')} {summary or count}"
            self._detail.visible = True
        else:
            self._detail.visible = False
        if self.expanded and self.has_detail:
            self._body_column.controls = self._body_controls()
            self._body_column.visible = True
        else:
            self._body_column.visible = False

    def _body_controls(self) -> list[ft.Control]:
        if self.view is not None:
            nodes = tool_body_controls(self.view, code_theme=self._code_theme)
            if nodes is not None:
                return nodes
        text = self.fold_text
        if self.tool == "run_command":
            command = _command_text(self.arguments)
            if command:
                text = f"$ {command}\n{text}"
        lexer = self.syntax
        if lexer == "diff":
            return [diff_block(text)]
        return [code_block(text, lexer or "text", code_theme=self._code_theme)]

    def export_text(self) -> str:
        head = f"{self.tool}  {self.headline}".rstrip()
        if not self.result:
            return head
        body = "\n".join(f"    {line}" for line in self.result.splitlines())
        return f"{head}\n{body}"


def _tool_state(result: str) -> str:
    if result.startswith(("(error:", "(unknown tool:", "(invalid arguments:", "(denied")):
        return "failed"
    return "done"


def _args_summary(arguments: str) -> str:
    if not arguments:
        return ""
    text = " ".join(arguments.split())
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return text[:60]
    if not isinstance(parsed, dict) or not parsed:
        return "" if isinstance(parsed, dict) else text[:60]
    return " ".join(str(next(iter(parsed.values()))).split())[:60]


def _command_text(arguments: str) -> str:
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    command = parsed.get("command")
    return command if isinstance(command, str) else ""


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
    "ToolBlock",
    "UserBlock",
    "change_notice_block",
    "file_change",
    "live_tail",
]
