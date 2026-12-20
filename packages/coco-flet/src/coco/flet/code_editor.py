"""Flet wrapper for the coco code editor Flutter extension.

The Dart widget is shipped by the ``coco-flet-editor`` extension package as
``flutter/coco_editor``.  It is a lightweight single ``TextField`` with syntax
highlighting, line numbers, soft wrap, an inline note card below the selection
and a right-click "Add note" action.
"""

from dataclasses import field
from enum import Enum

import flet as ft

DEFAULT_EDITOR_LABELS: dict[str, str] = {
    "add_note_tooltip": "添加笔记 (Ctrl+Alt+N)",
    "note_chip": "笔记",
    "add_note_hint": "添加笔记 · Ctrl+Alt+N",
    "note_heading": "笔记 · {line}",
    "note_hint": "写笔记…",
    "note_validation": "请输入笔记内容",
    "cancel": "取消",
    "save_note": "保存笔记",
    "save_send": "保存并发送",
    "add_note": "添加笔记",
}

__all__ = [
    "DEFAULT_EDITOR_LABELS",
    "CodeEditor",
    "CodeLanguage",
    "CodeTheme",
    "CustomCodeTheme",
    "GutterStyle",
    "Issue",
    "IssueType",
    "NoteMarker",
]


class CodeLanguage(Enum):
    """Syntax highlighting language identifiers (highlight.js names)."""

    CS = "cs"
    BASH = "bash"
    CSS = "css"
    CPP = "cpp"
    DART = "dart"
    GO = "go"
    JAVA = "java"
    JAVASCRIPT = "javascript"
    JSON = "json"
    KOTLIN = "kotlin"
    LUA = "lua"
    MARKDOWN = "markdown"
    PERL = "perl"
    PHP = "php"
    PLAINTEXT = "plaintext"
    PYTHON = "python"
    R = "r"
    RUBY = "ruby"
    RUST = "rust"
    SCALA = "scala"
    SQL = "sql"
    SWIFT = "swift"
    TYPESCRIPT = "typescript"
    XML = "xml"
    YAML = "yaml"


CodeTheme = str
"""A built-in highlight.js theme name (kept for API compatibility)."""

CustomCodeTheme = ft.MarkdownCustomCodeTheme
"""Per-token text styles carried to the Dart highlighter."""


@ft.value
class GutterStyle:
    """Appearance and layout of the line-number gutter."""

    text_style: ft.TextStyle | None = None
    background_color: ft.ColorValue | None = None
    width: ft.Number | None = None
    margin: ft.Number | None = None
    show_errors: bool = True
    show_folding_handles: bool = False
    show_line_numbers: bool = True


class IssueType(Enum):
    """Severity level of a gutter diagnostic marker."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@ft.value
class Issue:
    """One diagnostic marker displayed in the editor gutter."""

    line: int = 0
    """0-indexed line number."""

    message: str = ""
    type: IssueType | None = None
    suggestion: str | None = None
    url: str | None = None


@ft.value
class NoteMarker:
    """One inline note anchored to a line or selection in the editor."""

    id: str = ""
    line: int = 1
    end_line: int = 1
    note: str = ""
    quoted: str = ""
    selected: bool = False


@ft.control("CocoCodeEditor")
class CodeEditor(ft.LayoutControl):
    """Editable code view backed by the bundled ``coco_editor`` extension."""

    language: CodeLanguage | None = None
    code_theme: CustomCodeTheme | None = None
    text_style: ft.TextStyle | None = None
    padding: ft.PaddingValue | None = None
    value: str | None = None
    selection: ft.TextSelection | None = None
    gutter_style: GutterStyle | None = None
    issues: list[Issue] = field(default_factory=list)
    notes: list[NoteMarker] = field(default_factory=list)
    labels: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_EDITOR_LABELS)
    )
    read_only: bool | None = False
    autofocus: bool | None = False
    wrap: bool | None = True
    on_change: ft.ControlEventHandler[CodeEditor] | None = None
    on_selection_change: ft.EventHandler[ft.TextSelectionChangeEvent[CodeEditor]] | None = None
    on_note_submit: ft.ControlEventHandler[CodeEditor] | None = None
    on_focus: ft.ControlEventHandler[CodeEditor] | None = None
    on_blur: ft.ControlEventHandler[CodeEditor] | None = None

    async def focus(self) -> None:
        """Request focus for the editor."""
        await self._invoke_method("focus")

    async def open_note(self) -> None:
        """Open the inline note card for the current selection or caret."""
        await self._invoke_method("open_note")

    async def reveal(self, selection: ft.TextSelection) -> None:
        """Select and focus the given range, scrolling the caret into view."""
        affinity = selection.affinity
        affinity_value = getattr(affinity, "value", str(affinity))
        await self._invoke_method(
            "reveal",
            {
                "selection": {
                    "base_offset": int(selection.base_offset),
                    "extent_offset": int(selection.extent_offset),
                    "affinity": affinity_value,
                    "directional": bool(selection.directional),
                }
            },
        )
