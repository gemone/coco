"""The TUI metadata adapter: UiNode / UiTone / UiRole to Rich renderables.

The TUI's capabilities describe what it can draw: text, code and diff are
native; markdown is rendered elsewhere (message blocks); images fall back to
their alt text. This module is the one place that maps shared metadata onto
terminal-specific styles, so the widgets stay free of metadata branching.
"""

from __future__ import annotations

from typing import Any

from coco.api.ui import (
    UiCapabilities,
    UiCode,
    UiDiff,
    UiImage,
    UiNode,
    UiText,
    UiTone,
    tool_view_nodes,
)
from rich.syntax import Syntax
from rich.text import Text

#: What the terminal adapter renders. Images and rich markdown bodies degrade
#: to their plain-text fallbacks.
TUI_CAPABILITIES = UiCapabilities(
    front="tui",
    nodes=frozenset({"text", "markdown", "code", "diff"}),
    mouse=False,
    modal=True,
)

_TONE_STYLES: dict[UiTone, str] = {
    "neutral": "",
    "accent": "cyan",
    "success": "green",
    "warning": "yellow",
    "error": "red",
    "muted": "dim",
}


def tone_style(tone: UiTone, fallback: str = "") -> str:
    return _TONE_STYLES.get(tone, fallback)


def render_node(
    node: UiNode,
    *,
    muted: str = "dim",
    indent: str = "  │ ",
) -> Any:
    """One metadata node as a Rich renderable.

    A code node becomes a highlighted Syntax block; a diff uses the diff
    lexer; text is a plain or muted Text; any unsupported node has already
    been degraded to text by ``tool_view_nodes``.
    """
    if isinstance(node, UiCode):
        return Syntax(
            node.text,
            node.language or "text",
            theme="ansi_dark",
            word_wrap=True,
            line_numbers=False,
            padding=(0, 0, 0, 4),
        )
    if isinstance(node, UiDiff):
        return Syntax(
            node.patch,
            "diff",
            theme="ansi_dark",
            word_wrap=True,
            line_numbers=False,
            padding=(0, 0, 0, 4),
        )
    if isinstance(node, UiImage):
        return Text(f"{indent}{node.fallback()}", style=muted)
    style = muted if node.tone in ("neutral", "muted") or node.format == "markdown" else tone_style(node.tone, muted)
    return Text(node.text, style=style or muted)


def render_tool_body(
    view: Any,
    *,
    muted: str = "dim",
    indent: str = "  │ ",
) -> list[Any] | None:
    """The expanded body renderables for a ToolView with structured content.

    ``None`` means the view has no ``content`` nodes and the caller keeps its
    legacy body/syntax path. Otherwise every node is negotiated against the
    TUI capabilities and rendered.
    """
    content = getattr(view, "content", ())
    if not content:
        return None
    nodes = tool_view_nodes(view, TUI_CAPABILITIES)
    if not nodes:
        return None
    rendered: list[Any] = []
    for node in nodes:
        if isinstance(node, UiText) and node.format != "markdown":
            rendered.extend(Text(f"{indent}{line}", style=muted) for line in node.text.splitlines())
        else:
            rendered.append(render_node(node, muted=muted, indent=indent))
    return rendered
