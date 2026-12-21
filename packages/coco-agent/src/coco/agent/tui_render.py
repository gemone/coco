"""The terminal front's generic resource renderer.

The TUI renders projected views, never panel names or tool names: every
surface and component in the contract maps to one generic renderer here.
Nodes are negotiated against :data:`TUI_CAPABILITIES` by the projection
(unsupported nodes degrade through ``adapt_nodes``) and rendered by node kind;
unknown values fall back to their plain text while keeping their tone.
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from coco.agent.front_kernel import action_hint, node_fallback_text, tone_of
from coco.api.resources import ProjectedView
from coco.api.ui import (
    UiCapabilities,
    UiCode,
    UiDiff,
    UiImage,
    UiText,
    UiTone,
)
from rich.console import Group
from rich.syntax import Syntax
from rich.table import Table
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


def tone_style(tone: str, fallback: str = "") -> str:
    return _TONE_STYLES.get(tone, fallback)  # type: ignore[arg-type]


def plain_text(renderable: Any, *, width: int = 120) -> str:
    """Render one Rich renderable to plain text (used by tests and exports)."""
    from rich.console import Console

    buffer = io.StringIO()
    console = Console(file=buffer, width=width, color_system=None, force_terminal=False)
    console.print(renderable)
    return buffer.getvalue()


def render_node(
    node: Any,
    *,
    muted: str = "dim",
    indent: str = "  │ ",
) -> Any:
    """One metadata node as a Rich renderable.

    A code node becomes a highlighted Syntax block; a diff uses the diff
    lexer; text is a plain or muted Text; an unsupported node degrades to its
    plain fallback and keeps its tone.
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
    if isinstance(node, UiText):
        style = (
            muted
            if node.tone in ("neutral", "muted") or node.format == "markdown"
            else tone_style(node.tone, muted)
        )
        return Text(node.text, style=style or muted)
    return Text(node_fallback_text(node), style=tone_style(tone_of(node), muted) or muted)


def render_nodes(
    nodes: Sequence[Any],
    *,
    muted: str = "dim",
    indent: str = "  │ ",
) -> list[Any]:
    """Every node rendered, with an unsupported value degrading to plain text."""
    rendered: list[Any] = []
    for node in nodes:
        if isinstance(node, UiText) and node.format != "markdown":
            rendered.extend(
                Text(f"{indent}{line}", style=tone_style(node.tone, muted) or muted)
                for line in node.text.splitlines() or [""]
            )
            continue
        rendered.append(render_node(node, muted=muted, indent=indent))
    return rendered


def format_value(value: Any, fmt: str) -> str:
    """Display text for one projected value and its closed format."""
    if value is None:
        return ""
    if fmt == "timestamp":
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(number))
    if fmt == "duration":
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return str(value)
        if seconds < 0.05:
            return ""
        if seconds < 60:
            return f"{seconds:.1f}s"
        minutes, rest = divmod(int(seconds), 60)
        return f"{minutes}:{rest:02d}"
    if fmt == "bytes":
        try:
            size = float(value)
        except (TypeError, ValueError):
            return str(value)
        if size < 1024:
            return f"{int(size)} B"
        return f"{size / 1024:.1f} KB"
    if fmt == "tokens":
        try:
            count = int(value)
        except (TypeError, ValueError):
            return str(value)
        return f"{count / 1000:.1f}k" if count >= 1000 else str(count)
    if isinstance(value, (UiText, UiCode, UiDiff, UiImage)):
        return str(value.fallback())
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (UiText, UiCode, UiDiff, UiImage)) for item in value):
            return " ".join(node_fallback_text(item) for item in value)
        return ", ".join(format_value(item, "plain") for item in value)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@dataclass(frozen=True, slots=True)
class RowPresentation:
    """One list row after projection: identity, cells and local selection."""

    namespace: str
    name: str
    uid: str
    current: bool
    cells: tuple[Mapping[str, Any], ...]

    def matches(self, needle: str) -> bool:
        if not needle:
            return True
        lowered = needle.lower()
        return any(
            lowered in format_value(cell.get("value"), str(cell.get("format", "plain"))).lower()
            for cell in self.cells
        )


def list_rows(view: ProjectedView, search: str = "") -> tuple[RowPresentation, ...]:
    """Rows of a projected ``list`` view, filtered by the local search text."""
    rows: list[RowPresentation] = []
    for row in view.data.get("rows", ()):
        cells = tuple(dict(cell) for cell in row.get("cells", ()))
        presentation = RowPresentation(
            namespace=str(row.get("namespace", "")),
            name=str(row.get("name", "")),
            uid=str(row.get("uid", "")),
            current=bool(row.get("current", False)),
            cells=cells,
        )
        if presentation.matches(search):
            rows.append(presentation)
    return tuple(rows)


def render_list(view: ProjectedView, *, keys: Mapping[str, str] | None = None, search: str = "") -> Any:
    """A generic list surface: title, columns and filtered rows."""
    del keys
    table = Table(title=str(view.data.get("title", "")), show_lines=False)
    for column in view.data.get("columns", ()):
        table.add_column(str(column.get("label", "")))
    for row in list_rows(view, search):
        values = [
            format_value(cell.get("value"), str(cell.get("format", "plain")))
            for cell in row.cells
        ]
        if row.current:
            values = [f"● {value}" for value in values]
        table.add_row(*values)
    if not list_rows(view, search):
        empty = str(view.data.get("empty", ""))
        return Group(Text(str(view.data.get("title", "")), style="bold"), Text(empty, style="dim"))
    return table


def form_fields(view: ProjectedView) -> tuple[Mapping[str, Any], ...]:
    return tuple(dict(field) for field in view.data.get("fields", ()))


def render_form(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    values: Mapping[str, str] | None = None,
    error: str = "",
) -> Any:
    """A generic form: fields, prefilled values, the submit action and error."""
    lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style="bold")]
    body = view.data.get("body")
    if body:
        lines.append(Text(str(body)))
    for field in form_fields(view):
        name = str(field.get("name", ""))
        value = (values or {}).get(name, str(field.get("default", "") or ""))
        shown = "•" * len(value) if field.get("secret") else value
        label = str(field.get("label", name))
        placeholder = str(field.get("placeholder", ""))
        lines.append(
            Text(
                f"{label}: {shown or placeholder}",
                style="red" if field.get("required") and not value else "",
            )
        )
    submit = view.data.get("submit_action")
    if isinstance(submit, Mapping):
        lines.append(Text(f"[{action_hint(submit, keys or {})}]", style="cyan"))
    if error:
        lines.append(Text(error, style="red"))
    return Group(*lines)


def render_bar(view: ProjectedView, *, keys: Mapping[str, str] | None = None) -> Any:
    """A generic docked bar: question, body and action buttons with hints."""
    lines: list[Any] = []
    question = str(view.data.get("question", "") or view.title)
    if question:
        lines.append(Text(question, style="bold"))
    body = view.data.get("body")
    if body:
        lines.append(Text(str(body)))
    actions = [
        Text(f" {action_hint(action, keys or {})} ", style=tone_style(str(action.get("tone", "neutral"))) or "")
        for action in view.data.get("actions", ())
        if isinstance(action, Mapping)
    ]
    if actions:
        lines.append(Text(" ").join(actions))
    return Group(*lines)


def render_detail_sections(view: ProjectedView) -> tuple[Mapping[str, Any], ...]:
    sections: list[Mapping[str, Any]] = []
    for section in view.data.get("sections", ()):
        fields = [
            {
                "label": str(field.get("label", "")),
                "value": field.get("value"),
                "format": str(field.get("format", "plain")),
                "tone": field.get("tone", "neutral"),
            }
            for field in section.get("fields", ())
        ]
        sections.append(
            {"title": str(section.get("title", "")), "fields": tuple(fields)}
        )
    return tuple(sections)


def render_detail(view: ProjectedView, *, keys: Mapping[str, str] | None = None) -> Any:
    del keys
    lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style="bold")]
    for section in render_detail_sections(view):
        if section["title"]:
            lines.append(Text(str(section["title"]), style="cyan"))
        for field in section["fields"]:
            value = format_value(field["value"], field["format"])
            style = tone_style(str(field.get("tone", "neutral"))) or ""
            lines.append(Text(f"{field['label']}: {value}", style=style))
    return Group(*lines)


def render_inline(view: ProjectedView, *, keys: Mapping[str, str] | None = None) -> Any:
    """A generic inline record: headline, meta, body nodes, duration/syntax."""
    del keys
    tone = str(view.data.get("tone", "neutral"))
    role = str(view.data.get("role", ""))
    headline = str(view.data.get("headline", ""))
    meta_parts = [str(view.data.get("meta", "") or "")]
    duration = view.data.get("duration")
    if duration is not None:
        shown = format_value(duration, "duration")
        if shown:
            meta_parts.append(shown)
    meta = " · ".join(part for part in meta_parts if part)
    detail = str(view.data.get("detail", ""))
    failed = bool(view.data.get("failed", False))
    style = "red" if failed else (tone_style(tone) or "")
    lines: list[Any] = [Text(f"{role + ' ' if role else ''}{headline}", style=style)]
    if meta:
        lines.append(Text(f"  {meta}", style="dim"))
    if detail:
        lines.append(Text(f"  {detail}", style="dim"))
    body = view.data.get("body")
    if body:
        nodes = body if isinstance(body, (list, tuple)) else [body]
        lines.extend(render_nodes(nodes))
    return Group(*lines)


def render_status(view: ProjectedView, *, keys: Mapping[str, str] | None = None) -> Any:
    del keys
    label = str(view.data.get("label", ""))
    value = format_value(view.data.get("value"), "plain")
    tone = str(view.data.get("tone", "neutral"))
    style = tone_style(tone) or ""
    return Text(f"{label} {value}".strip(), style=style)


def inspector_fields(view: ProjectedView) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        {
            "label": str(field.get("label", "")),
            "value": field.get("value"),
            "format": str(field.get("format", "plain")),
            "tone": field.get("tone", "neutral"),
        }
        for field in view.data.get("fields", ())
    )


def render_inspector(view: ProjectedView, *, keys: Mapping[str, str] | None = None) -> Any:
    del keys
    lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style="bold")]
    lines.extend(
        Text(
            f"{field['label']}: {format_value(field['value'], field['format'])}",
            style=tone_style(str(field.get("tone", "neutral"))) or "",
        )
        for field in inspector_fields(view)
    )
    lines.extend(
        Text(format_value(table, "plain"))
        for table in view.data.get("tables", ())
    )
    nodes = view.data.get("nodes") or ()
    lines.extend(render_nodes(nodes))
    return Group(*lines)


def render_inbox(view: ProjectedView, *, keys: Mapping[str, str] | None = None) -> Any:
    lines: list[Any] = [
        Text(f"{view.data.get('category', '')}: {view.data.get('title', '')}", style="bold"),
    ]
    summary = str(view.data.get("summary", ""))
    detail = str(view.data.get("detail", ""))
    if summary:
        lines.append(Text(summary))
    if detail and detail != summary:
        lines.append(Text(detail, style="dim"))
    actions = [
        Text(f" {action_hint(action, keys or {})} ", style=tone_style(str(action.get("tone", "neutral"))) or "")
        for action in view.data.get("actions", ())
        if isinstance(action, Mapping)
    ]
    if actions:
        lines.append(Text(" ").join(actions))
    return Group(*lines)


def render_view(view: ProjectedView, *, keys: Mapping[str, str] | None = None, search: str = "") -> Any:
    """Render any projected component through its generic TUI renderer."""
    component = view.component
    if component == "list":
        return render_list(view, keys=keys, search=search)
    if component == "form":
        return render_form(view, keys=keys)
    if component == "detail":
        return render_detail(view, keys=keys)
    if component == "bar":
        return render_bar(view, keys=keys)
    if component == "inline":
        return render_inline(view, keys=keys)
    if component == "status":
        return render_status(view, keys=keys)
    if component == "inspector":
        return render_inspector(view, keys=keys)
    if component == "inbox":
        return render_inbox(view, keys=keys)
    return Text(str(view.title))


__all__ = [
    "TUI_CAPABILITIES",
    "RowPresentation",
    "form_fields",
    "format_value",
    "inspector_fields",
    "list_rows",
    "render_bar",
    "render_detail",
    "render_form",
    "render_inbox",
    "render_inline",
    "render_inspector",
    "render_list",
    "render_node",
    "render_nodes",
    "render_status",
    "render_view",
    "tone_style",
]
