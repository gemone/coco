"""The terminal front's generic resource renderer.

The TUI renders views projected from the terminal manifest over plain resource
fields: every surface and component maps to one generic renderer here.
Formatting follows the manifest's closed format names; body text renders as
plain, markdown, diff or code according to its format. Every style comes from
the resolved :class:`coco.agent.tui_theme.Theme`.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from coco.agent.front_kernel import action_hint
from coco.agent.present import format_value
from coco.agent.presentation import BODY_FORMATS, SCALAR_FORMATS, ProjectedView
from coco.agent.tui_theme import Theme, default_theme, syntax_for
from rich.console import Group
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text


#: Glyph marking a list row's current resource or the overlay selection.
_ROW_MARKER = "●"


def tone_style(tone: str, fallback: str = "", *, theme: Theme | None = None) -> str:
    """The theme's Rich style for one semantic tone."""
    chosen = default_theme() if theme is None else theme
    if chosen.plain:
        fallback = ""
    return chosen.tone(tone, fallback)


def plain_text(renderable: Any, *, width: int = 120) -> str:
    """Render one Rich renderable to plain text (used by tests and exports)."""
    from rich.console import Console

    buffer = io.StringIO()
    console = Console(file=buffer, width=width, color_system=None, force_terminal=False)
    console.print(renderable)
    return buffer.getvalue()


def render_body(
    value: Any,
    fmt: str = "plain",
    *,
    syntax: str = "",
    muted: str | None = None,
    indent: str = "  │ ",
    theme: Theme | None = None,
) -> list[Any]:
    """Render a body string in its closed manifest format.

    ``diff`` becomes a diff-highlighted block, ``code`` is highlighted in the
    separate ``syntax`` language (``diff`` selects the diff lexer too),
    ``markdown`` is kept as text and ``plain`` splits into indented lines.
    """
    if value is None or value == "":
        return []
    chosen = default_theme() if theme is None else theme
    text = str(value)
    language = syntax.strip()
    style = muted if muted is not None and not chosen.plain else chosen.tone("muted")
    syntax_theme = syntax_for(chosen)
    if fmt == "diff" or language == "diff":
        return [
            Syntax(
                text,
                "diff",
                theme=syntax_theme,
                word_wrap=True,
                line_numbers=False,
                padding=(0, 0, 0, 4),
            )
        ]
    if fmt == "markdown":
        return [Text(text, style=style)]
    if fmt == "code":
        return [
            Syntax(
                text,
                language or "text",
                theme=syntax_theme,
                word_wrap=True,
                line_numbers=False,
                padding=(0, 0, 0, 4),
            )
        ]
    if fmt and fmt != "plain":
        # Compatibility for a direct language name in a caller's format.
        return [
            Syntax(
                text,
                fmt,
                theme=syntax_theme,
                word_wrap=True,
                line_numbers=False,
                padding=(0, 0, 0, 4),
            )
        ]
    return [Text(f"{indent}{line}", style=style) for line in text.splitlines() or [""]]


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


def render_list(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    search: str = "",
    selected: int | None = None,
    actions: Sequence[Mapping[str, Any]] | None = None,
    selected_action: int | None = None,
    theme: Theme | None = None,
) -> Any:
    """A generic list surface: title, columns and filtered rows.

    With ``selected`` set, that filtered row carries the single ``●``
    selection marker on its first cell; otherwise the ``current`` resource
    row carries it. ``actions`` renders an action bar below the rows, with
    ``selected_action`` marking the entry Tab selected.
    """
    chosen = default_theme() if theme is None else theme
    table = Table(title=str(view.data.get("title", "")), show_lines=False)
    for column in view.data.get("columns", ()):
        table.add_column(str(column.get("label", "")))
    rows = list_rows(view, search)
    for index, row in enumerate(rows):
        values = [format_value(cell.get("value"), str(cell.get("format", "plain"))) for cell in row.cells]
        marked = index == selected if selected is not None else row.current
        if marked and values:
            values[0] = f"{_ROW_MARKER} {values[0]}"
        style = chosen.tone("accent") if index == selected else ""
        table.add_row(*values, style=style)
    action_list = tuple(
        action
        for action in (
            actions
            if actions is not None
            else (view.data.get("actions") or view.data.get("kind_actions") or ())
        )
        if isinstance(action, Mapping)
    )
    if not rows:
        empty = str(view.data.get("empty", ""))
        parts: list[Any] = [
            Text(str(view.data.get("title", "")), style=chosen.emphasis),
            Text(empty, style=chosen.tone("muted")),
        ]
    else:
        parts = [table]
    if action_list:
        buttons = [
            Text(
                f"[{action_hint(action, keys or {})}]",
                style=(
                    chosen.with_attrs(
                        str(action.get("tone", "neutral")), "bold"
                    )
                    if index == selected_action
                    else tone_style(str(action.get("tone", "neutral")), theme=chosen)
                ),
            )
            for index, action in enumerate(action_list)
        ]
        parts.append(Text(" ").join(buttons))
    if len(parts) == 1:
        return parts[0]
    return Group(*parts)


def form_fields(view: ProjectedView) -> tuple[Mapping[str, Any], ...]:
    return tuple(dict(field) for field in view.data.get("fields", ()))


def render_form(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    values: Mapping[str, str] | None = None,
    error: str = "",
    theme: Theme | None = None,
) -> Any:
    """A generic form: fields, prefilled values, the submit action and error."""
    chosen = default_theme() if theme is None else theme
    lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style=chosen.emphasis)]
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
                style=chosen.tone("error") if field.get("required") and not value else "",
            )
        )
    submit = view.data.get("submit_action")
    if isinstance(submit, Mapping):
        lines.append(Text(f"[{action_hint(submit, keys or {})}]", style=chosen.tone("accent")))
    if error:
        lines.append(Text(error, style=chosen.tone("error")))
    return Group(*lines)


def render_bar(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    theme: Theme | None = None,
) -> Any:
    """A generic docked bar: question, body and action buttons with hints."""
    chosen = default_theme() if theme is None else theme
    lines: list[Any] = []
    question = str(view.data.get("question", "") or view.title)
    if question:
        lines.append(Text(question, style=chosen.emphasis))
    body = view.data.get("body")
    if body:
        lines.append(Text(str(body)))
    actions = [
        Text(
            f" {action_hint(action, keys or {})} ",
            style=tone_style(str(action.get("tone", "neutral")), theme=chosen),
        )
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
                "syntax": str(field.get("syntax", "") or ""),
                "tone": field.get("tone", "neutral"),
            }
            for field in section.get("fields", ())
        ]
        sections.append({"title": str(section.get("title", "")), "fields": tuple(fields)})
    return tuple(sections)


def render_detail(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    theme: Theme | None = None,
) -> Any:
    del keys
    chosen = default_theme() if theme is None else theme
    lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style=chosen.emphasis)]
    for section in render_detail_sections(view):
        if section["title"]:
            lines.append(Text(str(section["title"]), style=chosen.tone("accent")))
        for field in section["fields"]:
            style = tone_style(str(field.get("tone", "neutral")), theme=chosen)
            format_name = field["format"]
            if (format_name in BODY_FORMATS and format_name != "plain") or field["syntax"]:
                lines.append(Text(f"{field['label']}:", style=chosen.tone("accent")))
                lines.extend(
                    render_body(
                        field["value"], format_name, syntax=field["syntax"], theme=chosen
                    )
                )
                continue
            value = format_value(field["value"], field["format"])
            lines.append(Text(f"{field['label']}: {value}", style=style))
    return Group(*lines)


def render_inline(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    theme: Theme | None = None,
) -> Any:
    """A compact inline record: role/headline, meta and detail only.

    Tool output and diffs stay hidden by default; the ``inspector`` opened
    with ``ctrl+o`` renders the full body in its manifest format. Raw tool
    output must not crowd the transcript out of the terminal.
    """
    del keys
    chosen = default_theme() if theme is None else theme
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
    style = chosen.tone("error") if failed else tone_style(tone, theme=chosen)
    lines: list[Any] = [Text(f"{role + ' ' if role else ''}{headline}", style=style)]
    if meta:
        lines.append(Text(f"  {meta}", style=chosen.tone("muted")))
    if detail:
        lines.append(Text(f"  {detail}", style=chosen.tone("muted")))
    return Group(*lines)


def render_status(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    theme: Theme | None = None,
) -> Any:
    del keys
    chosen = default_theme() if theme is None else theme
    label = str(view.data.get("label", ""))
    value = format_value(view.data.get("value"), "plain")
    tone = str(view.data.get("tone", "neutral"))
    style = tone_style(tone, theme=chosen)
    return Text(f"{label} {value}".strip(), style=style)


def inspector_fields(view: ProjectedView) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        {
            "label": str(field.get("label", "")),
            "value": field.get("value"),
            "format": str(field.get("format", "plain")),
            "syntax": str(field.get("syntax", "") or ""),
            "tone": field.get("tone", "neutral"),
        }
        for field in view.data.get("fields", ())
    )


def render_inspector(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    theme: Theme | None = None,
) -> Any:
    del keys
    chosen = default_theme() if theme is None else theme
    lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style=chosen.emphasis)]
    for field in inspector_fields(view):
        format_name = field["format"]
        if (
            (format_name in BODY_FORMATS and format_name != "plain")
            or field["syntax"]
            or format_name not in SCALAR_FORMATS
        ):
            lines.append(Text(f"{field['label']}:", style=chosen.tone("accent")))
            lines.extend(
                render_body(field["value"], format_name, syntax=field["syntax"], theme=chosen)
            )
            continue
        lines.append(
            Text(
                f"{field['label']}: {format_value(field['value'], field['format'])}",
                style=tone_style(str(field.get("tone", "neutral")), theme=chosen),
            )
        )
    lines.extend(Text(format_value(table, "plain")) for table in view.data.get("tables", ()))
    return Group(*lines)


def render_inbox(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    theme: Theme | None = None,
) -> Any:
    chosen = default_theme() if theme is None else theme
    lines: list[Any] = [
        Text(
            f"{view.data.get('category', '')}: {view.data.get('title', '')}",
            style=chosen.emphasis,
        ),
    ]
    summary = str(view.data.get("summary", ""))
    detail = str(view.data.get("detail", ""))
    if summary:
        lines.append(Text(summary))
    if detail and detail != summary:
        lines.append(Text(detail, style=chosen.tone("muted")))
    actions = [
        Text(
            f" {action_hint(action, keys or {})} ",
            style=tone_style(str(action.get("tone", "neutral")), theme=chosen),
        )
        for action in view.data.get("actions", ())
        if isinstance(action, Mapping)
    ]
    if actions:
        lines.append(Text(" ").join(actions))
    return Group(*lines)


def render_view(
    view: ProjectedView,
    *,
    keys: Mapping[str, str] | None = None,
    search: str = "",
    selected: int | None = None,
    actions: Sequence[Mapping[str, Any]] | None = None,
    selected_action: int | None = None,
    theme: Theme | None = None,
) -> Any:
    """Render any projected component through its generic TUI renderer."""
    chosen = default_theme() if theme is None else theme
    component = view.component
    if component == "list":
        return render_list(
            view,
            keys=keys,
            search=search,
            selected=selected,
            actions=actions,
            selected_action=selected_action,
            theme=chosen,
        )
    if component == "form":
        return render_form(view, keys=keys, theme=chosen)
    if component == "detail":
        return render_detail(view, keys=keys, theme=chosen)
    if component == "bar":
        return render_bar(view, keys=keys, theme=chosen)
    if component == "inline":
        return render_inline(view, keys=keys, theme=chosen)
    if component == "status":
        return render_status(view, keys=keys, theme=chosen)
    if component == "inspector":
        return render_inspector(view, keys=keys, theme=chosen)
    if component == "inbox":
        return render_inbox(view, keys=keys, theme=chosen)
    return Text(str(view.title))


__all__ = [
    "RowPresentation",
    "form_fields",
    "format_value",
    "inspector_fields",
    "list_rows",
    "plain_text",
    "render_bar",
    "render_body",
    "render_detail",
    "render_detail_sections",
    "render_form",
    "render_inbox",
    "render_inline",
    "render_inspector",
    "render_list",
    "render_status",
    "render_view",
    "tone_style",
]
