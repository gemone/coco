"""Generic Flet renderers for projected resource views.

Every surface and component in the resource contract maps to one generic
renderer here: the front renders projected ``ProjectedView`` data and never
branches on functional panel or tool names. Search text, selected rows and
uncommitted form drafts stay in local front state; actions are reported back
to the controller, which turns them into ``ResourceIntent`` messages.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import flet as ft
from coco.agent.front_kernel import action_hint, node_fallback_text
from coco.api.resources import ProjectedView
from coco.api.ui import UiCode, UiDiff, UiImage, UiText
from coco.flet import components, icons, theme, widgets
from coco.flet.i18n import t
from coco.flet.render import node_control, tone_color

_MONO = "monospace"


# --- value formatting ---------------------------------------------------------


def _node_fallback(value: Any) -> str:
    if isinstance(value, UiText):
        return value.text
    if isinstance(value, UiCode):
        return value.text
    if isinstance(value, UiDiff):
        return value.patch
    if isinstance(value, UiImage):
        return value.alt or value.path
    return node_fallback_text(value)


def format_value(value: Any, fmt: str = "plain") -> str:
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
        return _node_fallback(value)
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (UiText, UiCode, UiDiff, UiImage)) for item in value):
            return " ".join(_node_fallback(item) for item in value)
        return ", ".join(format_value(item, "plain") for item in value)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def format_field(field: Mapping[str, Any]) -> str:
    return format_value(field.get("value"), str(field.get("format", "plain")))


def node_controls(
    value: Any,
    *,
    code_theme: str = "auto",
) -> list[ft.Control]:
    """Render projected nodes (or a single node) into Flet controls."""
    if value is None:
        return []
    nodes: Sequence[Any] = (
        value if isinstance(value, (list, tuple)) else (value,)
    )
    return [node_control(node, code_theme=code_theme) for node in nodes]


def _nodes_or_text(
    value: Any,
    tokens: Any,
    *,
    code_theme: str = "auto",
) -> list[ft.Control]:
    if value is None or value == () or value == [] or value == "":
        return []
    if isinstance(value, (list, tuple)):
        if value and all(
            isinstance(item, (UiText, UiCode, UiDiff, UiImage)) for item in value
        ):
            return node_controls(value, code_theme=code_theme)
        return [ft.Text(format_value(value), size=12, color=tokens.text_secondary, selectable=True)]
    if isinstance(value, (UiText, UiCode, UiDiff, UiImage)):
        return node_controls(value, code_theme=code_theme)
    return [
        ft.Text(
            format_value(value),
            size=12,
            color=tokens.text_secondary,
            selectable=True,
        )
    ]


# --- generic action buttons ---------------------------------------------------


def _action_colors(action: Mapping[str, Any], tokens: Any) -> tuple[Any, bool, bool]:
    tone = str(action.get("tone") or "neutral")
    primary = tone in ("success", "accent")
    danger = tone == "error"
    return tone_color(tone), primary, danger


def action_control(
    action: Mapping[str, Any],
    *,
    keys: Mapping[str, str],
    tokens: Any,
    on_click: Callable[[], None],
    compact: bool = True,
) -> ft.Control:
    """One action button: its projected label, key hint and semantic tone."""
    label = action_hint(action, keys)
    _color, primary, danger = _action_colors(action, tokens)
    if primary or danger:
        return widgets.flat_button(
            label,
            on_click,
            tokens,
            primary=primary,
            danger=danger,
            compact=compact,
        )
    return widgets.flat_button(label, on_click, tokens, compact=compact)


def _action_row(
    actions: Sequence[Any],
    *,
    keys: Mapping[str, str],
    tokens: Any,
    on_action: Callable[[Mapping[str, Any]], None],
) -> ft.Control | None:
    buttons: list[ft.Control] = []
    for action in actions:
        if not isinstance(action, Mapping):
            continue
        buttons.append(
            action_control(
                action,
                keys=keys,
                tokens=tokens,
                on_click=lambda action=action: on_action(action),
            )
        )
    if not buttons:
        return None
    return ft.Row(controls=buttons, spacing=6, wrap=True)


# --- list ---------------------------------------------------------------------


def list_rows(view: ProjectedView, search: str = "") -> tuple[Mapping[str, Any], ...]:
    rows: list[Mapping[str, Any]] = []
    needle = search.strip().lower()
    for row in view.data.get("rows", ()):
        cells = row.get("cells", ())
        if needle:
            haystack = " ".join(format_field(cell) for cell in cells).lower()
            if needle not in haystack:
                continue
        rows.append(row)
    return tuple(rows)


def render_list(
    view: ProjectedView,
    *,
    tokens: Any = None,
    keys: Mapping[str, str] | None = None,
    search: str = "",
    selected: int = 0,
    on_row: Callable[[Mapping[str, Any]], None] | None = None,
    on_action: Callable[[Mapping[str, Any], bool], None] | None = None,
    on_search: Callable[[str], None] | None = None,
    row_action: Callable[[Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
) -> ft.Control:
    """A generic list menu: title, optional search, columns, rows and actions."""
    colors = tokens if tokens is not None else theme.DARK
    keys = keys or {}
    rows = list_rows(view, search)
    title = str(view.data.get("title", "") or view.title)
    controls: list[ft.Control] = []
    if title:
        controls.append(
            ft.Text(
                title,
                size=11.5,
                weight=ft.FontWeight.W_600,
                color=colors.text_primary,
            )
        )
    if view.data.get("search") and on_search is not None:
        controls.append(
            widgets.text_field(
                colors,
                value=search,
                hint=t("搜索"),
                autofocus=False,
                bare=True,
                on_change=lambda e: on_search(str(getattr(e, "value", "") or "")),
            )
        )
    columns = tuple(view.data.get("columns", ()))
    if columns:
        header = ft.Row(
            controls=[
                ft.Text(
                    str(column.get("label", "")),
                    size=10.5,
                    color=colors.text_tertiary,
                    expand=True,
                )
                for column in columns
            ],
            spacing=8,
        )
        controls.append(header)
    for index, row in enumerate(rows):
        cells = tuple(row.get("cells", ()))
        active = index == selected
        current = bool(row.get("current", False))
        cell_controls: list[ft.Control] = []
        for cell in cells:
            color = colors.accent if cell.get("format") == "plain" and current else colors.text_primary
            cell_controls.append(
                ft.Text(
                    format_field(cell),
                    size=12,
                    weight=ft.FontWeight.W_600 if current else ft.FontWeight.W_400,
                    color=color,
                    expand=True,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
        row_action = view.data.get("row_action")
        clickable = on_row is not None and (row_action is not None or on_action is not None)
        controls.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        ft.Container(
                            content=icons.glyph("success", size=11, tokens=colors)
                            if current
                            else None,
                            width=14,
                            alignment=ft.Alignment.CENTER,
                        ),
                        *cell_controls,
                    ],
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                padding=ft.Padding.symmetric(horizontal=8, vertical=6),
                border_radius=6,
                bgcolor=ft.Colors.with_opacity(0.12, colors.accent)
                if active
                else (ft.Colors.with_opacity(0.06, colors.accent) if current else None),
                border=ft.Border.all(
                    1,
                    ft.Colors.with_opacity(0.30, colors.accent) if active else "#00000000",
                ),
                on_click=(lambda _e, row=row: on_row(row)) if clickable and on_row is not None else None,
            )
        )
    if not rows:
        empty = str(view.data.get("empty", "") or t("无项目"))
        controls.append(ft.Text(empty, size=11.5, color=colors.text_secondary))
    actions = view.data.get("actions") or view.data.get("kind_actions") or ()
    if on_action is not None and actions:
        row = _action_row(
            tuple(actions),
            keys=keys,
            tokens=colors,
            on_action=lambda action: on_action(action, True),
        )
        if row is not None:
            controls.append(row)
    return ft.Column(controls=controls, spacing=6, tight=True)


# --- forms --------------------------------------------------------------------


def _field_text(field: Mapping[str, Any], values: Mapping[str, str] | None) -> str:
    name = str(field.get("name", ""))
    if values is not None and name in values:
        return str(values.get(name, ""))
    default = field.get("default")
    if default is None:
        return ""
    if isinstance(default, bool):
        return "true" if default else "false"
    return str(default)


def render_form(
    view: ProjectedView,
    *,
    tokens: Any = None,
    keys: Mapping[str, str] | None = None,
    values: Mapping[str, str] | None = None,
    error: str = "",
    on_submit: Callable[[], None] | None = None,
    on_cancel: Callable[[], None] | None = None,
) -> tuple[ft.Control, dict[str, ft.TextField]]:
    """A generic form: mounted fields, prefilled draft, submit action and error."""
    colors = tokens if tokens is not None else theme.DARK
    keys = keys or {}
    fields: dict[str, ft.TextField] = {}
    rows: list[ft.Control] = []
    title = str(view.data.get("title", "") or view.title)
    if title:
        rows.append(
            ft.Text(
                title,
                size=13,
                weight=ft.FontWeight.W_600,
                color=colors.text_primary,
            )
        )
    body = view.data.get("body")
    if body:
        rows.append(ft.Text(str(body), size=12, color=colors.text_secondary))
    for field in view.data.get("fields", ()):
        name = str(field.get("name", ""))
        label = str(field.get("label", name))
        control = widgets.text_field(
            colors,
            value=_field_text(field, values),
            label=label,
            hint=str(field.get("placeholder", "") or ""),
            password=bool(field.get("secret", False)),
            autofocus=not fields,
            on_submit=(lambda _e: on_submit()) if on_submit is not None else None,
        )
        fields[name] = control
        rows.append(control)
    submit = view.data.get("submit_action")
    if isinstance(submit, Mapping):
        rows.append(
            action_control(
                submit,
                keys=keys,
                tokens=colors,
                on_click=(lambda: on_submit()) if on_submit is not None else (lambda: None),
            )
        )
    if on_cancel is not None:
        rows.append(
            widgets.flat_button(
                t("取消"),
                on_cancel,
                colors,
                compact=True,
            )
        )
    if error:
        rows.append(ft.Text(error, size=12, color=colors.error, selectable=True))
    return ft.Column(controls=rows, spacing=10, tight=True), fields


# --- detail / inspector -------------------------------------------------------


def _detail_fields(
    fields: Sequence[Mapping[str, Any]],
    *,
    tokens: Any,
    code_theme: str = "auto",
) -> list[ft.Control]:
    out: list[ft.Control] = []
    for field in fields:
        label = str(field.get("label", ""))
        fmt = str(field.get("format", "plain"))
        value = field.get("value")
        if fmt == "nodes":
            out.append(
                ft.Column(
                    controls=[
                        ft.Text(label, size=11, color=tokens.text_tertiary),
                        *_nodes_or_text(value, tokens, code_theme=code_theme),
                    ],
                    spacing=3,
                    tight=True,
                )
            )
            continue
        color = (
            tone_color(str(field.get("tone")))
            if field.get("tone")
            else tokens.text_primary
        )
        out.append(
            ft.Row(
                controls=[
                    ft.Text(label, size=11, color=tokens.text_tertiary, width=96),
                    ft.Text(
                        format_value(value, fmt),
                        size=11.5,
                        color=color,
                        selectable=True,
                        expand=True,
                    ),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        )
    return out


def render_detail(
    view: ProjectedView,
    *,
    tokens: Any = None,
    code_theme: str = "auto",
) -> ft.Control:
    colors = tokens if tokens is not None else theme.DARK
    rows: list[ft.Control] = []
    title = str(view.data.get("title", "") or view.title)
    if title:
        rows.append(
            ft.Text(
                title,
                size=13,
                weight=ft.FontWeight.W_600,
                color=colors.text_primary,
            )
        )
    for section in view.data.get("sections", ()):
        section_title = str(section.get("title", ""))
        if section_title:
            rows.append(components.section_label(section_title, colors))
        rows.extend(
            _detail_fields(
                tuple(section.get("fields", ())),
                tokens=colors,
                code_theme=code_theme,
            )
        )
    return ft.Column(controls=rows, spacing=8, tight=True)


def render_inspector(
    view: ProjectedView,
    *,
    tokens: Any = None,
    code_theme: str = "auto",
) -> ft.Control:
    colors = tokens if tokens is not None else theme.DARK
    rows: list[ft.Control] = []
    title = str(view.data.get("title", "") or view.title)
    if title:
        rows.append(
            ft.Text(
                title,
                size=12.5,
                weight=ft.FontWeight.W_600,
                color=colors.text_primary,
                overflow=ft.TextOverflow.ELLIPSIS,
            )
        )
    rows.extend(
        _detail_fields(
            tuple(view.data.get("fields", ())),
            tokens=colors,
            code_theme=code_theme,
        )
    )
    rows.extend(
        ft.Text(
            format_value(table),
            size=11.5,
            color=colors.text_secondary,
            selectable=True,
        )
        for table in view.data.get("tables", ()) or ()
    )
    nodes = view.data.get("nodes") or ()
    rows.extend(_nodes_or_text(nodes, colors, code_theme=code_theme))
    return ft.Column(controls=rows, spacing=6, tight=True)


# --- bar ----------------------------------------------------------------------


def render_bar(
    view: ProjectedView,
    *,
    tokens: Any = None,
    keys: Mapping[str, str] | None = None,
    on_action: Callable[[Mapping[str, Any]], None] | None = None,
) -> ft.Control:
    colors = tokens if tokens is not None else theme.DARK
    keys = keys or {}
    rows: list[ft.Control] = []
    question = str(view.data.get("question", "") or view.title)
    if question:
        rows.append(
            ft.Row(
                controls=[
                    icons.glyph("warning", size=11, tokens=colors),
                    ft.Text(
                        question,
                        size=12.5,
                        weight=ft.FontWeight.W_600,
                        color=colors.text_primary,
                        selectable=True,
                        expand=True,
                    ),
                ],
                spacing=6,
            )
        )
    body = view.data.get("body")
    if body:
        rows.append(
            ft.Text(
                str(body),
                size=12,
                color=colors.text_secondary,
                selectable=True,
            )
        )
    if on_action is not None:
        actions = _action_row(
            tuple(view.data.get("actions", ())),
            keys=keys,
            tokens=colors,
            on_action=on_action,
        )
        if actions is not None:
            rows.append(actions)
    return ft.Container(
        content=ft.Column(controls=rows, spacing=7, tight=True),
        bgcolor=colors.bg_raised,
        border=ft.Border.all(1, colors.warn),
        border_radius=8,
        padding=10,
    )


# --- inline -------------------------------------------------------------------


def render_inline(
    view: ProjectedView,
    *,
    tokens: Any = None,
    code_theme: str = "auto",
) -> ft.Control:
    colors = tokens if tokens is not None else theme.DARK
    data = view.data
    role = str(data.get("role", "") or "")
    tone = str(data.get("tone", "") or "neutral")
    headline = str(data.get("headline", "") or "")
    meta_parts = [str(data.get("meta", "") or "")]
    duration = data.get("duration")
    if duration is not None:
        shown = format_value(duration, "duration")
        if shown:
            meta_parts.append(shown)
    meta = " · ".join(part for part in meta_parts if part)
    detail = str(data.get("detail", "") or "")
    failed = bool(data.get("failed", False))
    color = colors.error if failed else tone_color(tone, colors.text_primary)
    glyph_name = role if role in ("tool", "change", "notice", "review", "status") else ""
    rows: list[ft.Control] = []
    header: list[ft.Control] = []
    if glyph_name:
        header.append(icons.glyph(glyph_name, size=12, color=color))
    header.append(
        ft.Text(
            headline,
            size=12.5,
            weight=ft.FontWeight.W_600 if failed else ft.FontWeight.W_500,
            font_family=_MONO if role in ("tool", "change") else None,
            color=color,
            selectable=True,
            expand=True,
        )
    )
    if meta:
        header.append(
            ft.Text(meta, font_family=_MONO, size=11, color=colors.text_secondary)
        )
    rows.append(
        ft.Row(
            controls=header,
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.BASELINE,
        )
    )
    if detail:
        rows.append(
            ft.Text(
                detail,
                size=11.5,
                color=colors.text_secondary,
                selectable=True,
            )
        )
    body = data.get("body")
    body_controls = _nodes_or_text(body, colors, code_theme=code_theme)
    rows.extend(body_controls)
    return ft.Container(
        content=ft.Column(controls=rows, spacing=5, tight=True),
        padding=ft.Padding.only(left=4, top=2, bottom=2),
    )


# --- status -------------------------------------------------------------------


def status_text(view: ProjectedView) -> str:
    label = str(view.data.get("label", "") or "")
    value = format_value(view.data.get("value"), "plain")
    return f"{label} {value}".strip()


def status_control(view: ProjectedView, *, tokens: Any = None) -> ft.Control:
    colors = tokens if tokens is not None else theme.DARK
    tone = tone_color(str(view.data.get("tone", "neutral")), colors.text_secondary)
    text = status_text(view)
    slot = str(view.data.get("slot", "segment") or "segment")
    if slot == "badge":
        return ft.Container(
            content=ft.Text(text, size=10, color=tone, font_family=_MONO),
            bgcolor=ft.Colors.with_opacity(0.12, tone),
            border=ft.Border.all(1, ft.Colors.with_opacity(0.32, tone)),
            border_radius=3,
            padding=ft.Padding.symmetric(horizontal=4, vertical=1),
        )
    return ft.Text(text, size=11, color=tone, max_lines=1)


# --- inbox --------------------------------------------------------------------


def _category_glyph(category: str) -> tuple[str, str]:
    if category == "failed":
        return ("error", "error")
    if category == "done":
        return ("success", "ok")
    return ("warning", "warn")


def render_inbox(
    view: ProjectedView,
    *,
    tokens: Any = None,
    keys: Mapping[str, str] | None = None,
    on_action: Callable[[Mapping[str, Any]], None] | None = None,
    detail: bool = False,
    on_open: Callable[[], None] | None = None,
    source: str = "",
) -> ft.Control:
    """One projected inbox item: its category, title, summary, detail and actions."""
    colors = tokens if tokens is not None else theme.DARK
    keys = keys or {}
    data = view.data
    category = str(data.get("category", "") or "")
    title = str(data.get("title", "") or view.title)
    summary = str(data.get("summary", "") or "")
    detail_text = str(data.get("detail", "") or "")
    icon_name, tone = _category_glyph(category)
    rows: list[ft.Control] = []
    if source:
        rows.append(
            ft.Text(
                source,
                font_family=_MONO,
                size=10.5,
                color=colors.text_tertiary,
                overflow=ft.TextOverflow.ELLIPSIS,
            )
        )
    rows.append(
        ft.Row(
            controls=[
                components.icon_badge(icon_name, colors, tone=tone, size=22),
                ft.Text(
                    title,
                    size=12.5,
                    weight=ft.FontWeight.W_600,
                    color=colors.text_primary,
                    expand=True,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
                components.badge(
                    category or "item",
                    colors,
                    tone=tone,
                    size=9.5,
                    mono=True,
                ),
            ],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
    )
    if summary:
        summary_text = ft.Text(
            summary,
            size=11.5,
            color=colors.text_secondary,
            selectable=True,
        )
        if not detail:
            summary_text.max_lines = 3
            summary_text.overflow = ft.TextOverflow.ELLIPSIS
        rows.append(summary_text)
    if detail_text and detail_text != summary:
        rows.append(
            ft.Container(
                content=ft.Text(
                    detail_text,
                    font_family=_MONO,
                    size=11,
                    color=colors.text_primary,
                    selectable=True,
                ),
                bgcolor=colors.bg_subtle,
                border=ft.Border.all(1, colors.line_subtle),
                border_radius=5,
                padding=8,
            )
        )
    if on_action is not None:
        actions = _action_row(
            tuple(data.get("actions", ())),
            keys=keys,
            tokens=colors,
            on_action=on_action,
        )
        if actions is not None:
            rows.append(actions)
    if on_open is not None and not detail:
        rows.append(
            ft.Row(
                controls=[
                    ft.Container(expand=True),
                    widgets.flat_button(t("查看"), on_open, colors, compact=True),
                ],
                spacing=4,
            )
        )
    if detail:
        return ft.Column(controls=rows, spacing=8, tight=True)
    return components.card(
        ft.Column(controls=rows, spacing=6, tight=True),
        colors,
        padding=ft.Padding.only(left=11, right=10, top=9, bottom=9),
        radius=10,
        tone=tone,
    )


# --- dispatch -----------------------------------------------------------------


def render_view(
    view: ProjectedView,
    *,
    tokens: Any = None,
    keys: Mapping[str, str] | None = None,
    search: str = "",
    values: Mapping[str, str] | None = None,
    error: str = "",
    on_action: Callable[[Mapping[str, Any]], None] | None = None,
    on_row: Callable[[Mapping[str, Any]], None] | None = None,
    on_submit: Callable[[], None] | None = None,
) -> ft.Control:
    """Render any projected component through its generic Flet renderer."""
    component = view.component
    if component == "list":
        return render_list(
            view,
            tokens=tokens,
            keys=keys,
            search=search,
            on_row=on_row,
            on_action=(
                (lambda action, _kind=False: on_action(action))
                if on_action is not None
                else None
            ),
        )
    if component == "form":
        control, _fields = render_form(
            view,
            tokens=tokens,
            keys=keys,
            values=values,
            error=error,
            on_submit=on_submit,
        )
        return control
    if component == "detail":
        return render_detail(view, tokens=tokens)
    if component == "bar":
        return render_bar(view, tokens=tokens, keys=keys, on_action=on_action)
    if component == "inline":
        return render_inline(view, tokens=tokens)
    if component == "status":
        return status_control(view, tokens=tokens)
    if component == "inspector":
        return render_inspector(view, tokens=tokens)
    if component == "inbox":
        return render_inbox(
            view,
            tokens=tokens,
            keys=keys,
            on_action=on_action,
            on_open=on_submit,
        )
    return ft.Text(str(view.title), size=12, color=getattr(tokens, "text_primary", None))


__all__ = [
    "action_control",
    "format_field",
    "format_value",
    "list_rows",
    "node_controls",
    "render_bar",
    "render_detail",
    "render_form",
    "render_inbox",
    "render_inline",
    "render_inspector",
    "render_list",
    "render_view",
    "status_control",
    "status_text",
]
