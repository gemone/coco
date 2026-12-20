"""The GUI metadata adapter: UiNode / UiTone / UiRole to Flet controls."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from typing import Any

import flet as ft
from coco.flet import icons
from coco.api.ui import (
    PanelAction,
    UiCapabilities,
    UiCode,
    UiDiff,
    UiImage,
    UiNode,
    UiText,
    UiTone,
    tool_view_nodes,
)
from coco.agent.present import action_label

#: What the desktop front can render.
GUI_CAPABILITIES = UiCapabilities(
    front="gui",
    nodes=frozenset({"text", "markdown", "code", "diff", "image"}),
    mouse=True,
    modal=True,
)

TONE_COLORS: dict[UiTone, Any] = {
    "neutral": ft.Colors.ON_SURFACE,
    "accent": ft.Colors.PRIMARY,
    "success": ft.Colors.TERTIARY,
    "warning": ft.Colors.AMBER,
    "error": ft.Colors.ERROR,
    "muted": ft.Colors.ON_SURFACE_VARIANT,
}

_MONO = "monospace"
_CURRENT_TOKENS: Any | None = None


def set_theme_tokens(tokens: Any) -> None:
    """Remember the active palette for controls created without an owner."""
    global _CURRENT_TOKENS
    _CURRENT_TOKENS = tokens


def _active_tokens(tokens: Any | None = None) -> Any:
    if tokens is not None:
        return tokens
    if _CURRENT_TOKENS is not None:
        return _CURRENT_TOKENS
    from coco.flet import theme

    return theme.DARK


def tone_color(tone: UiTone, fallback: Any = ft.Colors.ON_SURFACE) -> Any:
    return TONE_COLORS.get(tone, fallback)


def markdown(
    value: str,
    *,
    code_theme: str = "auto",
    tokens: Any | None = None,
) -> ft.Markdown:
    control = ft.Markdown(
        value=value,
        selectable=True,
        extension_set=ft.MarkdownExtensionSet.GITHUB_FLAVORED,
    )
    style_markdown(control, code_theme=code_theme, tokens=tokens)
    return control


def style_markdown(
    control: ft.Markdown,
    *,
    code_theme: str = "auto",
    tokens: Any | None = None,
) -> None:
    """Apply the active palette and typography to a Markdown control."""
    resolved = _active_tokens(tokens)
    control.code_theme = markdown_code_theme(code_theme, resolved)
    control.md_style_sheet = _markdown_style_sheet(resolved)
    control.code_style_sheet = _codeblock_style_sheet(resolved)


def markdown_code_theme(
    name: str = "auto", tokens: Any | None = None
) -> Any:
    """Resolve ``auto`` from the active palette, or look up a built-in name."""
    resolved = _active_tokens(tokens)
    normalized = (name or "auto").strip().lower()
    if normalized in ("", "auto", "default"):
        return _custom_markdown_code_theme(resolved)
    try:
        return getattr(ft.MarkdownCodeTheme, name.upper().replace("-", "_"))
    except AttributeError:
        return (
            ft.MarkdownCodeTheme.ATOM_ONE_DARK
            if resolved.mode == "dark"
            else ft.MarkdownCodeTheme.GITHUB
        )


def _code_theme(name: str, tokens: Any | None = None) -> Any:
    return markdown_code_theme(name, tokens)


def _custom_markdown_code_theme(tokens: Any) -> ft.MarkdownCustomCodeTheme:
    return ft.MarkdownCustomCodeTheme(
        root=ft.TextStyle(
            font_family=_MONO,
            size=12.5,
            color=tokens.text_primary,
            bgcolor=tokens.bg_pane,
        ),
        code=ft.TextStyle(
            font_family=_MONO,
            size=12.5,
            color=tokens.text_primary,
        ),
        keyword=ft.TextStyle(color=tokens.accent, weight=ft.FontWeight.W_600),
        string=ft.TextStyle(color=tokens.ok),
        number=ft.TextStyle(color=tokens.warn),
        comment=ft.TextStyle(color=tokens.text_tertiary, italic=True),
        function=ft.TextStyle(color=tokens.accent),
        title=ft.TextStyle(color=tokens.accent),
        class_name=ft.TextStyle(color=tokens.accent, weight=ft.FontWeight.W_600),
        type=ft.TextStyle(color=tokens.accent),
        built_in=ft.TextStyle(color=tokens.accent),
        builtin_name=ft.TextStyle(color=tokens.accent),
        operator=ft.TextStyle(color=tokens.text_secondary),
        variable=ft.TextStyle(color=tokens.text_primary),
        params=ft.TextStyle(color=tokens.text_primary),
        attr=ft.TextStyle(color=tokens.warn),
        attribute=ft.TextStyle(color=tokens.warn),
        literal=ft.TextStyle(color=tokens.warn),
        symbol=ft.TextStyle(color=tokens.warn),
        meta=ft.TextStyle(color=tokens.text_tertiary),
        meta_keyword=ft.TextStyle(color=tokens.accent),
        meta_string=ft.TextStyle(color=tokens.ok),
        tag=ft.TextStyle(color=tokens.accent),
        name=ft.TextStyle(color=tokens.accent),
        selector_tag=ft.TextStyle(color=tokens.accent),
        selector_class=ft.TextStyle(color=tokens.accent),
        selector_id=ft.TextStyle(color=tokens.accent),
        selector_attr=ft.TextStyle(color=tokens.warn),
        addition=ft.TextStyle(color=tokens.ok),
        deletion=ft.TextStyle(color=tokens.error),
        emphasis=ft.TextStyle(italic=True, color=tokens.text_primary),
        strong=ft.TextStyle(
            weight=ft.FontWeight.W_600, color=tokens.text_primary
        ),
        link=ft.TextStyle(
            color=tokens.accent, decoration=ft.TextDecoration.UNDERLINE
        ),
        quote=ft.TextStyle(color=tokens.text_tertiary),
        section=ft.TextStyle(color=tokens.accent, weight=ft.FontWeight.W_600),
    )


def _markdown_style_sheet(tokens: Any) -> ft.MarkdownStyleSheet:
    body = ft.TextStyle(size=13.5, height=1.55, color=tokens.text_primary)
    return ft.MarkdownStyleSheet(
        a_text_style=ft.TextStyle(
            color=tokens.accent, decoration=ft.TextDecoration.UNDERLINE
        ),
        p_text_style=body,
        p_padding=ft.Padding.only(bottom=4),
        code_text_style=ft.TextStyle(
            font_family=_MONO,
            size=12.5,
            color=tokens.text_primary,
            bgcolor=tokens.bg_subtle,
        ),
        h1_text_style=ft.TextStyle(
            size=20,
            height=1.35,
            weight=ft.FontWeight.W_600,
            color=tokens.text_primary,
        ),
        h1_padding=ft.Padding.only(top=4, bottom=6),
        h2_text_style=ft.TextStyle(
            size=17,
            height=1.35,
            weight=ft.FontWeight.W_600,
            color=tokens.text_primary,
        ),
        h2_padding=ft.Padding.only(top=6, bottom=4),
        h3_text_style=ft.TextStyle(
            size=15,
            height=1.35,
            weight=ft.FontWeight.W_600,
            color=tokens.text_primary,
        ),
        h3_padding=ft.Padding.only(top=4, bottom=3),
        h4_text_style=ft.TextStyle(
            size=14, weight=ft.FontWeight.W_600, color=tokens.text_primary
        ),
        h4_padding=ft.Padding.only(top=3, bottom=2),
        h5_text_style=ft.TextStyle(
            size=13.5, weight=ft.FontWeight.W_600, color=tokens.text_primary
        ),
        h5_padding=ft.Padding.only(top=2, bottom=2),
        h6_text_style=ft.TextStyle(
            size=13.5, weight=ft.FontWeight.W_600, color=tokens.text_secondary
        ),
        h6_padding=ft.Padding.only(top=2, bottom=2),
        em_text_style=ft.TextStyle(italic=True, color=tokens.text_primary),
        strong_text_style=ft.TextStyle(
            weight=ft.FontWeight.W_600, color=tokens.text_primary
        ),
        del_text_style=ft.TextStyle(
            decoration=ft.TextDecoration.LINE_THROUGH,
            color=tokens.text_tertiary,
        ),
        blockquote_text_style=ft.TextStyle(
            size=13.5, height=1.5, color=tokens.text_secondary
        ),
        blockquote_padding=ft.Padding.only(left=12, right=8, top=4, bottom=4),
        blockquote_decoration=ft.BoxDecoration(
            bgcolor=tokens.bg_subtle,
            border=ft.Border.only(left=ft.BorderSide(3, tokens.line_strong)),
            border_radius=ft.BorderRadius.all(6),
        ),
        list_bullet_text_style=body,
        list_bullet_padding=ft.Padding.only(right=4),
        list_indent=20,
        block_spacing=8,
        img_text_style=body,
        checkbox_text_style=body,
        table_head_text_style=ft.TextStyle(
            size=13, weight=ft.FontWeight.W_600, color=tokens.text_primary
        ),
        table_body_text_style=ft.TextStyle(size=13, color=tokens.text_primary),
        table_cells_padding=ft.Padding.symmetric(horizontal=8, vertical=5),
        table_padding=ft.Padding.only(bottom=6),
        horizontal_rule_decoration=ft.BoxDecoration(
            border=ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle))
        ),
        text_alignment=ft.MainAxisAlignment.START,
        ordered_list_alignment=ft.MainAxisAlignment.START,
        unordered_list_alignment=ft.MainAxisAlignment.START,
    )


def _codeblock_style_sheet(tokens: Any) -> ft.MarkdownStyleSheet:
    return ft.MarkdownStyleSheet(
        code_text_style=ft.TextStyle(
            font_family=_MONO,
            size=12.5,
            height=1.5,
        ),
        codeblock_padding=ft.Padding.symmetric(horizontal=12, vertical=10),
        codeblock_decoration=ft.BoxDecoration(
            bgcolor=tokens.bg_pane,
            border=ft.Border.all(1, tokens.line_subtle),
            border_radius=ft.BorderRadius.all(8),
        ),
        codeblock_alignment=ft.MainAxisAlignment.START,
    )


def _copy_button(text: str, tooltip: str = "copy") -> ft.Container:
    async def copy(_: Any) -> None:
        with contextlib.suppress(Exception):
            await ft.Clipboard().set(text)

    return ft.Container(
        content=icons.material_icon("copy", size=13, color=TONE_COLORS["muted"]),
        width=22,
        height=22,
        alignment=ft.Alignment.CENTER,
        border_radius=4,
        tooltip=tooltip,
        on_click=lambda _e: copy(_e),
    )


def code_block(
    text: str,
    language: str = "",
    *,
    code_theme: str = "auto",
    copy: bool = True,
) -> ft.Container:
    """A code or output block with a language label and a copy action."""
    lang = language or "text"
    header = ft.Row(
        controls=[
            ft.Text(lang, size=11, font_family=_MONO, color=ft.Colors.ON_SURFACE_VARIANT),
            ft.Container(expand=True),
        ]
        + ([_copy_button(text)] if copy else []),
        spacing=4,
    )
    return ft.Container(
        content=ft.Column(
            controls=[
                header,
                ft.Container(
                    content=markdown(f"```{lang}\n{text}\n```", code_theme=code_theme),
                    padding=ft.Padding.symmetric(horizontal=8, vertical=4),
                ),
            ],
            spacing=0,
        ),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        border_radius=8,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
    )


def diff_block(patch: str, path: str = "", *, copy: bool = True) -> ft.Container:
    """A diff rendered line by line with semantic add/remove colouring."""
    lines: list[ft.Control] = []
    for line in (patch or "(no change)").splitlines():
        color = ft.Colors.ON_SURFACE_VARIANT
        bg = None
        if line.startswith("+") and not line.startswith("+++"):
            color = TONE_COLORS["success"]
            bg = ft.Colors.with_opacity(0.10, ft.Colors.GREEN)
        elif line.startswith("-") and not line.startswith("---"):
            color = TONE_COLORS["error"]
            bg = ft.Colors.with_opacity(0.10, ft.Colors.RED)
        lines.append(
            ft.Container(
                content=ft.Text(line or " ", size=11.5, font_family=_MONO, color=color, selectable=True),
                bgcolor=bg,
                padding=ft.Padding.symmetric(horizontal=8, vertical=0),
            )
        )
    header = ft.Row(
        controls=[
            ft.Text(
                path or "diff",
                size=11,
                font_family=_MONO,
                color=ft.Colors.ON_SURFACE_VARIANT,
                expand=True,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
            *([_copy_button(patch, "copy patch")] if copy else []),
        ],
        spacing=4,
    )
    return ft.Container(
        content=ft.Column(
            controls=[
                header,
                ft.Column(controls=lines, spacing=0),
            ],
            spacing=0,
        ),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        border_radius=8,
        clip_behavior=ft.ClipBehavior.HARD_EDGE,
    )


def image_block(path: str, alt: str = "", mime: str = "") -> ft.Control:
    """A local image preview with its alt text; missing files show the alt."""
    controls: list[ft.Control] = []
    with contextlib.suppress(Exception):
        controls.append(
            ft.Image(
                src=path,
                height=180,
                border_radius=6,
                semantics_label=alt or path,
            )
        )
    if alt:
        controls.append(
            ft.Text(alt, size=11.5, color=ft.Colors.ON_SURFACE_VARIANT, selectable=True)
        )
    return ft.Container(
        content=ft.Column(controls=controls, spacing=4),
        padding=4,
    )


def node_control(node: UiNode, *, code_theme: str = "auto") -> ft.Control:
    """One metadata node as a Flet control."""
    if isinstance(node, UiCode):
        return code_block(node.text, node.language, code_theme=code_theme)
    if isinstance(node, UiDiff):
        return diff_block(node.patch, node.path)
    if isinstance(node, UiImage):
        return image_block(node.path, node.alt, node.mime)
    if node.format == "markdown":
        return markdown(node.text, code_theme=code_theme)
    return ft.Text(
        node.text,
        selectable=True,
        color=tone_color(node.tone),
    )


def tool_body_controls(
    view: Any,
    *,
    code_theme: str = "auto",
) -> list[ft.Control] | None:
    """The expanded body controls for a ToolView with content nodes; None
    means the view carried no content and the legacy body path applies."""
    content = getattr(view, "content", ())
    if not content:
        return None
    nodes = tool_view_nodes(view, GUI_CAPABILITIES)
    if not nodes:
        return None
    return [node_control(node, code_theme=code_theme) for node in nodes]


def action_button(
    action: PanelAction,
    *,
    chords: dict[str, str],
    on_click: Callable[[PanelAction], None],
) -> ft.Control:
    """A bar action button: label, key hint and semantic tone."""
    color = tone_color(action.tone)
    label = action_label(action, chords)
    return ft.OutlinedButton(
        content=ft.Text(label, color=color, size=11.5, weight=ft.FontWeight.W_500),
        style=ft.ButtonStyle(
            color=color,
            side=ft.BorderSide(1, ft.Colors.with_opacity(0.35, color)),
            shape=ft.RoundedRectangleBorder(radius=5),
            padding=ft.Padding.symmetric(horizontal=8, vertical=4),
            elevation=0,
            overlay_color=ft.Colors.with_opacity(0.10, color),
        ),
        on_click=lambda _e: on_click(action),
    )


__all__ = [
    "GUI_CAPABILITIES",
    "TONE_COLORS",
    "action_button",
    "code_block",
    "diff_block",
    "image_block",
    "markdown",
    "markdown_code_theme",
    "node_control",
    "set_theme_tokens",
    "style_markdown",
    "tone_color",
    "tool_body_controls",
]
