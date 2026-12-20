"""Shell pieces for the session workspace: sidebar, tabs and breakpoints."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import flet as ft
from coco.flet import components, icons, widgets
from coco.flet.i18n import t

_MONO = "monospace"


@dataclass(frozen=True, slots=True)
class Layout:
    width: int
    sidebar_width: int
    sidebar_default: bool
    right_resident: bool
    narrow: bool
    compact: bool = False
    ultrawide: bool = False


def layout_for(width: int) -> Layout:
    """Sidebar and right context follow the desktop breakpoints."""
    ultrawide = width >= 1800
    wide = width >= 1280
    mid = 1000 <= width < 1280
    return Layout(
        width=width,
        sidebar_width=280 if ultrawide else (248 if wide else 224),
        sidebar_default=width >= 1000,
        right_resident=wide,
        narrow=not wide and not mid,
        compact=width < 700,
        ultrawide=ultrawide,
    )


def _session_title(summary: Any, index: int) -> str:
    """A readable row label: real title, session id, or numbered new session."""
    title = summary.title
    if title and title != "当前会话":
        return title
    if summary.session:
        return summary.session
    return t("新会话 {index}", index=index + 1)


def _short_title(title: str, limit: int = 18) -> str:
    return title if len(title) <= limit else title[: limit - 1] + "…"


def _project_state(tokens: Any, summaries: list[Any]) -> Any:
    states = {summary.state for summary in summaries}
    if "failed" in states:
        return tokens.error
    if "waiting" in states:
        return tokens.warn
    if "running" in states:
        return tokens.ok
    return tokens.text_tertiary


def build_sidebar(
    controller: Any,
    tokens: Any = None,
    *,
    mode: str = "sessions",
    file_controls: Sequence[ft.Control] | None = None,
    note_controls: Sequence[ft.Control] | None = None,
    dock_handle: ft.Control | None = None,
    on_set_mode: Callable[[str], None] | None = None,
    on_add_project: Callable[[], None] | None = None,
    on_toggle_inbox: Callable[[], None] | None = None,
    on_show_more: Callable[[], None] | None = None,
    more_menu: ft.Control | None = None,
) -> ft.Control:
    """The workspace sidebar: inbox shortcut and the project/session tree."""
    from coco.flet import theme

    tokens = tokens or theme.DARK
    counts = controller.inbox_counts()
    pending_total = sum(counts.values())
    controls: list[ft.Control] = []

    if on_set_mode is not None:
        mode_chips: list[ft.Control] = []
        for key, label in (
            ("sessions", t("会话")),
            ("files", t("文件")),
            ("notes", t("笔记")),
        ):
            active = mode == key
            mode_chips.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Text(
                                label,
                                size=11,
                                weight=ft.FontWeight.W_600
                                if active
                                else ft.FontWeight.W_400,
                                color=tokens.accent
                                if active
                                else tokens.text_secondary,
                            )
                        ],
                        spacing=0,
                        tight=True,
                        alignment=ft.MainAxisAlignment.CENTER,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    height=26,
                    padding=ft.Padding.symmetric(horizontal=10),
                    border_radius=4,
                    bgcolor=ft.Colors.with_opacity(0.13, tokens.accent) if active else None,
                    on_click=lambda _e, key=key: on_set_mode(key),
                )
            )
        controls.append(
            ft.Container(
                content=ft.Row(controls=mode_chips, spacing=2),
                padding=ft.Padding.only(left=4, right=4, top=6, bottom=2),
            )
        )

    if mode == "files" and file_controls is not None:
        controls.extend(file_controls)
    elif mode == "notes" and note_controls is not None:
        controls.extend(note_controls)
    else:
        # Projects header.
        controls.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        ft.Text(
                            t("项目"),
                            size=10.5,
                            weight=ft.FontWeight.W_600,
                            color=tokens.text_tertiary,
                            expand=True,
                        ),
                        widgets.icon_button(
                            "add",
                            on_add_project,
                            tokens,
                            tooltip="add project",
                            size=14,
                        ),
                    ],
                    height=26,
                    spacing=4,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                padding=ft.Padding.only(left=8, right=2),
            )
        )

        for entry in controller.registry.projects:
            sessions = controller.summaries_for_project(entry.key)
            attention = sum(1 for item in sessions if item.state in ("waiting", "failed"))
            collapsed = entry.key in controller.collapsed_projects
            dot_color = _project_state(tokens, sessions)
            project_active = any(
                item.runtime == controller.active_runtime for item in sessions
            )
            head_controls: list[ft.Control] = [
                icons.glyph("folder_closed" if collapsed else "folder_open", size=10, tokens=tokens, width=10),
                ft.Container(width=7, height=7, border_radius=4, bgcolor=dot_color),
                ft.Text(
                    entry.name,
                    size=12,
                    weight=ft.FontWeight.W_600,
                    color=tokens.text_primary,
                    expand=True,
                    overflow=ft.TextOverflow.ELLIPSIS,
                ),
            ]
            if attention:
                head_controls.append(
                    ft.Container(
                        content=ft.Text(
                            str(attention),
                            font_family=_MONO,
                            size=10,
                            color=tokens.warn,
                        ),
                        bgcolor=ft.Colors.with_opacity(0.12, tokens.warn),
                        border=ft.Border.all(1, ft.Colors.with_opacity(0.32, tokens.warn)),
                        border_radius=3,
                        padding=ft.Padding.symmetric(horizontal=4, vertical=1),
                    )
                )
            else:
                head_controls.append(
                    ft.Container(
                        content=ft.Text(
                            str(len(sessions)),
                            font_family=_MONO,
                            size=10,
                            color=tokens.text_tertiary,
                        ),
                        border_radius=3,
                        padding=ft.Padding.symmetric(horizontal=3, vertical=1),
                    )
                )
            head_controls.append(
                widgets.icon_button(
                    "add",
                    lambda key=entry.key: controller.spawn(controller.new_session_for_project(key)),
                    tokens,
                    tooltip="new session in project",
                    size=13,
                )
            )
            controls.append(
                ft.Container(
                    content=ft.Row(controls=head_controls, spacing=6),
                    height=32,
                    padding=ft.Padding.only(left=6, right=4),
                    border_radius=5,
                    bgcolor=(
                        ft.Colors.with_opacity(0.05, tokens.accent)
                        if project_active and not collapsed
                        else None
                    ),
                    on_click=lambda _e, key=entry.key: controller.toggle_project(key),
                )
            )
            if collapsed:
                continue
            if not sessions:
                controls.append(
                    ft.Container(
                        content=ft.Text(t("暂无会话"), size=11, color=tokens.text_tertiary),
                        height=26,
                        padding=ft.Padding.only(left=28, right=8),
                        alignment=ft.Alignment.CENTER_LEFT,
                    )
                )
            for index, summary in enumerate(sessions):
                role, tone = icons.state_glyph(summary.state)
                color = icons.tone_color(tokens, tone)
                title = _session_title(summary, index)
                active = summary.runtime == controller.active_runtime
                trailing: list[ft.Control] = []
                if summary.state == "waiting":
                    trailing.append(icons.glyph("waiting", size=11, tokens=tokens))
                elif summary.state == "running" and summary.elapsed:
                    trailing.append(
                        ft.Text(summary.elapsed, font_family=_MONO, size=10, color=tokens.ok)
                    )
                elif summary.state == "failed":
                    trailing.append(icons.glyph("failed", size=10, tokens=tokens))
                elif summary.hidden:
                    trailing.append(icons.glyph("hidden", size=12, tokens=tokens))
                row = ft.Container(
                    content=ft.Row(
                        controls=[
                            icons.glyph(role, size=11, color=color, width=12),
                            ft.Text(
                                title,
                                size=11.5,
                                weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                                color=(
                                    tokens.text_primary
                                    if active
                                    else (
                                        tokens.text_tertiary
                                        if summary.hidden
                                        else tokens.text_secondary
                                    )
                                ),
                                expand=True,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                            *trailing,
                        ],
                        spacing=6,
                    ),
                    height=32,
                    padding=ft.Padding.only(left=24, right=8),
                    border_radius=5,
                    border=ft.Border.only(
                        left=ft.BorderSide(2, tokens.accent if active else "#00000000")
                    ),
                    bgcolor=ft.Colors.with_opacity(0.13, tokens.accent) if active else None,
                    on_click=lambda _e, runtime=summary.runtime: controller.open_workbench(runtime),
                )
                feedback = ft.Container(
                    content=ft.Text(
                        _short_title(title, 16),
                        size=11,
                        color=tokens.text_primary,
                    ),
                    width=120,
                    height=28,
                    alignment=ft.Alignment.CENTER,
                    bgcolor=tokens.bg_raised,
                    border=ft.Border.all(1, tokens.accent),
                    border_radius=6,
                    opacity=0.92,
                )
                controls.append(
                    ft.Draggable(
                        group="workspace",
                        data=f"session:{summary.runtime}",
                        content=row,
                        content_feedback=feedback,
                        max_simultaneous_drags=1,
                    )
                )

    controls.append(ft.Container(expand=True))
    controls.append(
        ft.Container(
            height=1,
            bgcolor=tokens.line_subtle,
            margin=ft.Margin.symmetric(vertical=6),
        )
    )
    controls.append(
        ft.Container(
            content=ft.Row(
                controls=[
                    icons.glyph("add", size=12, tokens=tokens, width=14),
                    ft.Text(t("添加项目"), size=11.5, color=tokens.text_secondary, expand=True),
                ],
                spacing=6,
            ),
            height=30,
            padding=ft.Padding.symmetric(horizontal=8),
            border_radius=5,
            on_click=(lambda _e: on_add_project()) if on_add_project is not None else None,
        )
    )
    if more_menu is not None:
        controls.append(more_menu)
    elif on_show_more is not None:
        controls.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        icons.glyph("more", size=13, tokens=tokens, width=14),
                        ft.Text(t("更多"), size=11.5, color=tokens.text_secondary, expand=True),
                    ],
                    spacing=6,
                ),
                height=30,
                padding=ft.Padding.symmetric(horizontal=8),
                border_radius=5,
                on_click=lambda _e: on_show_more(),
            )
        )
    return ft.Container(
        content=ft.Column(controls=controls, spacing=2, expand=True, scroll=ft.ScrollMode.AUTO),
        bgcolor=tokens.bg_base,
        border=ft.Border.only(right=ft.BorderSide(1, tokens.line_subtle)),
        padding=ft.Padding.only(left=4, right=4, top=0, bottom=6),
        expand=True,
    )


def _tab_title(controller: Any, tab: Any) -> str:
    if tab.kind == "session":
        if tab.ref in controller.views:
            summary = controller.summary(tab.ref)
            title = tab.title or summary.title
            if title and title != "当前会话":
                return _short_title(title)
            if summary.session:
                return _short_title(summary.session)
            return t("新会话")
        return _short_title(tab.title or tab.ref)
    return _short_title(tab.title or Path(tab.ref).name)


def build_pane_tabs(
    pane: Any,
    controller: Any,
    tokens: Any = None,
    *,
    dirty_files: set[str] | None = None,
    on_activate: Callable[[str, str], None],
    on_close: Callable[[str, str], None],
    on_drag_accept: Callable[[Any, str, str | None], None],
    on_new_session: Callable[[], None] | None = None,
    on_toggle_split: Callable[[], None] | None = None,
    split_active: bool = False,
    target: ft.DragTarget | None = None,
    strip: ft.Container | None = None,
) -> tuple[ft.DragTarget, ft.Container]:
    """Build a draggable pane tab strip and its drop target wrapper.

    Tabs are both ``Draggable`` sources (``tab:<pane>:<tab>``) and
    ``DragTarget`` sinks so they can be reordered in place or dropped onto a
    tab in another pane.  Dropping on the empty strip appends to the pane.
    """
    from coco.flet import theme

    tokens = tokens or theme.DARK
    dirty = dirty_files or set()
    tabs: list[ft.Control] = []
    for tab in pane.tabs:
        active = pane.active_tab_id == tab.id
        title = _tab_title(controller, tab)
        controls: list[ft.Control] = []
        if tab.kind == "session":
            summary = (
                controller.summary(tab.ref) if tab.ref in controller.views else None
            )
            state = summary.state if summary is not None else "idle"
            role, tone = icons.state_glyph(state)
            color = icons.tone_color(tokens, tone)
            controls.append(icons.glyph(role, size=10, color=color))
            controls.append(
                ft.Text(
                    title,
                    size=11.5,
                    color=tokens.text_primary if active else tokens.text_secondary,
                    weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
            if state == "waiting":
                controls.append(icons.glyph("waiting", size=10, tokens=tokens))
        else:
            controls.append(
                icons.glyph(
                    "edit",
                    size=10,
                    color=tokens.accent if active else tokens.text_secondary,
                )
            )
            controls.append(
                ft.Text(
                    title,
                    size=11.5,
                    color=tokens.text_primary if active else tokens.text_secondary,
                    weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
            if tab.kind == "file" and tab.ref in dirty:
                controls.append(
                    ft.Container(width=6, height=6, border_radius=3, bgcolor=tokens.warn)
                )
        controls.append(
            widgets.icon_button(
                "close",
                lambda pid=pane.id, tid=tab.id: on_close(pid, tid),
                tokens,
                tooltip=t("关闭标签"),
                size=10,
            )
        )
        tab_body = ft.Container(
            content=ft.Row(controls=controls, spacing=5),
            height=28,
            padding=ft.Padding.only(left=9, right=4),
            border_radius=4,
            bgcolor=ft.Colors.with_opacity(0.12, tokens.accent) if active else None,
            border=ft.Border.only(
                right=ft.BorderSide(1, tokens.line_subtle),
                bottom=ft.BorderSide(2, tokens.accent if active else "#00000000"),
            ),
            on_click=lambda _e, pid=pane.id, tid=tab.id: on_activate(pid, tid),
            key=f"pane-tab-{pane.id}-{tab.id}",
        )
        feedback = ft.Container(
            content=ft.Text(title, size=11, color=tokens.text_primary),
            width=112,
            height=28,
            alignment=ft.Alignment.CENTER,
            bgcolor=tokens.bg_raised,
            border=ft.Border.all(1, tokens.accent),
            border_radius=6,
            opacity=0.92,
        )
        draggable = ft.Draggable(
            group="workspace",
            data=f"tab:{pane.id}:{tab.id}",
            content=tab_body,
            content_feedback=feedback,
            max_simultaneous_drags=1,
        )
        tabs.append(
            ft.DragTarget(
                group="workspace",
                content=draggable,
                on_accept=(
                    lambda event, pid=pane.id, tid=tab.id: on_drag_accept(
                        event, pid, tid
                    )
                ),
            )
        )

    handle = components.drag_handle(
        f"pane:{pane.id}",
        t("面板"),
        tokens,
        group="workspace",
        axis=None,
    )
    tabs.append(handle)
    if on_new_session is not None:
        tabs.append(
            widgets.icon_button(
                "add",
                on_new_session,
                tokens,
                tooltip="new session",
                size=15,
            )
        )
    if on_toggle_split is not None:
        tabs.append(
            widgets.icon_button(
                "split",
                on_toggle_split,
                tokens,
                tooltip=t("拆分/取消拆分工作区"),
                size=15,
                color=tokens.accent if split_active else None,
            )
        )
    existing_row = strip.content if strip is not None else None
    if isinstance(existing_row, ft.Row):
        existing_row.controls = tabs
        existing_row.spacing = 2
        row = existing_row
    else:
        row = ft.Row(controls=tabs, spacing=2, scroll=ft.ScrollMode.AUTO)
    if strip is None:
        strip = ft.Container(
            content=row,
            height=32,
            padding=ft.Padding.only(left=8, right=8, top=2, bottom=2),
            bgcolor=tokens.bg_base,
            border=ft.Border.only(bottom=ft.BorderSide(1, tokens.line_subtle)),
            key=f"pane-tabs-{pane.id}",
            on_click=lambda _e: on_activate(pane.id, pane.active_tab_id or ""),
        )
    else:
        strip.content = row
        strip.bgcolor = tokens.bg_base
        strip.border = ft.Border.only(bottom=ft.BorderSide(1, tokens.line_subtle))
    if target is None:
        target = ft.DragTarget(
            group="workspace",
            content=strip,
            on_accept=lambda event: on_drag_accept(event, pane.id, None),
            key=f"pane-tabs-target-{pane.id}",
        )
    return target, strip


__all__ = ["Layout", "build_pane_tabs", "build_sidebar", "layout_for"]
