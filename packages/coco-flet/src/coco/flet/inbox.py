"""The inbox list/detail and the workbench Inspector context bar."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import flet as ft
from coco.agent.present import char_count
from coco.flet import components, icons, widgets
from coco.flet.i18n import t
from coco.flet.inspector import ChangeCard

_MONO = "monospace"


def _muted(tokens: Any) -> Any:
    return getattr(tokens, "text_secondary", ft.Colors.ON_SURFACE_VARIANT)


def _tertiary(tokens: Any) -> Any:
    return getattr(tokens, "text_tertiary", ft.Colors.ON_SURFACE_VARIANT)


def _text(tokens: Any) -> Any:
    return getattr(tokens, "text_primary", ft.Colors.ON_SURFACE)


def _line(tokens: Any) -> Any:
    return getattr(tokens, "line_subtle", ft.Colors.OUTLINE_VARIANT)


def _stamp(created_at: float) -> str:
    try:
        return datetime.fromtimestamp(created_at).astimezone().strftime("%H:%M")
    except (OSError, ValueError, OverflowError):
        return ""


def _icon_for(item: Any) -> tuple[str, str]:
    if item.kind == "approval":
        return ("warning", "warn")
    if item.category == "failed":
        return ("error", "error")
    return ("success", "ok")


def _action_chord(controller: Any, action: str) -> str:
    return controller.action_keys.get(action, "")


def build_inbox(
    controller: Any,
    tokens: Any = None,
    *,
    emphasized: bool = False,
    dock_handle: ft.Control | None = None,
    on_close: Callable[[], None] | None = None,
) -> ft.Control:
    """The inbox context bar: list or the selected item's detail."""
    from coco.flet import theme

    tokens = tokens or theme.DARK
    detail_id = controller.inbox_detail
    if detail_id is not None:
        return _inbox_detail(controller, tokens, detail_id)
    return _inbox_list(
        controller,
        tokens,
        emphasized=emphasized,
        dock_handle=dock_handle,
        on_close=on_close,
    )


def _inbox_list(
    controller: Any,
    tokens: Any,
    *,
    emphasized: bool = False,
    dock_handle: ft.Control | None = None,
    on_close: Callable[[], None] | None = None,
) -> ft.Column:
    counts = controller.inbox_counts()
    total = counts.get("decision", 0) + counts.get("done", 0) + counts.get("failed", 0)
    header_controls: list[ft.Control] = [
        icons.glyph(
            "inbox_active" if emphasized else "inbox",
            size=13,
            tokens=tokens,
        ),
        ft.Text(
            t("收件箱"),
            size=13,
            weight=ft.FontWeight.W_600,
            color=tokens.accent if emphasized else _text(tokens),
        ),
        ft.Text(t("{total} 待处理", total=total), size=11, color=_muted(tokens)),
        ft.Container(expand=True),
    ]
    if dock_handle is not None:
        header_controls.append(dock_handle)
    if on_close is not None:
        header_controls.append(
            widgets.icon_button(
                "close",
                on_close,
                tokens,
                tooltip="close context bar",
                size=15,
            )
        )
    header = ft.Container(
        content=ft.Row(controls=header_controls, spacing=8),
        bgcolor=ft.Colors.with_opacity(0.10, tokens.accent) if emphasized else None,
        border=ft.Border.all(
            1,
            ft.Colors.with_opacity(0.30, tokens.accent) if emphasized else "#00000000",
        ),
        border_radius=6,
        padding=ft.Padding.symmetric(horizontal=8, vertical=6),
    )

    filter_tabs: list[ft.Control] = []
    for name, label in (
        ("all", t("全部")),
        ("decision", t("待决定")),
        ("done", t("完成")),
        ("failed", t("失败")),
    ):
        active = controller.inbox_filter == name
        color = tokens.accent if active else _muted(tokens)
        count = total if name == "all" else counts.get(name, 0)
        filter_tabs.append(
            ft.Container(
                content=ft.Text(
                    f"{label} {count}",
                    size=11.5,
                    color=color,
                    weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                ),
                padding=ft.Padding.symmetric(horizontal=7, vertical=4),
                border_radius=5,
                bgcolor=ft.Colors.with_opacity(0.12, tokens.accent) if active else None,
                on_click=lambda _e, key=name: controller.set_inbox_filter(key),
            )
        )
    tabs = ft.Row(controls=filter_tabs, spacing=4, wrap=True)

    items = controller.inbox_items()
    cards: list[ft.Control] = []
    for item in items:
        icon_name, tone = _icon_for(item)
        color = icons.tone_color(tokens, tone)
        if item.kind == "approval":
            heading = t("需要批准")
        elif item.category == "failed":
            heading = t("会话失败") if item.kind == "failed" else t("任务失败")
        else:
            heading = t("任务完成") if item.kind == "task" else t("已完成")
        source = " / ".join(part for part in (item.project, item.session or "") if part)
        preview_text = f"{item.tool}  {item.preview}" if item.tool else item.preview
        card_rows: list[ft.Control] = [
            ft.Row(
                controls=[
                    components.icon_badge(icon_name, tokens, tone=tone, size=22),
                    ft.Text(
                        heading,
                        size=12,
                        weight=ft.FontWeight.W_600,
                        color=_text(tokens),
                        expand=True,
                    ),
                    ft.Text(_stamp(item.created_at), size=10.5, color=_tertiary(tokens)),
                ],
                spacing=7,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            ft.Text(source or "session", size=11, color=_muted(tokens)),
        ]
        if item.tool:
            card_rows.append(
                ft.Container(
                    content=ft.Text(
                        preview_text,
                        font_family=_MONO,
                        size=11,
                        color=_muted(tokens),
                        max_lines=2,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    ),
                    bgcolor=tokens.bg_subtle,
                    border=ft.Border.all(1, _line(tokens)),
                    border_radius=4,
                    padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                )
            )
        else:
            card_rows.append(
                ft.Text(
                    preview_text,
                    size=11.5,
                    color=_muted(tokens),
                    max_lines=2,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
        card_rows.append(
            ft.Row(
                controls=[
                    ft.Container(expand=True),
                    widgets.flat_button(
                        t("查看"),
                        lambda item_id=item.id: controller.open_inbox_detail(item_id),
                        tokens,
                        compact=True,
                    ),
                ],
                spacing=4,
            )
        )
        cards.append(
            components.card(
                ft.Column(controls=card_rows, spacing=5, tight=True),
                tokens,
                padding=ft.Padding.only(left=11, right=10, top=9, bottom=9),
                radius=10,
                tone=tone,
            )
        )
    if not cards:
        cards.append(
            components.empty_state(
                tokens,
                icon_name="success",
                title=t("暂无待处理项"),
                top_padding=30,
                bottom_padding=30,
            )
        )
    return ft.Column(
        controls=[header, tabs, ft.Container(height=1, bgcolor=_line(tokens)), *cards],
        spacing=9,
        expand=True,
        scroll=ft.ScrollMode.AUTO,
    )


def _inbox_detail(controller: Any, tokens: Any, item_id: str) -> ft.Column:
    item = controller.inbox_item(item_id)
    back = widgets.flat_button(t("← 返回"), controller.close_inbox_detail, tokens, compact=True)
    if item is None:
        return ft.Column(
            controls=[back, ft.Text(t("该条目已处理或不再存在"), size=12, color=_muted(tokens))],
            spacing=8,
            expand=True,
        )
    icon_name, _tone = _icon_for(item)
    rows: list[ft.Control] = [
        back,
        ft.Row(
            controls=[
                components.icon_badge(icon_name, tokens, tone=_tone, size=22),
                ft.Text(
                    t("待决定")
                    if item.kind == "approval"
                    else (t("失败") if item.category == "failed" else t("完成")),
                    size=13,
                    weight=ft.FontWeight.W_600,
                    color=_text(tokens),
                ),
                ft.Container(expand=True),
                ft.Text(_stamp(item.created_at), size=10.5, color=_tertiary(tokens)),
            ],
            spacing=6,
        ),
        _meta_row(t("项目"), item.project or "-", tokens),
        _meta_row(t("会话"), item.session or "-", tokens),
        _meta_row(t("工作目录"), item.cwd or "-", tokens, mono=True),
    ]
    if item.tool:
        rows.append(_meta_row(t("工具"), item.tool, tokens, mono=True))
    rows.append(
        ft.Container(
            content=ft.Text(
                item.preview or item.summary,
                selectable=True,
                font_family=_MONO,
                size=11.5,
                color=_text(tokens),
            ),
            bgcolor=tokens.bg_subtle,
            border=ft.Border.all(1, _line(tokens)),
            border_radius=6,
            padding=8,
        )
    )
    if item.kind == "approval":
        submitted = item.status == "submitted"
        if submitted:
            rows.append(
                ft.Text(t("已提交, 等待会话确认"), size=11.5, color=tokens.warn)
            )
        action_row: list[ft.Control] = []
        for decision, label, action in (
            ("allow", t("允许"), "approve"),
            ("deny", t("拒绝"), "refuse"),
            ("always", t("始终"), "always"),
        ):
            chord = _action_chord(controller, action)
            text = f"{label} ({chord})" if chord else label
            action_row.append(
                widgets.flat_button(
                    text,
                    lambda decision=decision, item_id=item.id, runtime=item.runtime: controller.spawn(
                        controller.answer_approval(runtime, decision, item_id)
                    ),
                    tokens,
                    primary=decision == "allow",
                    danger=decision == "deny",
                    disabled=submitted,
                    compact=True,
                )
            )
        action_row.append(
            widgets.flat_button(
                t("在会话中打开 ↗"),
                lambda runtime=item.runtime: controller.open_workbench(runtime),
                tokens,
                compact=True,
            )
        )
        rows.append(ft.Row(controls=action_row, spacing=6, wrap=True))
    else:
        rows.append(ft.Text(item.summary, size=12, color=_muted(tokens), selectable=True))
        if item.runtime in controller.views:
            rows.append(
                widgets.flat_button(
                    t("打开会话"),
                    lambda runtime=item.runtime: controller.open_workbench(runtime),
                    tokens,
                    compact=True,
                )
            )
    return ft.Column(controls=rows, spacing=8, expand=True, scroll=ft.ScrollMode.AUTO)


def _meta_row(label: str, value: str, tokens: Any, *, mono: bool = False) -> ft.Row:
    return ft.Row(
        controls=[
            ft.Text(label, size=11, color=_tertiary(tokens), width=64),
            ft.Text(
                value,
                size=11.5,
                color=_text(tokens),
                font_family=_MONO if mono else None,
                selectable=True,
                expand=True,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
        ],
        spacing=6,
    )


def build_inspector(
    controller: Any,
    runtime: str,
    tokens: Any = None,
    *,
    dock_handle: ft.Control | None = None,
    on_close: Callable[[], None] | None = None,
) -> ft.Control:
    """The workbench context bar: Needs Decision + the Inspector tabs."""
    from coco.flet import theme

    tokens = tokens or theme.DARK
    view = controller.views.get(runtime)
    if view is None:
        return ft.Column(
            controls=[ft.Text("Inspector", size=13, color=_text(tokens)), ft.Text(t("无活动会话"), size=12, color=_muted(tokens))],
            spacing=8,
            expand=True,
        )
    state = view.state
    entry = controller.project_for(runtime)
    summary = controller.summary(runtime)
    live = state.connected and summary.state not in ("exited", "failed")
    header_controls: list[ft.Control] = [
        ft.Text("Inspector", size=13, weight=ft.FontWeight.W_600, color=_text(tokens)),
        ft.Container(expand=True),
        components.status_pill(
            "live" if live else "exited",
            "LIVE" if live else t("快照"),
            tokens,
            tone="ok" if live else "muted",
            mono=True,
            size=9.5,
        ),
    ]
    if dock_handle is not None:
        header_controls.append(dock_handle)
    if on_close is not None:
        header_controls.append(
            widgets.icon_button(
                "close",
                on_close,
                tokens,
                tooltip="close inspector",
                size=15,
            )
        )
    header = ft.Row(controls=header_controls, spacing=6)
    title = t(summary.title) if summary.title == "当前会话" else summary.title
    subtitle = ft.Text(
        f"{title} · {entry.name if entry is not None else ''}",
        size=11,
        color=_muted(tokens),
        overflow=ft.TextOverflow.ELLIPSIS,
    )
    header_box = ft.Container(
        content=ft.Column(controls=[header, subtitle], spacing=3, tight=True),
        padding=ft.Padding.only(bottom=8),
        border=ft.Border.only(bottom=ft.BorderSide(1, _line(tokens))),
    )
    controls: list[ft.Control] = [
        header_box,
        _needs_decision(controller, runtime, tokens),
    ]

    tabs = [("changes", "Changes"), ("tasks", "Tasks"), ("files", "Files"), ("usage", "Usage")]
    current_tab = controller.inspector_tab(runtime)
    tab_controls: list[ft.Control] = []
    for key, label in tabs:
        active = key == current_tab
        tab_controls.append(
            ft.Container(
                content=ft.Text(
                    label,
                    size=11.5,
                    color=tokens.accent if active else _muted(tokens),
                    weight=ft.FontWeight.W_600 if active else ft.FontWeight.W_400,
                ),
                padding=ft.Padding.only(left=8, right=8, top=6, bottom=6),
                border=ft.Border.only(
                    bottom=ft.BorderSide(2, tokens.accent if active else "#00000000")
                ),
                on_click=lambda _e, tab=key: controller.set_inspector_tab(runtime, tab),
            )
        )
    controls.append(
        ft.Container(
            content=ft.Row(controls=tab_controls, spacing=2, scroll=ft.ScrollMode.AUTO),
            border=ft.Border.only(bottom=ft.BorderSide(1, _line(tokens))),
        )
    )
    if current_tab == "changes":
        controls.append(_changes_tab(controller, runtime, state, tokens))
    elif current_tab == "tasks":
        controls.append(_tasks_tab(controller, runtime, state, tokens))
    elif current_tab == "files":
        controls.append(_files_tab(controller, runtime, state, tokens, entry))
    else:
        controls.append(_usage_tab(state, tokens))
    return ft.Column(controls=controls, spacing=8, expand=True, scroll=ft.ScrollMode.AUTO)


def _needs_decision(controller: Any, runtime: str, tokens: Any) -> ft.Column:
    approvals = controller.pending_approvals()
    rows: list[ft.Control] = [
        ft.Row(
            controls=[
                ft.Text(
                    t("需要决定 {count}", count=len(approvals)),
                    size=11.5,
                    weight=ft.FontWeight.W_600,
                    color=_text(tokens),
                ),
            ],
            spacing=6,
        )
    ]
    if not approvals:
        rows.append(ft.Text(t("无待决定项"), size=11.5, color=_muted(tokens)))
        return ft.Column(controls=rows, spacing=6, tight=True)
    for notice, rid in approvals:
        entry = controller.project_for(rid)
        heading = f"{icons.symbol('warning')} {(entry.name if entry is not None else 'project')} / {notice.session or 'session'}"
        card_rows: list[ft.Control] = [
            ft.Text(heading, size=11.5, weight=ft.FontWeight.W_600, color=tokens.warn),
            ft.Text(
                f"{notice.tool}  {notice.preview}",
                font_family=_MONO,
                size=11,
                color=_muted(tokens),
                max_lines=3,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
        ]
        if rid == runtime:
            if notice.submitted is not None:
                card_rows.append(ft.Text(t("已提交, 等待会话确认"), size=11, color=tokens.warn))
            buttons: list[ft.Control] = []
            for decision, label, action in (
                ("allow", t("允许"), "approve"),
                ("deny", t("拒绝"), "refuse"),
                ("always", t("始终"), "always"),
            ):
                chord = _action_chord(controller, action)
                text = f"{label} ({chord})" if chord else label
                buttons.append(
                    widgets.flat_button(
                        text,
                        lambda rid=rid, decision=decision, notice=notice: controller.spawn(
                            controller.answer_approval(rid, decision, notice.id)
                        ),
                        tokens,
                        primary=decision == "allow",
                        danger=decision == "deny",
                        disabled=notice.submitted is not None,
                        compact=True,
                    )
                )
            card_rows.append(ft.Row(controls=buttons, spacing=4, wrap=True))
        else:
            card_rows.append(
                widgets.flat_button(
                    t("前往审批"),
                    lambda rid=rid: controller.open_workbench(rid),
                    tokens,
                    compact=True,
                )
            )
        rows.append(
            components.card(
                ft.Column(controls=card_rows, spacing=5, tight=True),
                tokens,
                padding=ft.Padding.only(left=10, right=9, top=8, bottom=8),
                radius=8,
                tone="warn",
            )
        )
    return ft.Column(controls=rows, spacing=6, tight=True)


def _changes_tab(controller: Any, runtime: str, state: Any, tokens: Any) -> ft.Control:
    if not state.changes:
        return ft.Text(t("本轮未改动文件"), size=11.5, color=_muted(tokens))
    selected = state.selected_change
    rows: list[ft.Control] = []
    for index, card in enumerate(state.changes):
        change = card.change
        active = index == selected
        rows.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        ft.Text(
                            change.verb,
                            size=10.5,
                            color=_muted(tokens),
                            width=52,
                        ),
                        ft.Text(
                            change.path,
                            font_family=_MONO,
                            size=11,
                            color=_text(tokens),
                            expand=True,
                            overflow=ft.TextOverflow.ELLIPSIS,
                        ),
                        ft.Text(
                            f"+{change.added} -{change.removed}",
                            font_family=_MONO,
                            size=10.5,
                            color=_muted(tokens),
                        ),
                    ],
                    spacing=4,
                ),
                padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                border_radius=4,
                bgcolor=tokens.bg_subtle if active else None,
                on_click=lambda _e, index=index: controller.select_change(runtime, index),
            )
        )
    chosen = state.changes[min(selected, len(state.changes) - 1)] if state.changes else None
    controls: list[ft.Control] = [*rows]
    if chosen is not None:
        controls.append(ChangeCard(chosen.change, expanded=True).control)
    return ft.Column(controls=controls, spacing=6, tight=True)


def _tasks_tab(controller: Any, runtime: str, state: Any, tokens: Any) -> ft.Control:
    tasks = list(state.tasks.values())
    if not tasks:
        return ft.Text(t("暂无后台任务"), size=11.5, color=_muted(tokens))
    rows: list[ft.Control] = []
    for task in tasks:
        duration = ""
        if task.finished_at and task.started_at:
            duration = f"{max(0.0, task.finished_at - task.started_at):.1f}s"
        header_controls: list[ft.Control] = [
            ft.Text(task.state, size=11, color=tokens.ok if task.state == "running" else _muted(tokens)),
            ft.Text(
                task.command,
                font_family=_MONO,
                size=11,
                color=_text(tokens),
                expand=True,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
        ]
        if task.state == "running":
            header_controls.append(
                widgets.flat_button(
                    t("停止"),
                    lambda task_id=task.id: controller.spawn(
                        controller.stop_task(runtime, task_id)
                    ),
                    tokens,
                    danger=True,
                    compact=True,
                )
            )
        meta_parts = []
        if task.exit_code is not None:
            meta_parts.append(f"exit {task.exit_code}")
        if duration:
            meta_parts.append(duration)
        if task.cwd:
            meta_parts.append(task.cwd)
        rows.append(
            ft.Container(
                content=ft.Column(
                    controls=[
                        ft.Row(controls=header_controls, spacing=6),
                        ft.Text(" · ".join(meta_parts), size=10.5, color=_muted(tokens)),
                    ],
                    spacing=2,
                    tight=True,
                ),
                bgcolor=tokens.bg_raised,
                border=ft.Border.all(1, _line(tokens)),
                border_radius=8,
                padding=8,
            )
        )
    return ft.Column(controls=rows, spacing=6, tight=True)


def _files_tab(controller: Any, runtime: str, state: Any, tokens: Any, entry: Any) -> ft.Control:
    touched: list[str] = []
    for card in state.changes:
        path = card.change.path
        if path not in touched:
            touched.append(path)
    rows: list[ft.Control] = []
    if entry is not None:
        rows.append(
            ft.Row(
                controls=[
                    ft.Text("project", size=10.5, color=_muted(tokens), width=60),
                    ft.Text(
                        str(entry.root),
                        font_family=_MONO,
                        size=11,
                        color=_muted(tokens),
                        selectable=True,
                        expand=True,
                    ),
                ],
                spacing=6,
            )
        )
    if not touched:
        rows.append(ft.Text(t("本轮未触碰文件"), size=11.5, color=_muted(tokens)))
    rows.extend(
        ft.Container(
            content=ft.Text(
                path,
                font_family=_MONO,
                size=11,
                color=_text(tokens),
                selectable=True,
                overflow=ft.TextOverflow.ELLIPSIS,
            ),
            padding=ft.Padding.symmetric(horizontal=6, vertical=4),
            border_radius=4,
            bgcolor=tokens.bg_subtle,
        )
        for path in touched
    )
    return ft.Column(controls=rows, spacing=6, tight=True)


def _usage_tab(state: Any, tokens: Any) -> ft.Control:
    if not state.usage_log:
        return ft.Text(t("尚无用量记录"), size=11.5, color=_muted(tokens))
    last_in = state.usage_log[-1][0]
    total = sum(i + o for i, o in state.usage_log)
    rows: list[ft.Control] = [
        ft.Text(f"ctx {char_count(last_in)}", font_family=_MONO, size=11, color=_text(tokens)),
        ft.Text(f"tok {char_count(total)}", font_family=_MONO, size=11, color=_text(tokens)),
        ft.Text(t("每次调用"), size=11, color=_muted(tokens)),
    ]
    rows.extend(
        ft.Text(
            f"call {index}  in {char_count(i)}  out {char_count(o)}",
            font_family=_MONO,
            size=10.5,
            color=_muted(tokens),
        )
        for index, (i, o) in enumerate(state.usage_log, 1)
    )
    return ft.Column(controls=rows, spacing=4, tight=True)


__all__ = ["build_inbox", "build_inspector"]
