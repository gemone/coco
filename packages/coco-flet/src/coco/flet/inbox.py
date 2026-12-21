"""The resource-driven inbox list/detail and Inspector context bar.

Both panels aggregate projected views across every live runtime: inbox items
come from resources declaring an ``inbox`` surface view and the Inspector
groups resources declaring an ``inspector`` surface view by kind. Nothing here
knows a functional panel or tool name; the runtime-prefixed identity keeps
items from different runtimes distinct.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import flet as ft
from coco.agent.front_kernel import KernelView
from coco.flet import components, icons, widgets
from coco.flet.i18n import t
from coco.flet.resource_views import render_inbox, render_view


def _muted(tokens: Any) -> Any:
    return getattr(tokens, "text_secondary", ft.Colors.ON_SURFACE_VARIANT)


def _text(tokens: Any) -> Any:
    return getattr(tokens, "text_primary", ft.Colors.ON_SURFACE)


def _line(tokens: Any) -> Any:
    return getattr(tokens, "line_subtle", ft.Colors.OUTLINE_VARIANT)


def _source(controller: Any, item: KernelView) -> str:
    project = controller.project_of_runtime(item.runtime)
    parts = [part for part in (project, item.runtime) if part]
    return " / ".join(parts)


def _submit_action(controller: Any, item: KernelView, action: Any) -> None:
    if not hasattr(action, "get"):
        return
    controller.trigger_action(item.runtime, item, action)


def build_inbox(
    controller: Any,
    tokens: Any = None,
    *,
    emphasized: bool = False,
    dock_handle: ft.Control | None = None,
    on_close: Callable[[], None] | None = None,
) -> ft.Control:
    """The inbox context bar: the aggregated list or one item's detail."""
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


def _inbox_card(
    controller: Any,
    item: KernelView,
    tokens: Any,
    keys: Mapping[str, str],
) -> ft.Control:
    return render_inbox(
        item.view,
        tokens=tokens,
        keys=keys,
        on_action=lambda action: _submit_action(controller, item, action),
        on_open=lambda: controller.open_inbox_detail(
            controller.inbox_item_id(item)
        ),
        source=_source(controller, item),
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
    total = sum(counts.values())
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

    keys = controller.action_keys
    cards = [
        _inbox_card(controller, item, tokens, keys)
        for item in controller.inbox_views()
    ]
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
    item = controller.inbox_view(item_id)
    back = widgets.flat_button(t("← 返回"), controller.close_inbox_detail, tokens, compact=True)
    if item is None:
        return ft.Column(
            controls=[
                back,
                ft.Text(t("该条目已处理或不再存在"), size=12, color=_muted(tokens)),
            ],
            spacing=8,
            expand=True,
        )
    rows: list[ft.Control] = [
        back,
        render_inbox(
            item.view,
            tokens=tokens,
            keys=controller.action_keys,
            on_action=lambda action, item=item: _submit_action(
                controller, item, action
            ),
            detail=True,
            source=_source(controller, item),
        ),
    ]
    if item.runtime in controller.views:
        rows.append(
            widgets.flat_button(
                t("在会话中打开 ↗"),
                lambda runtime=item.runtime: controller.open_workbench(runtime),
                tokens,
                compact=True,
            )
        )
    return ft.Column(controls=rows, spacing=8, expand=True, scroll=ft.ScrollMode.AUTO)


def _kind_name(kind: str) -> str:
    return kind.rsplit("/", 1)[-1]


def build_inspector(
    controller: Any,
    runtime: str,
    tokens: Any = None,
    *,
    dock_handle: ft.Control | None = None,
    on_close: Callable[[], None] | None = None,
) -> ft.Control:
    """The context bar: inspector surface views aggregated across runtimes."""
    from coco.flet import theme

    tokens = tokens or theme.DARK
    rid = runtime or controller.active_runtime or ""
    view = controller.views.get(rid)
    if view is None and not controller.inbox_views("all"):
        return ft.Column(
            controls=[
                ft.Text("Inspector", size=13, color=_text(tokens)),
                ft.Text(t("无活动会话"), size=12, color=_muted(tokens)),
            ],
            spacing=8,
            expand=True,
        )
    summary = controller.summary(rid) if rid in controller.views else None
    live = bool(view is not None and view.state.connected and summary is not None and summary.state not in ("exited", "failed"))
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
    subtitle_text = ""
    if summary is not None:
        title = t(summary.title) if summary.title == "当前会话" else summary.title
        entry = controller.project_for(rid)
        project = entry.name if entry is not None else ""
        subtitle_text = f"{title} · {project}" if project else title
    subtitle = ft.Text(
        subtitle_text,
        size=11,
        color=_muted(tokens),
        overflow=ft.TextOverflow.ELLIPSIS,
    )
    header_box = ft.Container(
        content=ft.Column(controls=[header, subtitle], spacing=3, tight=True),
        padding=ft.Padding.only(bottom=8),
        border=ft.Border.only(bottom=ft.BorderSide(1, _line(tokens))),
    )

    views = list(controller.kernel.views(surface="inspector"))
    # Group by projected kind, active runtime first, then runtime identity.
    views.sort(
        key=lambda item: (
            item.runtime != rid,
            item.runtime,
            item.kind,
            item.namespace,
            item.name,
            item.view.view,
        )
    )
    controls: list[ft.Control] = [header_box]
    if not views:
        controls.append(
            ft.Text(t("暂无上下文"), size=11.5, color=_muted(tokens))
        )
        return ft.Column(controls=controls, spacing=8, expand=True, scroll=ft.ScrollMode.AUTO)

    current_kind: tuple[str, str] | None = None
    group_rows: list[ft.Control] = []
    for item in views:
        group = (item.runtime, item.kind)
        if group != current_kind:
            if group_rows:
                controls.append(
                    components.card(
                        ft.Column(controls=group_rows, spacing=6, tight=True),
                        tokens,
                        padding=10,
                        radius=8,
                    )
                )
                group_rows = []
            current_kind = group
            project = controller.project_of_runtime(item.runtime)
            prefix = " · ".join(part for part in (project, item.runtime, _kind_name(item.kind)) if part)
            controls.append(
                ft.Row(
                    controls=[
                        components.section_label(prefix, tokens),
                    ],
                    spacing=4,
                )
            )
        group_rows.append(render_view(item.view, tokens=tokens))
    if group_rows:
        controls.append(
            components.card(
                ft.Column(controls=group_rows, spacing=6, tight=True),
                tokens,
                padding=10,
                radius=8,
            )
        )
    return ft.Column(controls=controls, spacing=8, expand=True, scroll=ft.ScrollMode.AUTO)


__all__ = ["build_inbox", "build_inspector"]
