"""Per-runtime workbench: session header, transcript, composer and approval bar."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from pathlib import Path
import shlex
import socket
from typing import Any, cast

import flet as ft
from coco.agent import attachments
from coco.flet import panels as panel_surfaces
from coco.flet import components, icons, widgets
from coco.flet.composer import (
    attachment_summary,
    completion_candidates,
    mention_candidates,
    mention_prefix,
    trailing_backslashes,
)
from coco.flet.editor import project_files
from coco.flet.i18n import t
from coco.flet.status import state_text

_MONO = "monospace"
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


class WorkbenchView:
    """Persistent widget tree for one runtime's session pane."""

    def __init__(
        self,
        runtime: str,
        controller: Any,
        *,
        tokens_provider: Callable[[], Any] | None = None,
        on_text_dialog: Callable[[str, str], None] | None = None,
        on_pick_image: Callable[[], None] | None = None,
        on_open_approvals: Callable[[], None] | None = None,
        on_open_palette: Callable[[], None] | None = None,
        on_open_usage: Callable[[], None] | None = None,
        on_focus: Callable[[], None] | None = None,
        on_toast: Callable[[str], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.controller = controller
        self._tokens_provider = tokens_provider
        self.on_text_dialog = on_text_dialog
        self.on_pick_image = on_pick_image
        self.on_open_approvals = on_open_approvals
        self.on_open_palette = on_open_palette
        self.on_open_usage = on_open_usage
        self.on_focus = on_focus
        self.on_toast = on_toast
        self.available_width: int | None = None
        self._completion: list[tuple[str, str]] = []
        self._completion_index = 0
        self._completion_mode = "command"
        self._mention_root: Path | None = None
        self._mention_files: tuple[str, ...] = ()
        self._editor_focused = True
        self._drop_active = False
        self._pending_paths: list[str] = []
        self._attach_label = ft.Text("", size=10.5, visible=False)
        self._build()

    @property
    def state(self) -> Any:
        return self.controller.views[self.runtime].state

    def _tokens(self) -> Any:
        if self._tokens_provider is not None:
            return self._tokens_provider()
        from coco.flet import theme

        return theme.DARK



    def set_available_width(self, width: int) -> None:
        self.available_width = max(180, int(width))

    def _available_width(self) -> int:
        if self.available_width is not None:
            return self.available_width
        return self.controller.transcript_width()

    def _editor_focus(self, event: Any = None) -> None:
        self._editor_focused = True
        if self.on_focus is not None:
            self.on_focus()

    def _editor_blur(self, event: Any = None) -> None:
        self._editor_focused = False

    def _build(self) -> None:
        tokens = self._tokens()
        self._header_box = ft.Container(
            height=38,
            padding=ft.Padding.symmetric(horizontal=16),
            border=ft.Border.only(bottom=ft.BorderSide(1, tokens.line_subtle)),
            bgcolor=tokens.bg_pane,
        )
        command_badge = components.badge(
            t("/ 命令"), tokens, tone="muted", size=10.5,
            padding=ft.Padding.symmetric(horizontal=7, vertical=3),
        )
        command_badge.tooltip = t("打开命令补全")
        command_badge.on_click = lambda _e: self._insert_trigger("/")
        file_badge = components.badge(
            t("@ 文件"), tokens, tone="muted", size=10.5,
            padding=ft.Padding.symmetric(horizontal=7, vertical=3),
        )
        file_badge.tooltip = t("引用项目文件或图片")
        file_badge.on_click = lambda _e: self._insert_trigger("@")
        search_badge = components.badge(
            t("Ctrl+K 搜索"), tokens, tone="muted", size=10.5,
            padding=ft.Padding.symmetric(horizontal=7, vertical=3),
        )
        search_badge.tooltip = t("打开命令与搜索")
        search_badge.on_click = lambda _e: self._open_palette()
        self._empty_state = components.empty_state(
            tokens,
            icon_name="brand",
            title=t("开始对话"),
            subtitle=t("输入消息开始 · 使用 / 命令、@ 引用文件"),
            actions=[command_badge, file_badge, search_badge],
            top_padding=72,
            bottom_padding=24,
        )
        self._transcript = ft.Column(
            controls=[],
            spacing=10,
            scroll=ft.ScrollMode.AUTO,
            auto_scroll=True,
            expand=True,
        )
        self._transcript_box = ft.Container(
            content=self._transcript,
            expand=True,
            bgcolor=tokens.bg_pane,
            padding=ft.Padding.only(left=20, right=20, top=14, bottom=10),
        )
        self._bar_box = ft.Container(visible=False)
        self._completion_box = ft.Container(visible=False)
        self._model_menu_box = ft.Container(visible=False)
        self._attachment_row = ft.Row(controls=[], spacing=8, wrap=True, visible=False)
        self._attachment_caption_row = ft.Row(controls=[], spacing=10, wrap=True, visible=False)

        self.editor = ft.TextField(
            value="",
            hint_text=t("给 coco 发消息…"),
            multiline=True,
            min_lines=2,
            max_lines=10,
            shift_enter=True,
            filled=False,
            border=ft.NoInputBorder(),
            text_size=13,
            text_align=ft.TextAlign.LEFT,
            text_vertical_align=ft.VerticalAlignment.START,
            color=tokens.text_primary,
            hint_style=ft.TextStyle(color=tokens.text_tertiary, size=13),
            expand=True,
            autofocus=True,
            on_submit=self.submit,
            on_change=self._editor_changed,
            key=f"composer-editor-{self.runtime}",
            on_focus=self._editor_focus,
            on_blur=self._editor_blur,
            cursor_color=tokens.accent,
            selection_color=ft.Colors.with_opacity(0.25, tokens.accent),
            content_padding=ft.Padding.symmetric(horizontal=0, vertical=2),
        )
        self._model_selector_text = ft.Text(
            "",
            size=11.5,
            color=tokens.text_secondary,
            overflow=ft.TextOverflow.ELLIPSIS,
            expand=True,
        )
        self.model_selector = ft.Container(
            content=ft.Row(
                controls=[
                    icons.glyph("model_star", size=12, tokens=tokens),
                    self._model_selector_text,
                    icons.glyph("chevron_down", size=9, tokens=tokens),
                ],
                spacing=5,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            bgcolor=tokens.bg_pane,
            border=ft.Border.all(1, tokens.line_subtle),
            border_radius=6,
            padding=ft.Padding.symmetric(horizontal=8, vertical=5),
            tooltip=t("选择模型"),
            on_click=self._toggle_model_menu,
        )
        self.send_button = ft.IconButton(
            icon=icons.material("arrow_up"),
            icon_color=tokens.bg_base,
            bgcolor=tokens.accent,
            icon_size=18,
            width=32,
            height=32,
            tooltip="send",
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=16),
                padding=0,
                overlay_color=ft.Colors.with_opacity(0.14, tokens.bg_base),
            ),
            on_click=self.submit,
        )
        self.attach_button = ft.IconButton(
            icon=icons.material("add"),
            icon_color=tokens.text_secondary,
            icon_size=18,
            width=28,
            height=28,
            tooltip=t("添加图片"),
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=6),
                padding=0,
                overlay_color=ft.Colors.with_opacity(0.10, tokens.accent),
            ),
            on_click=self._attach_images,
        )
        self.approvals_button = widgets.icon_button(
            "shield",
            self._open_approvals,
            tokens,
            tooltip=t("审批与权限 · 打开待决定列表"),
            size=16,
        )
        self._usage_ring = ft.ProgressRing(
            value=0.0,
            width=16,
            height=16,
            stroke_width=2,
            color=tokens.text_tertiary,
            bgcolor=tokens.line_subtle,
        )
        self._usage_dot = ft.Container(
            width=4,
            height=4,
            border_radius=2,
            bgcolor=ft.Colors.TRANSPARENT,
        )
        self.usage_button = ft.Container(
            content=ft.Stack(
                controls=[self._usage_ring, self._usage_dot],
                width=16,
                height=16,
                alignment=ft.Alignment.CENTER,
            ),
            width=24,
            height=24,
            alignment=ft.Alignment.CENTER,
            border_radius=4,
            bgcolor=ft.Colors.TRANSPARENT,
            tooltip=ft.Tooltip(
                message=t("上下文用量"),
                trigger_mode=cast(Any, ft.TooltipTriggerMode.TAP),
            ),
        )
        self._toolbar = ft.Row(
            controls=[
                self.attach_button,
                self.approvals_button,
                ft.Container(expand=True),
                self.model_selector,
                self.usage_button,
                self.send_button,
            ],
            spacing=6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._composer = ft.Container(
            content=ft.Column(
                controls=[
                    self._attachment_row,
                    self._attachment_caption_row,
                    self._model_menu_box,
                    self._completion_box,
                    self.editor,
                    self._toolbar,
                ],
                spacing=8,
                tight=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            bgcolor=tokens.bg_raised,
            border=ft.Border.all(1, tokens.line_subtle),
            border_radius=14,
            padding=ft.Padding.only(left=14, right=14, top=12, bottom=10),
        )
        self._meta_left = ft.Row(
            controls=[],
            spacing=6,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
            expand=True,
        )
        self._hint_right = ft.Text(
            t("Enter 发送 · Shift+Enter 换行 · / 命令 · @ 文件"),
            size=10.5,
            color=tokens.text_tertiary,
        )
        self._hint_row = ft.Row(
            controls=[self._meta_left, self._hint_right],
            spacing=10,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._hint_text = self._hint_right
        self._composer_target = ft.DragTarget(
            group="workspace",
            content=self._composer,
            on_accept=self._composer_drop_accept,
            on_move=self._composer_drag_move,
            on_leave=self._composer_drag_leave,
            key=f"composer-drop-{self.runtime}",
        )
        self._dock_column = ft.Column(
            controls=[
                self._bar_box,
                self._composer_target,
                self._hint_row,
            ],
            spacing=8,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        self._dock_box = ft.Container(
            content=self._dock_column,
            padding=ft.Padding.only(left=16, right=16, top=8, bottom=10),
            border=ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle)),
            bgcolor=tokens.bg_pane,
        )
        self.control = ft.Column(
            controls=[self._header_box, self._transcript_box, self._dock_box],
            spacing=0,
            expand=True,
            key=f"workbench-{self.runtime}",
        )

    # -- sync ---------------------------------------------------------------

    def sync(self) -> None:
        tokens = self._tokens()
        state = self.state
        entry = self.controller.project_for(self.runtime)
        width = self._available_width()
        compact = width < 620

        runtime_state = self.controller.runtime_state(self.runtime)
        if state.approval is not None:
            status_icon, status_tone = "warning", "warn"
        else:
            status_icon, status_tone = icons.state_glyph(runtime_state)
        status_pill = components.status_pill(
            status_icon,
            _header_status(state, runtime_state),
            tokens,
            tone=status_tone,
        )
        header_controls: list[ft.Control] = [status_pill]
        if width >= 340:
            header_controls.append(
                ft.Text(
                    entry.display_path() if entry is not None else "",
                    font_family=_MONO,
                    size=11,
                    color=tokens.text_secondary,
                    expand=True,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            )
        if state.review and width >= 620:
            header_controls.append(components.badge("auto-review", tokens, tone="muted", size=10.5))
        self._header_box.padding = ft.Padding.symmetric(horizontal=10 if compact else 16)
        self._header_box.content = ft.Row(
            controls=header_controls,
            spacing=8 if compact else 10,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self._transcript_box.bgcolor = tokens.bg_pane
        self._transcript_box.padding = ft.Padding.only(
            left=12 if compact else 20,
            right=12 if compact else 20,
            top=10 if compact else 14,
            bottom=8 if compact else 10,
        )
        desired_transcript: list[ft.Control] = (
            [block.control for block in state.blocks]
            if state.blocks
            else [self._empty_state]
        )
        current_transcript = list(self._transcript.controls or [])
        if len(current_transcript) != len(desired_transcript) or any(
            current is not desired
            for current, desired in zip(current_transcript, desired_transcript, strict=True)
        ):
            self._transcript.controls = desired_transcript
        self._sync_bar(tokens, state)
        self._sync_model_menu(tokens, state)
        self._sync_composer(tokens, state, width)
        self._sync_attachments(tokens, state)
        self._sync_completion(tokens, state)

    def _sync_bar(self, tokens: Any, state: Any) -> None:
        if state.approval is not None:
            notice = state.approval
            if notice.submitted is None:
                content = panel_surfaces.bar_card(
                    notice.view,
                    chords=self.controller.action_keys,
                    tokens=tokens,
                    on_action=lambda value: self.controller.spawn(
                        self.controller.answer_approval(self.runtime, value, notice.id)
                    ),
                )
            else:
                content = ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Row(
                                controls=[
                                    icons.glyph("warning", size=11, tokens=tokens),
                                    ft.Text(
                                        "APPROVAL",
                                        size=11,
                                        weight=ft.FontWeight.W_600,
                                        color=tokens.warn,
                                    ),
                                ],
                                spacing=5,
                            ),
                            ft.Text(
                                notice.preview,
                                font_family=_MONO,
                                size=12,
                                color=tokens.text_primary,
                                selectable=True,
                            ),
                            ft.Text(t("已提交, 等待会话确认"), size=11.5, color=tokens.warn),
                        ],
                        spacing=6,
                        tight=True,
                    ),
                    bgcolor=tokens.bg_raised,
                    border=ft.Border.all(1, tokens.warn),
                    border_radius=8,
                    padding=10,
                )
            self._bar_box.content = content
            self._bar_box.visible = True
            return
        if state.bar is not None:
            name, view = state.bar
            self._bar_box.content = panel_surfaces.bar_card(
                view,
                chords=self.controller.action_keys,
                tokens=tokens,
                on_action=lambda value, panel=name: self.controller.spawn(
                    self.controller.submit_panel(self.runtime, panel, value)
                ),
            )
            self._bar_box.visible = True
            return
        self._bar_box.visible = False
        self._bar_box.content = None

    def _sync_model_menu(self, tokens: Any, state: Any) -> None:
        panel = state.panel
        if panel is None or getattr(panel[1], "kind", "") != "options":
            self._model_menu_box.visible = False
            self._model_menu_box.content = None
            return
        panel_name, view = panel
        options = tuple(getattr(view, "options", ()))
        rows: list[ft.Control] = []
        row_heights: list[int] = []
        for option in options:
            current = bool(getattr(option, "current", False))
            hint = getattr(option, "hint", "")
            text_controls: list[ft.Control] = [
                ft.Text(
                    option.label,
                    size=12,
                    weight=ft.FontWeight.W_600 if current else ft.FontWeight.W_400,
                    color=tokens.accent if current else tokens.text_primary,
                    overflow=ft.TextOverflow.ELLIPSIS,
                )
            ]
            if hint:
                text_controls.append(
                    ft.Text(
                        hint,
                        size=10.5,
                        color=tokens.text_secondary,
                        overflow=ft.TextOverflow.ELLIPSIS,
                    )
                )
            row_heights.append(44 if hint else 32)
            rows.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Container(
                                content=icons.glyph("success", size=11, tokens=tokens)
                                if current
                                else None,
                                width=16,
                                alignment=ft.Alignment.CENTER,
                            ),
                            ft.Column(controls=text_controls, spacing=1, tight=True, expand=True),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=ft.Padding.symmetric(horizontal=8, vertical=6),
                    border_radius=6,
                    bgcolor=ft.Colors.with_opacity(0.12, tokens.accent) if current else None,
                    on_click=lambda _e, panel=panel_name, value=option.value: self._choose_option(
                        panel, value
                    ),
                )
            )
        header_title = (
            t("选择模型")
            if panel_name == "model"
            else (getattr(view, "title", "") or panel_name)
        )
        header = ft.Row(
            controls=[
                ft.Text(
                    header_title,
                    size=11.5,
                    weight=ft.FontWeight.W_600,
                    color=tokens.text_primary,
                ),
                ft.Container(expand=True),
                widgets.icon_button(
                    "close",
                    self._close_model_menu,
                    tokens,
                    tooltip=t("关闭"),
                    size=12,
                ),
            ],
            spacing=6,
        )
        options_height = min(
            max(1, sum(row_heights) + 2 * max(0, len(row_heights) - 1)),
            240,
        )
        options_column = ft.Column(
            controls=rows,
            spacing=2,
            tight=True,
            scroll=ft.ScrollMode.AUTO,
            height=options_height,
        )
        self._model_menu_box.bgcolor = tokens.bg_pane
        self._model_menu_box.border = ft.Border.all(1, tokens.line_subtle)
        self._model_menu_box.border_radius = 8
        self._model_menu_box.padding = 7
        self._model_menu_box.content = ft.Column(
            controls=[
                header,
                ft.Container(height=1, bgcolor=tokens.line_subtle),
                options_column,
            ],
            spacing=6,
            tight=True,
        )
        self._model_menu_box.visible = True

    def _toggle_model_menu(self, _event: Any = None) -> None:
        state = self.state
        panel = state.panel
        if (
            panel is not None
            and panel[0] == "model"
            and getattr(panel[1], "kind", "") == "options"
        ):
            self._close_model_menu()
            return
        if self._locked(state):
            return
        self.controller.spawn(self.controller.run_command("model", self.runtime))

    def _close_model_menu(self) -> None:
        state = self.state
        if self._logical_panel(state):
            state.panel = None
            self.controller.notify()

    def _choose_model(self, value: str) -> None:
        self._choose_option("model", value)

    def _choose_option(self, panel_name: str, value: str) -> None:
        self.controller.spawn(
            self.controller.submit_panel(self.runtime, panel_name, value)
        )

    def _sync_composer(self, tokens: Any, state: Any, width: int = 880) -> None:
        locked = self._locked(state)
        running = state.turn_active
        compact = width < 620
        cramped = width < 420
        self._dock_box.padding = ft.Padding.only(
            left=8 if compact else 16,
            right=8 if compact else 16,
            top=6 if compact else 8,
            bottom=8 if compact else 10,
        )
        self._composer.padding = ft.Padding.only(
            left=10 if compact else 14,
            right=10 if compact else 14,
            top=8 if compact else 12,
            bottom=8 if compact else 10,
        )
        menu_open = self._logical_panel(state)
        self.editor.visible = not menu_open
        self.editor.disabled = locked
        self.attach_button.disabled = locked
        self.send_button.disabled = locked
        self._composer.opacity = 1.0 if not locked else 0.55
        self._composer.bgcolor = tokens.bg_raised
        self._composer.border = ft.Border.all(
            2 if self._drop_active else 1,
            tokens.accent
            if (
                self._drop_active
                or ((self._editor_focused or menu_open) and not locked)
            )
            else tokens.line_subtle,
        )
        self.send_button.icon_color = tokens.bg_base
        self.send_button.bgcolor = tokens.accent
        self.attach_button.icon_color = tokens.text_secondary
        if (self.editor.value or "") != state.draft:
            self.editor.value = state.draft
        if running and not locked:
            self.send_button.icon = icons.material("stop")
            self.send_button.tooltip = "stop"
            self.send_button.on_click = self._stop_turn
        else:
            self.send_button.icon = icons.material("arrow_up")
            self.send_button.tooltip = "send"
            self.send_button.on_click = self.submit
        model = state.model_label()
        if model == "no model selected":
            model = t("选择模型")
        if len(model) > 28:
            model = model[:27] + "…"
        selector_width = max(92, min(260, width - 178))
        self.model_selector.width = selector_width
        self._model_selector_text.value = model
        self._model_selector_text.color = tokens.accent if menu_open else tokens.text_secondary
        self.model_selector.bgcolor = (
            ft.Colors.with_opacity(0.12, tokens.accent) if menu_open else tokens.bg_pane
        )
        self.model_selector.border = ft.Border.all(
            1, tokens.accent if menu_open else tokens.line_subtle
        )
        usage = state.usage_log
        last_in = usage[-1][0] if usage else 0
        window = getattr(state, "context_window", None)
        if usage and isinstance(window, int) and not isinstance(window, bool) and window > 0:
            fraction = max(0.0, min(1.0, last_in / window))
            ring_color = (
                tokens.error
                if fraction >= 0.9
                else tokens.warn
                if fraction >= 0.7
                else tokens.accent
            )
        elif usage:
            fraction = 0.0
            ring_color = tokens.accent
        else:
            fraction = 0.0
            ring_color = tokens.text_tertiary
        self.usage_button.tooltip = ft.Tooltip(
            message=self.usage_tip_text(),
            trigger_mode=cast(Any, ft.TooltipTriggerMode.TAP),
            prefer_below=False,
            show_duration=ft.Duration(seconds=8),
            tap_to_dismiss=True,
            padding=ft.Padding.symmetric(horizontal=10, vertical=8),
            text_style=ft.TextStyle(
                size=11.5, color=tokens.text_primary, height=1.4
            ),
            decoration=ft.BoxDecoration(
                bgcolor=tokens.bg_raised,
                border=ft.Border.all(1, tokens.line_subtle),
                border_radius=ft.BorderRadius.all(6),
            ),
        )
        self._usage_ring.value = fraction
        self._usage_ring.color = ring_color
        self._usage_ring.bgcolor = tokens.line_subtle
        self._usage_dot.bgcolor = tokens.accent if usage else ft.Colors.TRANSPARENT
        self._sync_meta(tokens, width)
        if width >= 680:
            hint = t("Enter 发送 · Shift+Enter 换行 · / 命令 · @ 文件")
        elif width >= 480:
            hint = t("Enter 发送 · / 命令 · @ 文件")
        else:
            hint = t("/ 命令 · @ 文件")
        self._hint_right.value = hint
        self._hint_right.color = tokens.text_tertiary
        self._hint_row.visible = not locked and not cramped
        self._dock_box.bgcolor = tokens.bg_pane
        self._dock_box.border = ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle))

    def _sync_meta(self, tokens: Any, width: int = 880) -> None:
        entry = self.controller.project_for(self.runtime)
        controls: list[ft.Control] = []
        if width >= 620 or entry is None:
            controls.extend(
                [
                    icons.material_icon("computer", size=12, color=tokens.text_tertiary),
                    ft.Text(socket.gethostname(), size=10.5, color=tokens.text_tertiary),
                ]
            )
        if entry is not None:
            controls.extend(
                [
                    icons.material_icon("folder", size=12, color=tokens.text_tertiary),
                    ft.Text(entry.name, size=10.5, color=tokens.text_tertiary),
                ]
            )
            if width >= 760:
                branch = _git_branch(entry.root)
                if branch:
                    controls.extend(
                        [
                            icons.material_icon("branch", size=12, color=tokens.text_tertiary),
                            ft.Text(branch, size=10.5, color=tokens.text_tertiary),
                        ]
                    )
        self._meta_left.controls = controls

    def _logical_panel(self, state: Any) -> bool:
        """Whether an option panel is open; every options panel is a menu."""
        panel = state.panel
        return panel is not None and getattr(panel[1], "kind", "") == "options"

    def _locked(self, state: Any) -> bool:
        if state.approval is not None or state.bar is not None:
            return True
        panel = state.panel
        if panel is not None:
            _name, view = panel
            if getattr(view, "kind", "") != "options":
                return True
        return False

    def _typed_paths(self) -> list[str]:
        text = self.editor.value or ""
        if text.lstrip().startswith("/"):
            return []
        tokens = attachments.split_tokens(text)
        paths: list[str] = []
        for token in tokens:
            token = attachments.unquote(token)
            explicit = token.startswith("@")
            candidate = attachments.unquote(token[1:] if explicit else token)
            if not candidate:
                continue
            if not explicit and not ("/" in candidate or "\\" in candidate):
                continue
            path = Path(candidate).expanduser()
            if (
                path.is_file()
                and path.suffix.lower() in _IMAGE_SUFFIXES
                and str(path) not in paths
            ):
                paths.append(str(path))
        return paths

    def _attachment_paths(self) -> list[str]:
        paths = list(self._pending_paths)
        for path in self._typed_paths():
            if path not in paths:
                paths.append(path)
        return paths

    def _combined_text(self, text: str | None = None) -> str:
        base = (self.editor.value or "") if text is None else text
        if not self._pending_paths:
            return base
        suffix = " ".join(f"@{shlex.quote(path)}" for path in self._pending_paths)
        return f"{base.rstrip()} {suffix}".strip() if base.strip() else suffix

    def _sync_attachments(self, tokens: Any, state: Any) -> None:
        paths = self._attachment_paths()
        images: tuple[Any, ...] = ()
        line = self._combined_text()
        if any(char in line for char in ("@", "/", "\\")):
            try:
                _, images = attachments.parse(line)
            except attachments.AttachmentError:
                images = ()
        state.attached_preview = attachment_summary(images)
        cards: list[ft.Control] = []
        captions: list[ft.Control] = []
        for index, path in enumerate(paths):
            file_path = Path(path)
            if file_path.is_file():
                preview: ft.Control = ft.Image(
                    src=path,
                    width=104,
                    height=58,
                    fit=ft.BoxFit.COVER,
                    border_radius=6,
                )
            else:
                preview = ft.Container(
                    content=icons.glyph("file", size=18, tokens=tokens),
                    height=58,
                    alignment=ft.Alignment.CENTER,
                    bgcolor=tokens.bg_pane,
                    border_radius=6,
                )
            header = ft.Row(
                controls=[
                    components.badge(
                        f"#{index + 1}",
                        tokens,
                        tone="muted",
                        mono=True,
                        padding=ft.Padding.symmetric(horizontal=4, vertical=0),
                    ),
                    ft.Container(expand=True),
                    widgets.icon_button(
                        "close",
                        lambda i=index: self._remove_attachment(i),
                        tokens,
                        tooltip=t("移除图片"),
                        size=10,
                    ),
                ],
                spacing=2,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
            cards.append(
                ft.Container(
                    content=ft.Column(
                        controls=[header, preview],
                        spacing=3,
                        tight=True,
                    ),
                    width=112,
                    bgcolor=tokens.bg_subtle,
                    border=ft.Border.all(1, tokens.line_subtle),
                    border_radius=10,
                    padding=4,
                )
            )
            captions.append(
                ft.Row(
                    controls=[
                        icons.material_icon("image", size=12, color=tokens.text_tertiary),
                        ft.Text(
                            t("图片 #{index}", index=index + 1),
                            size=11,
                            color=tokens.text_secondary,
                        ),
                    ],
                    spacing=4,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                )
            )
        self._attachment_row.controls = cards
        self._attachment_row.visible = bool(cards)
        self._attachment_caption_row.controls = captions
        self._attachment_caption_row.visible = bool(captions)
        self._attach_label.visible = False

    def _sync_completion(self, tokens: Any, state: Any) -> None:
        if self._locked(state) or not self._completion:
            self._completion_box.visible = False
            self._completion_box.content = None
            return
        rows: list[ft.Control] = []
        for index, (name, summary) in enumerate(self._completion):
            active = index == self._completion_index
            if self._completion_mode == "file":
                is_image = Path(name).suffix.lower() in _IMAGE_SUFFIXES
                display = f"@{name}" if is_image else name
                label: ft.Control = ft.Text(
                    display,
                    font_family=_MONO,
                    size=12,
                    color=tokens.text_primary,
                    overflow=ft.TextOverflow.ELLIPSIS,
                    expand=True,
                )
                detail: ft.Control = ft.Text(summary, size=11, color=tokens.text_secondary)
            else:
                label = ft.Text(
                    f"/{name}",
                    font_family=_MONO,
                    size=12,
                    color=tokens.text_primary,
                )
                detail = ft.Text(
                    summary,
                    size=11,
                    color=tokens.text_secondary,
                    overflow=ft.TextOverflow.ELLIPSIS,
                    expand=True,
                )
            rows.append(
                ft.Container(
                    content=ft.Row(controls=[label, detail], spacing=10),
                    padding=ft.Padding.symmetric(horizontal=10, vertical=6),
                    border_radius=4,
                    bgcolor=tokens.bg_subtle if active else None,
                    on_click=lambda _e, index=index: self._choose_completion(index),
                )
            )
        list_height = min(max(1, len(rows)) * 32 + max(0, len(rows) - 1) * 2, 236)
        self._completion_box.content = ft.Container(
            content=ft.Column(
                controls=rows,
                spacing=2,
                tight=True,
                scroll=ft.ScrollMode.AUTO,
                height=list_height,
            ),
            bgcolor=tokens.bg_pane,
            border=ft.Border.all(1, tokens.line_subtle),
            border_radius=8,
            padding=4,
        )
        self._completion_box.visible = True

    # -- composer -----------------------------------------------------------

    def _editor_changed(self, event: Any = None) -> None:
        value = self.editor.value or ""
        self.state.draft = value
        self._refresh_completion(value)
        self.controller.notify()

    def _clear_completion(self) -> None:
        self._completion = []
        self._completion_index = 0
        self._completion_mode = "command"

    def _project_files(self) -> tuple[str, ...]:
        entry = self.controller.project_for(self.runtime)
        root = entry.root if entry is not None else Path.cwd()
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        if self._mention_root != resolved:
            self._mention_root = resolved
            self._mention_files = project_files(resolved)
        return self._mention_files

    def _refresh_completion(self, value: str) -> None:
        state = self.state
        if self._locked(state):
            self._clear_completion()
            return
        commands = completion_candidates(value, state.commands)
        if commands:
            self._completion_mode = "command"
            self._completion = commands[:12]
            self._completion_index = 0
            return
        prefix = mention_prefix(value)
        if prefix is not None:
            matches = mention_candidates(prefix, self._project_files(), limit=12)
            if matches:
                self._completion_mode = "file"
                self._completion = [
                    (
                        path,
                        t("图片") if Path(path).suffix.lower() in _IMAGE_SUFFIXES else t("文件"),
                    )
                    for path in matches
                ]
                self._completion_index = 0
                return
        self._clear_completion()

    def _choose_completion(self, index: int) -> None:
        if 0 <= index < len(self._completion):
            self._completion_index = index
            self._accept_completion()
            self.controller.notify()

    def _mention_text(self, relative: str) -> str:
        value = self.editor.value or ""
        start = len(value)
        while start > 0 and not value[start - 1].isspace():
            start -= 1
        entry = self.controller.project_for(self.runtime)
        root = entry.root if entry is not None else Path.cwd()
        try:
            resolved = root.resolve()
            same = resolved == Path.cwd().resolve()
        except OSError:
            resolved = root
            same = False
        if Path(relative).suffix.lower() in _IMAGE_SUFFIXES:
            raw = relative if same else str(resolved / relative)
            token = "@" + (shlex.quote(raw) if any(ch.isspace() for ch in raw) else raw)
        else:
            token = shlex.quote(relative) if any(ch.isspace() for ch in relative) else relative
        return f"{value[:start]}{token} "

    def _accept_completion(self) -> bool:
        if not self._completion:
            return False
        name = self._completion[self._completion_index][0]
        if self._completion_mode == "file":
            self._fill_editor(self._mention_text(name))
        else:
            self._fill_editor(f"/{name} ")
        self._clear_completion()
        return True

    def _fill_editor(self, text: str) -> None:
        self.editor.value = text
        self.state.draft = text

    def _composer_source_path(self, event: Any) -> str | None:
        source = getattr(event, "src", None)
        data = getattr(source, "data", None)
        if isinstance(data, str) and data.startswith("file:"):
            path = data[5:]
            return path or None
        return None

    def _composer_drag_move(self, event: Any) -> None:
        if self._composer_source_path(event) is None or self._drop_active:
            return
        self._drop_active = True
        tokens = self._tokens()
        self._composer.border = ft.Border.all(2, tokens.accent)
        with contextlib.suppress(Exception):
            self._composer.update()

    def _composer_drag_leave(self, event: Any = None) -> None:
        if not self._drop_active:
            return
        self._drop_active = False
        tokens = self._tokens()
        self._composer.border = ft.Border.all(
            1,
            tokens.accent if self._editor_focused else tokens.line_subtle,
        )
        with contextlib.suppress(Exception):
            self._composer.update()

    def _composer_drop_accept(self, event: Any) -> None:
        path = self._composer_source_path(event)
        self._drop_active = False
        if path is not None:
            self.drop_file(path)
            return
        tokens = self._tokens()
        self._composer.border = ft.Border.all(1, tokens.line_subtle)
        with contextlib.suppress(Exception):
            self._composer.update()

    def _drop_reference(self, path: str) -> str:
        try:
            resolved = Path(path).resolve()
        except OSError:
            resolved = Path(path)
        entry = self.controller.project_for(self.runtime)
        root: Path | None = None
        if entry is not None:
            try:
                root = Path(entry.root).resolve()
            except OSError:
                root = None
        relative = str(resolved)
        if root is not None:
            with contextlib.suppress(ValueError):
                relative = str(resolved.relative_to(root))
        if resolved.suffix.lower() in _IMAGE_SUFFIXES:
            same = False
            if root is not None:
                with contextlib.suppress(OSError):
                    same = root == Path.cwd().resolve()
            target = relative if same else str(resolved)
            return "@" + (
                shlex.quote(target) if any(ch.isspace() for ch in target) else target
            )
        return (
            shlex.quote(relative)
            if any(ch.isspace() for ch in relative)
            else relative
        )

    def drop_file(self, path: str) -> bool:
        """Insert a dragged file reference into the composer draft."""
        raw = path.strip()
        if not raw or self._locked(self.state):
            return False
        token = self._drop_reference(raw)
        current = self.editor.value or ""
        separator = "" if not current or current.endswith((" ", "\n", "\t")) else " "
        self._fill_editor(f"{current}{separator}{token} ")
        self._clear_completion()
        self._editor_focus()
        self.controller.notify()
        return True

    def insert_draft_text(self, text: str) -> bool:
        """Append text to the composer draft without submitting it."""
        addition = (text or "").strip()
        if not addition or self._locked(self.state):
            return False
        if self._logical_panel(self.state):
            self.state.panel = None
        current = (self.editor.value or self.state.draft or "").strip()
        combined = f"{current}\n\n{addition}" if current else addition
        self.state.draft = combined
        self.editor.value = combined
        self._clear_completion()
        self._editor_focus()
        return True

    def _clear_input(self) -> None:
        self.editor.value = ""
        self.state.draft = ""
        self._clear_completion()
        self._pending_paths.clear()
        self._attachment_row.controls = []
        self._attachment_row.visible = False
        self._attachment_caption_row.controls = []
        self._attachment_caption_row.visible = False
        self._attach_label.visible = False

    def _remove_attachment(self, index: int) -> None:
        paths = self._attachment_paths()
        if index < 0 or index >= len(paths):
            return
        if index < len(self._pending_paths):
            self._pending_paths.pop(index)
        else:
            target = paths[index]
            text = self.editor.value or ""
            for token in (
                f"@{shlex.quote(target)}",
                f"@{target}",
                shlex.quote(target),
                target,
            ):
                if token in text:
                    text = text.replace(token, "", 1)
                    break
            self._fill_editor(text)
        self.controller.notify()

    def submit(self, event: Any = None) -> None:
        state = self.state
        if self._locked(state):
            return
        text = self.editor.value or ""
        if trailing_backslashes(text) % 2:
            self._fill_editor(text[:-1] + "\n")
            self.controller.notify()
            return
        stripped = text.strip()
        if stripped == "/new":
            self._clear_input()
            self.controller.spawn(self.controller.new_session(self.runtime))
            return
        if stripped.startswith("/sessions "):
            argument = stripped.split(None, 1)[1].strip()
            self._clear_input()
            if argument:
                if argument == "new":
                    self.controller.spawn(self.controller.new_session(self.runtime))
                else:
                    self.controller.spawn(self.controller.open_session(self.runtime, argument))
                return
        if stripped == "/model":
            self._clear_input()
            self.controller.spawn(self.controller.open_panel(self.runtime, "model", state.selection))
            return
        if stripped == "/changes":
            self._clear_input()
            self.controller.spawn(self.controller.open_workbench(self.runtime))
            self.controller.focus_changes(self.runtime)
            return
        if stripped == "/profile":
            self._clear_input()
            self.controller.spawn(self.controller.open_panel(self.runtime, "profile"))
            return
        if stripped == "/export" or stripped.startswith("/export "):
            self._clear_input()
            self.export_transcript(stripped[len("/export") :].strip())
            return
        exact = (
            self._completion_mode == "command"
            and stripped.startswith("/")
            and any(name == stripped[1:] for name, _summary in self._completion)
        )
        if exact:
            self._clear_completion()
        elif self._accept_completion():
            self.controller.notify()
            return
        if text.startswith("/"):
            self._clear_input()
            self._remember(text)
            self.controller.spawn(self.controller.send_line(self.runtime, text))
            self.controller.notify()
            return
        final_text = self._combined_text(text)
        try:
            _, images = attachments.parse(final_text)
        except attachments.AttachmentError as exc:
            self.controller.views[self.runtime].show_notice_now(f"({exc})")
            return
        self._clear_input()
        self._remember(final_text)
        self.controller.spawn(self.controller.submit_prompt(self.runtime, final_text, images))
        self.controller.notify()

    def _stop_turn(self, event: Any = None) -> None:
        self.controller.cancel(self.runtime)

    def _attach_images(self, event: Any = None) -> None:
        if self.on_pick_image is not None:
            self.on_pick_image()
            return
        self.controller.spawn(self._pick_images())

    def add_image_path(self, text: str) -> str | None:
        """Validate one image path, queue it as an attachment, or return an error."""
        raw = text.strip()
        if raw.startswith("@"):
            raw = raw[1:].strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            raw = raw[1:-1]
        if not raw:
            return t("请输入图片路径")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            entry = self.controller.project_for(self.runtime)
            root = entry.root if entry is not None else Path.cwd()
            path = root / path
        try:
            attachments.load_image(path)
        except attachments.AttachmentError as exc:
            return str(exc)
        except OSError as exc:
            return f"cannot read {path}: {exc}"
        resolved = str(path.resolve())
        if resolved not in self._pending_paths:
            self._pending_paths.append(resolved)
        self.controller.notify()
        return None

    def _insert_trigger(self, trigger: str) -> None:
        if self._locked(self.state):
            return
        value = self.editor.value or ""
        if trigger == "/":
            if value.strip():
                self.controller.spawn(self.editor.focus())
                return
            self._fill_editor("/")
        else:
            prefix = "" if not value or value.endswith((" ", "\n")) else " "
            self._fill_editor(f"{value}{prefix}@")
        self.state.draft = self.editor.value or ""
        self._refresh_completion(self.editor.value or "")
        self.controller.spawn(self.editor.focus())
        self.controller.notify()

    def _open_approvals(self) -> None:
        if self.on_open_approvals is not None:
            self.on_open_approvals()
            return
        self.controller.open_inbox()
        self.controller.set_inbox_filter("decision")

    def _open_palette(self) -> None:
        if self.on_open_palette is not None:
            self.on_open_palette()

    async def _pick_images(self, event: Any = None) -> None:
        try:
            selected = await ft.FilePicker().pick_files(
                allow_multiple=True,
                file_type=ft.FilePickerFileType.IMAGE,
            )
        except Exception as exc:
            self.controller.views[self.runtime].show_notice_now(f"(cannot pick images: {exc})")
            return
        if not selected:
            return
        added = False
        for item in selected:
            path = getattr(item, "path", None)
            if not path:
                continue
            try:
                attachments.load_image(Path(path))
            except attachments.AttachmentError as exc:
                self.controller.views[self.runtime].show_notice_now(f"({exc})")
                continue
            if path not in self._pending_paths:
                self._pending_paths.append(path)
                added = True
        if added:
            self.controller.notify()

    async def _paste_image(self, event: Any = None) -> None:
        import asyncio

        try:
            image = await asyncio.wait_for(
                asyncio.to_thread(attachments.clipboard_image, 6.0), timeout=6.0
            )
            path = await asyncio.to_thread(attachments.materialize, image)
        except (attachments.AttachmentError, TimeoutError) as exc:
            self.controller.views[self.runtime].show_notice_now(f"({exc})")
            return
        text_path = str(path)
        if text_path not in self._pending_paths:
            self._pending_paths.append(text_path)
        self.controller.notify()

    def _paste_image_now(self) -> None:
        self.controller.spawn(self._paste_image())

    # -- history ------------------------------------------------------------

    def _remember(self, line: str) -> None:
        state = self.state
        if line and (not state.history or line != state.history[-1]):
            state.history.append(line)
        state.history_cursor = len(state.history)
        state.history_draft = ""

    def history_prev(self) -> None:
        state = self.state
        if state.history_cursor == len(state.history):
            state.history_draft = self.editor.value or ""
        if state.history_cursor > 0:
            state.history_cursor -= 1
            self._fill_editor(state.history[state.history_cursor])

    def history_next(self) -> None:
        state = self.state
        if state.history_cursor < len(state.history):
            state.history_cursor += 1
            value = (
                state.history[state.history_cursor]
                if state.history_cursor < len(state.history)
                else state.history_draft
            )
            self._fill_editor(value)

    # -- viewers / export ---------------------------------------------------

    def open_detail(self) -> None:
        state = self.state
        block = state.detail_target
        if block is not None:
            from coco.agent.present import char_count

            text = getattr(block, "fold_text", "") or getattr(block, "result", "")
            title = f"{getattr(block, 'label', 'detail')} · {char_count(len(text))} chars"
        elif state.live is not None:
            from coco.agent.present import char_count

            text = state.live.text + state.pending_live
            title = f"reply · {char_count(len(text))} chars"
        else:
            return
        if self.on_text_dialog is not None:
            self.on_text_dialog(title, text)

    def toggle_detail(self) -> None:
        state = self.state
        block = state.detail_target
        if block is None:
            return
        block.toggle()
        state.select_detail(state.detail_index)
        self.controller.notify()

    def usage_tip_text(self) -> str:
        """The context-usage tip shown by the ring tooltip and Ctrl+U."""
        state = self.state
        usage = state.usage_log
        if not usage:
            return t("上下文用量\n尚无调用记录")
        last_in, last_out = usage[-1]
        window = getattr(state, "context_window", None)
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            fraction = max(0.0, min(1.0, last_in / window))
            percent = round(fraction * 100)
            head = t("上下文用量 · {percent}%", percent=percent)
            current = t(
                "当前上下文 {last_in:,} / {window:,}",
                last_in=last_in,
                window=window,
            )
        else:
            head = t("上下文用量")
            current = t("当前上下文 {last_in:,}", last_in=last_in)
        total_in = sum(i for i, _ in usage)
        total_out = sum(o for _, o in usage)
        return "\n".join(
            (
                head,
                current,
                t(
                    "最近输出 {last_out:,} · 累计 {calls} 次调用",
                    last_out=last_out,
                    calls=len(usage),
                ),
                t(
                    "累计输入 {total_in:,} · 输出 {total_out:,}",
                    total_in=total_in,
                    total_out=total_out,
                ),
            )
        )

    def open_usage(self) -> None:
        tip = self.usage_tip_text()
        if self.on_open_usage is not None:
            self.on_open_usage()
            return
        if self.on_text_dialog is not None:
            self.on_text_dialog(t("上下文用量"), tip)

    def export_transcript(self, argument: str) -> None:
        _path, message = self.state.export_transcript(argument)
        if self.on_toast is not None:
            self.on_toast(message)
        else:
            self.state.add_notice(message)
        self.controller.notify()

    # -- keyboard -----------------------------------------------------------

    def handle_key(self, pressed: str) -> bool:
        """Handle completion keys; returns True when consumed."""
        if not self._completion:
            return False
        if pressed in ("up", "down"):
            if pressed == "up":
                self._completion_index = max(0, self._completion_index - 1)
            else:
                self._completion_index = min(len(self._completion) - 1, self._completion_index + 1)
            self.controller.notify()
            return True
        if pressed == "tab":
            self._accept_completion()
            self.controller.notify()
            return True
        if pressed == "escape":
            self._clear_completion()
            self.controller.notify()
            return True
        return False


def _header_status(state: Any, runtime_state: str) -> str:
    if state.approval is not None:
        if state.approval.submitted is not None:
            return t("已提交 {elapsed}", elapsed=state.elapsed()).strip()
        return t("待批准 {elapsed}", elapsed=state.elapsed()).strip()
    if runtime_state == "running":
        text = state_text("running", state.tool, state.elapsed())
        return text or t("运行中")
    if runtime_state == "failed":
        return t("失败")
    if runtime_state == "exited":
        return t("已结束")
    return t("空闲")


def _git_branch(root: Path) -> str:
    """Best-effort current git branch name for the composer meta row."""
    try:
        git = root / ".git"
        if git.is_file():
            text = git.read_text(encoding="utf-8", errors="replace").strip()
            if not text.startswith("gitdir:"):
                return ""
            git = (root / text.split(":", 1)[1].strip()).resolve()
        head = git / "HEAD"
        value = head.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    prefix = "ref: refs/heads/"
    return value[len(prefix) :] if value.startswith(prefix) else ""


__all__ = ["WorkbenchView"]
