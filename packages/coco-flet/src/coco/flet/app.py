"""The Flet session-workspace application shell.

``FletApp`` owns the page layout (app bar, session tabs, workbench, context
inspector/inbox, status bar), responsive breakpoints, dialogs, the command
palette and window lifecycle.  Runtime sessions and per-runtime view state
live in :class:`coco.flet.controller.FrontController`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import replace
import os
from pathlib import Path
from typing import Any

import flet as ft
from coco.api.ui import PanelAction
from coco.flet import config as gui_config
from coco.flet import components, dialogs, i18n, icons
from coco.flet import keys as gui_keys
from coco.flet import panels as panel_surfaces
from coco.flet import theme
from coco.flet import widgets
from coco.flet.config import (
    GuiConfig,
    remember_language,
    remember_theme,
    remember_window,
)
from coco.flet.controller import FrontController
from coco.flet.i18n import t
from coco.flet.editor import (
    Annotation,
    EditorView,
    FileBuffer,
    NotesStore,
    annotation_send_control,
    create_project_directory,
    create_project_file,
    delete_project_entry,
    file_tree_controls,
    load_buffer,
    project_images,
    project_relative,
    project_root_for,
    rename_project_entry,
)
from coco.flet.inbox import build_inbox, build_inspector
from coco.flet.lsp import LspDiagnostic, LspManager
from coco.flet.palette import palette_items, palette_list
from coco.flet.projects import ProjectRegistry, existing_directory
from coco.flet.render import TONE_COLORS, action_button, markdown
from coco.flet.shell import build_pane_tabs, build_sidebar, layout_for
from coco.flet.workspace import Pane
from coco.flet.status import compose as compose_status, workbench_text
from coco.flet.workbench import WorkbenchView

_FRONT_COMMANDS = (("export", "write the transcript to a Markdown file"),)


class FletApp:
    """The desktop shell over :class:`FrontController`."""

    def __init__(
        self,
        page: Any,
        controller: FrontController | None = None,
        *,
        config: GuiConfig | None = None,
        chords: Mapping[str, Sequence[str]] | None = None,
        on_close: Callable[[], Any] | None = None,
        notices: Sequence[str] = (),
    ) -> None:
        self.page = page
        self.controller = controller or FrontController(
            config=config or GuiConfig(),
            chords=chords,
            registry=ProjectRegistry.load(),
        )
        self.config = config or self.controller.config
        self._chords: dict[str, tuple[str, ...]] = {
            name: tuple(values)
            for name, values in (chords or self.controller.chords or gui_keys.GUI_DEFAULTS).items()
        }
        self._action_keys = gui_keys.key_hints(self._chords)
        self._on_close = on_close
        self._pending_notices: list[str] = list(notices)
        self._pending_toasts: list[str] = []
        self._closed = False
        self._mounted = False
        self._dirty = True
        self._in_tick = False
        self._tick_task: Any = None
        self._background_tasks: set[Any] = set()

        self._theme_name = self.config.theme
        self._tokens_current = theme.resolve_for_page(
            self._theme_name, getattr(page, "platform_brightness", None)
        )

        self._sidebar_open: bool | None = None
        self._right_open: bool | None = None
        self._sidebar_width: int | None = None
        self._right_width: int | None = None
        self._panel_sides: dict[str, str] = {"sidebar": "left", "context": "right"}
        self._panel_heights: dict[str, int] = {"sidebar": 220, "context": 180}
        self._panel_drags: dict[str, tuple[int, float, bool]] = {}
        self._center_dock_size: tuple[float, float] = (0.0, 0.0)
        self._dock_hover_edge: str | None = None
        self._split_runtime: str | None = None
        self._focused_runtime: str | None = None
        self._split_drags: dict[tuple[str, int], tuple[float, float, float, str]] = {}
        self._split_children: dict[str, list[ft.Control]] = {}
        self._split_sizes: dict[str, float] = {}
        self._split_controls: dict[str, ft.Control] = {}
        self._split_splitters: dict[tuple[str, int, str], ft.GestureDetector] = {}
        self._panel_splitters: dict[str, tuple[bool, ft.GestureDetector]] = {}
        self._dock_targets: dict[str, ft.DragTarget] = {}
        self._pane_controls: dict[str, ft.Container] = {}
        self._pane_wrappers: dict[str, ft.Container] = {}
        self._pane_tab_bars: dict[str, ft.Container] = {}
        self._pane_tab_targets: dict[str, ft.DragTarget] = {}
        self._pane_bodies: dict[str, ft.Container] = {}
        self._pane_targets: dict[str, ft.Control] = {}
        self._pane_sizes: dict[str, tuple[float, float]] = {}
        self._drag_hover: tuple[str, str] | None = None
        self._sidebar_mode: str = "sessions"
        self._collapsed_dirs: set[str] = set()
        self._buffers: dict[str, FileBuffer] = {}
        self._editors: dict[str, EditorView] = {}
        self._notes_store = NotesStore(gui_config.load_notes())
        self._note_selected_ids: set[str] = set()
        #: Transient composer state carried across the widget rebuild a theme
        #: change performs (queued image attachments).
        self._carried_attachments: dict[str, list[str]] = {}
        self._page_width: int | None = None
        self._page_height: int | None = None
        self._layout_ready = False
        self._last_layout: dict[str, Any] | None = None
        self._stream_ticks = 0
        self._sidebar_signature: Any = None
        self._sidebar_revision = 0
        self._context_signature: Any = None
        self._pane_tab_signatures: dict[str, Any] = {}
        self.focused_input = False
        self._lsp: LspManager | None = (
            LspManager(on_diagnostics=self._on_lsp_diagnostics)
            if self.config.lsp
            else None
        )

        self._workbenches: dict[str, WorkbenchView] = {}
        self._dialog_open = False
        self._dialog_kind: str | None = None
        self._dialog_sig: Any = None
        self._active_dialog: Any = None
        self._dialog_preferred: tuple[int, int | None] | None = None
        self._more_menu_button: ft.PopupMenuButton | None = None
        self._dialog_content_box: ft.Container | None = None
        self._dialog_inner_width: tuple[Any, int] | None = None
        self._form_fields: dict[str, ft.TextField] | None = None
        self._form_panel: tuple[str, str] | None = None
        self._palette_open = False
        self._palette_query = ""
        self._palette_index = 0
        self._palette_field: ft.TextField | None = None
        self._palette_holder: ft.Container | None = None
        self._add_project_field: ft.TextField | None = None
        self._add_project_error: ft.Text | None = None
        self._add_project_browser: ft.Container | None = None
        self._add_project_browser_list: ft.Column | None = None
        self._add_project_browser_path: ft.Text | None = None
        self._add_project_browse_dir: Path | None = None
        self._image_field: ft.TextField | None = None
        self._image_error: ft.Text | None = None
        self._image_runtime: str | None = None
        self._file_prompt_kind: str | None = None
        self._file_prompt_target: str | None = None
        self._file_prompt_field: ft.TextField | None = None
        self._file_prompt_error: ft.Text | None = None
        self._delete_target: str | None = None
        self._delete_runtime: str | None = None

        self.boot_error: str | None = None
        self._build_shell()
        self._unlisten = self.controller.add_listener(self._on_controller_change)

    # -- properties ---------------------------------------------------------

    @property
    def chords(self) -> dict[str, tuple[str, ...]]:
        return self._chords

    @property
    def tokens(self) -> Any:
        return self._tokens_current

    @property
    def action_keys(self) -> dict[str, str]:
        return self._action_keys

    @property
    def palette_open(self) -> bool:
        return self._palette_open

    @property
    def palette_query(self) -> str:
        return self._palette_query

    @property
    def palette_index(self) -> int:
        return self._palette_index

    # -- construction -------------------------------------------------------

    def _appbar_row(self, tokens: Any, layout: Any | None = None) -> ft.Row:
        controller = self.controller
        resolved: Any = self._layout() if layout is None else layout
        width = resolved.width
        compact = resolved.compact
        show_brand = width >= 720
        show_search_field = width >= 900
        show_labels = width >= 900
        search_width = 320 if width >= 1440 else (260 if width >= 1200 else 220)
        self._crumb_text = ft.Text(
            self._breadcrumb(tokens),
            size=12,
            color=tokens.text_secondary,
            expand=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._search_text = ft.Text(
            t("搜索项目、会话、命令…"),
            size=11.5,
            color=tokens.text_tertiary,
            expand=True,
        )
        self._search_control = ft.Container(
            content=ft.Row(
                controls=[
                    icons.glyph("search", size=12, tokens=tokens),
                    self._search_text,
                    ft.Container(
                        content=ft.Text("Ctrl K", font_family="monospace", size=10, color=tokens.text_tertiary),
                        bgcolor=tokens.bg_subtle,
                        border=ft.Border.all(1, tokens.line_subtle),
                        border_radius=3,
                        padding=ft.Padding.symmetric(horizontal=4, vertical=1),
                    ),
                ],
                spacing=6,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            bgcolor=tokens.bg_pane,
            border=ft.Border.all(1, tokens.line_subtle),
            border_radius=6,
            padding=ft.Padding.only(left=8, right=5),
            height=26,
            width=search_width,
            on_click=lambda _e: self.open_palette(),
        )
        pending_count = sum(controller.inbox_counts().values())
        inbox_label = t("收件箱 {count}", count=pending_count)
        sidebar_active = self._sidebar_visible(resolved)
        controls: list[ft.Control] = [
            ft.Container(
                content=widgets.sidebar_icon(
                    tokens.accent if sidebar_active else tokens.text_secondary,
                    active=sidebar_active,
                ),
                width=24,
                height=24,
                alignment=ft.Alignment.CENTER,
                border_radius=4,
                tooltip=t("打开/收起侧边栏 (Ctrl+B)"),
                on_click=lambda _e: self._toggle_sidebar(),
            ),
        ]
        if show_brand:
            controls.extend(
                [
                    components.icon_badge("brand", tokens, size=22, radius=6),
                    ft.Text("coco", size=13, weight=ft.FontWeight.W_700, color=tokens.text_primary),
                    ft.Container(width=1, height=14, bgcolor=tokens.line_subtle),
                ]
            )
        controls.append(self._crumb_text)
        if show_search_field:
            controls.append(self._search_control)
        else:
            controls.append(
                widgets.icon_button(
                    "search",
                    self.open_palette,
                    tokens,
                    tooltip=t("搜索项目、会话、命令 (Ctrl+K)"),
                    size=16,
                )
            )
        if show_labels:
            controls.extend(
                [
                    widgets.flat_button(
                        t("+ 新建"),
                        lambda: controller.spawn(controller.new_session()),
                        tokens,
                        tooltip="new session",
                    ),
                    widgets.flat_button(
                        inbox_label,
                        self._toggle_inbox,
                        tokens,
                        active=controller.inbox_open,
                        tooltip="toggle inbox",
                    ),
                ]
            )
        else:
            controls.extend(
                [
                    widgets.icon_button(
                        "add",
                        lambda: controller.spawn(controller.new_session()),
                        tokens,
                        tooltip=t("新建会话"),
                        size=16,
                    ),
                    widgets.icon_button(
                        "inbox",
                        self._toggle_inbox,
                        tokens,
                        tooltip=(
                            t("收件箱 · {count} 待处理", count=pending_count)
                            if pending_count
                            else t("收件箱")
                        ),
                        size=16,
                        color=tokens.accent if controller.inbox_open else None,
                    ),
                ]
            )
        controls.extend(
            [
                self._more_popup(tokens),
                widgets.icon_button(
                    "close",
                    self.request_close,
                    tokens,
                    tooltip="close window",
                    size=15,
                ),
            ]
        )
        return ft.Row(
            controls=controls,
            spacing=6 if compact else 8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

    def _build_shell(self) -> None:
        tokens = self._tokens_current
        self._app_bar = ft.Container(
            content=self._appbar_row(tokens),
            height=40,
            padding=ft.Padding.only(left=12, right=10),
            bgcolor=tokens.bg_base,
            border=ft.Border.only(bottom=ft.BorderSide(1, tokens.line_subtle)),
        )

        self._sidebar_container = ft.Container(width=248, visible=True)
        self._tabs_box = ft.Container(visible=False)
        self._center_body = ft.Container(expand=True)
        self._code_tabs_box = ft.Container(visible=False)
        self._code_body = ft.Container(expand=True)
        self._code_pane_container = ft.Container(visible=False)
        self._workspace_switcher = ft.Container(
            visible=False,
            height=32,
            padding=ft.Padding.only(left=10, right=10, top=3, bottom=3),
        )
        self._workspace_host = ft.Container(expand=True, key="workspace-host")
        self._center_container = ft.Container(
            content=ft.Column(
                controls=[self._workspace_switcher, self._workspace_host],
                spacing=0,
                expand=True,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            expand=True,
            bgcolor=tokens.bg_pane,
        )
        self._context_container = ft.Container(width=340, visible=True)
        self._center_dock_frame = ft.Container(
            content=self._center_container,
            expand=True,
            key="center-dock-frame",
        )
        self._center_dock_target = ft.DragTarget(
            group="dock",
            content=self._center_dock_frame,
            on_accept=self._dock_center_dropped,
            on_move=self._dock_center_move,
            on_leave=self._dock_center_leave,
            expand=True,
            key="center-dock-target",
        )
        self._center_dock_host = ft.Container(
            content=self._center_dock_target,
            expand=True,
            key="center-dock-host",
        )
        self._body = ft.Column(
            controls=[],
            spacing=0,
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )
        self._body_row = ft.Row(
            controls=[],
            spacing=0,
            expand=True,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
            key="body-middle",
        )
        self._status_dot = ft.Container(
            width=6,
            height=6,
            border_radius=3,
            bgcolor=tokens.ok,
        )
        self._status_text = ft.Text(
            "",
            size=11,
            color=tokens.text_secondary,
            expand=True,
            max_lines=1,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        self._status_bar = ft.Container(
            content=ft.Row(
                controls=[self._status_dot, self._status_text],
                spacing=7,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            height=26,
            padding=ft.Padding.only(left=12, right=10),
            bgcolor=tokens.bg_base,
            border=ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle)),
        )
        self.root = ft.Column(
            controls=[self._app_bar, self._body, self._status_bar],
            spacing=0,
            expand=True,
        )

    def _focus_runtime(self, runtime: str | None) -> None:
        if runtime is not None and runtime in self.controller.views:
            self._focused_runtime = runtime
            self.controller.focused_panel = "input"
            found = self.controller.workspace.find("session", runtime)
            if found is not None:
                pane, tab = found
                pane.activate(tab.id)
                self.controller.workspace.focus(pane.id)

    def _interaction_runtime(self) -> str | None:
        visible = self.controller.visible_runtimes()
        if self._focused_runtime in visible:
            return self._focused_runtime
        if self._focused_runtime is not None and self._focused_runtime not in self.controller.views:
            self._focused_runtime = None
        return self.controller.active_runtime

    def _workbench(self, runtime: str) -> WorkbenchView:
        workbench = self._workbenches.get(runtime)
        if workbench is None:
            workbench = WorkbenchView(
                runtime,
                self.controller,
                tokens_provider=lambda: self._tokens_current,
                on_text_dialog=self._show_text_dialog,
                on_pick_image=lambda rid=runtime: self._open_image_picker(rid),
                on_open_approvals=self._open_approvals,
                on_open_palette=self.open_palette,
                on_open_usage=lambda rid=runtime: self._open_usage(rid),
                on_focus=lambda rid=runtime: self._focus_runtime(rid),
                on_toast=self.show_toast,
            )
            self._workbenches[runtime] = workbench
            pending = self._carried_attachments.pop(runtime, None)
            if pending:
                workbench._pending_paths = list(pending)
        return workbench

    # -- lifecycle ----------------------------------------------------------

    async def mount(self) -> None:
        page = self.page
        page.title = "coco"
        page.padding = 0
        page.spacing = 0
        window = getattr(page, "window", None)
        if window is not None:
            window.width = self.config.width
            window.height = self.config.height
            window.min_width = self.config.min_width
            window.min_height = self.config.min_height
            window.prevent_close = True
            window.title_bar_hidden = True
            window.frameless = True
            window.on_event = self._window_event
        self._apply_theme(self._theme_name)

        try:
            self._page_width = int(self.page.width or self.config.width)
            self._page_height = int(self.page.height or self.config.height)
        except Exception:
            self._page_width = self.config.width
            self._page_height = self.config.height
        self.controller.viewport_width = self._page_width
        page.on_keyboard_event = self._on_keyboard
        page.on_resize = self._on_page_resize
        page.on_platform_brightness_change = self._on_brightness_change
        self._bind_ui_loop()
        self.controller.set_spawn(self._spawn)
        page.add(self.root)
        self._mounted = True
        if hasattr(page, "run_task"):
            with contextlib.suppress(Exception):
                self._tick_task = page.run_task(self._tick_loop)
        self._render()
        self._update_page()

    def _bind_ui_loop(self) -> None:
        if self.controller.dispatcher.bound:
            return
        with contextlib.suppress(RuntimeError):
            self.controller.bind_loop(asyncio.get_running_loop())
            return
        with contextlib.suppress(Exception):
            import trio
            from coco.flet.view import TrioLoopAdapter

            self.controller.bind_loop(TrioLoopAdapter(trio.lowlevel.current_trio_token()))

    async def boot(self) -> bool:
        """Start the controller's initial runtime and apply startup notices."""
        try:
            await self.controller.start()
        except Exception as exc:
            self.boot_error = str(exc)
            self._flush_pending_notices(str(exc))
            self._render()
            self._update_page()
            self.request_close()
            return False
        import anyio

        await anyio.sleep(0)
        self.controller.flush()
        self._restore_layout()
        self._flush_pending_notices()
        self._render()
        self._update_page()
        return True

    def _flush_pending_notices(self, extra: str | None = None) -> None:
        notices = [*self._pending_notices]
        if extra:
            notices.append(extra)
        self._pending_notices = []
        for text in notices:
            if text:
                self.show_toast(text)

    async def _tick_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(0.12)
            with contextlib.suppress(Exception):
                self._tick()

    def _on_controller_change(self) -> None:
        self._dirty = True

    def request_update(self) -> None:
        self._dirty = True

    def _tick(self) -> None:
        if self._closed:
            return
        moved = self.controller.flush()
        if self._dirty:
            self._render()
            self._update_page()
            self._persist_layout()
            self._stream_ticks = 0
            return
        if moved:
            self._update_page()
        active_turn = any(
            bool(getattr(view.state, "turn_active", False))
            for view in self.controller.views.values()
        )
        if moved or active_turn:
            self._stream_ticks += 1
            # Rebuild headers, status pills and timers at most once per second
            # while streaming; streamed text itself is patched via flush().
            if self._stream_ticks >= 8:
                self._stream_ticks = 0
                self._render()
                self._update_page()
                self._persist_layout()

    def _update_page(self) -> None:
        self._dirty = False
        with contextlib.suppress(Exception):
            self.page.update()

    def refresh(self) -> None:
        self._dirty = True
        self._tick()

    async def _window_event(self, event: Any) -> None:
        event_type = getattr(event, "type", None)
        if event_type == ft.WindowEventType.CLOSE:
            await self._shutdown()
            return
        if event_type in (
            getattr(ft.WindowEventType, "RESIZE", None),
            getattr(ft.WindowEventType, "RESIZED", None),
        ):
            width = getattr(event, "width", None)
            height = getattr(event, "height", None)
            if (
                isinstance(width, (int, float))
                and isinstance(height, (int, float))
                and width > 0
                and height > 0
            ):
                with contextlib.suppress(Exception):
                    remember_window(int(width), int(height))
                self._on_page_resize(event)

    def _on_page_resize(self, event: Any = None) -> None:
        width = getattr(event, "width", None)
        height = getattr(event, "height", None)
        if isinstance(width, (int, float)) and width > 0:
            self._page_width = int(width)
        if isinstance(height, (int, float)) and height > 0:
            self._page_height = int(height)
        if self._page_width is None or self._page_height is None:
            try:
                self._page_width = int(self.page.width or self.config.width)
                self._page_height = int(self.page.height or self.config.height)
            except Exception:
                self._page_width = self._page_width or self.config.width
                self._page_height = self._page_height or self.config.height
        self.controller.viewport_width = self._page_width
        self._render()
        self._resize_active_dialog()
        self._update_page()

    async def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._persist_layout(force=True)
        with contextlib.suppress(Exception):
            self._unlisten()
        if self._lsp is not None:
            self._lsp.close()
        with contextlib.suppress(Exception):
            await self.controller.close()
        if self._on_close is not None:
            result = self._on_close()
            if hasattr(result, "__await__"):
                await result
        with contextlib.suppress(Exception):
            await self.page.window.destroy()

    async def _close_window(self) -> None:
        await self._shutdown()

    def request_close(self) -> None:
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            self._track_task(loop.create_task(self._close_window()))
            return
        with contextlib.suppress(Exception):
            import trio

            self._track_task(trio.lowlevel.spawn_system_task(self._close_window))
            return
        if hasattr(self.page, "run_task"):
            self.page.run_task(self._close_window)
        else:
            self._closed = True

    def exit(self) -> None:
        self.request_close()

    def _track_task(self, task: Any) -> None:
        self._background_tasks.add(task)
        discard = getattr(task, "add_done_callback", None)
        if callable(discard):
            with contextlib.suppress(Exception):
                task.add_done_callback(self._background_tasks.discard)

    def _spawn(self, awaitable: Any) -> None:
        if self._closed:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            return

        async def run() -> None:
            try:
                await awaitable
            except Exception as exc:
                self.show_notice(f"({exc})")
            finally:
                self._dirty = True

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            with contextlib.suppress(Exception):
                import trio

                self._track_task(trio.lowlevel.spawn_system_task(run))
                return
            if hasattr(self.page, "run_task"):
                self.page.run_task(run)
            else:
                close = getattr(awaitable, "close", None)
                if callable(close):
                    close()
            return
        self._track_task(loop.create_task(run()))

    # -- theme --------------------------------------------------------------

    def _reset_rebuilt_views(self) -> None:
        """Drop cached widget trees and carry pending attachments across a rebuild."""
        self._sidebar_signature = None
        self._context_signature = None
        self._pane_tab_signatures.clear()
        # The widget trees are rebuilt with the new palette/language; carry
        # the state that lives only on those views (queued attachments). Notes
        # live in the cross-file NotesStore and survive the rebuild.
        for runtime, workbench in self._workbenches.items():
            if workbench._pending_paths:
                self._carried_attachments[runtime] = list(workbench._pending_paths)
        self._workbenches.clear()
        self._editors.clear()
        self._split_splitters.clear()
        self._panel_splitters.clear()
        self._dirty = True

    def _apply_theme(self, name: str) -> None:
        self._theme_name = name if name in gui_config.THEMES else gui_config.DEFAULT_THEME
        self._tokens_current = theme.apply_page(self.page, self._theme_name)
        theme.sync_tone_colors(self._tokens_current.mode)
        self._reset_rebuilt_views()

    # -- language -----------------------------------------------------------

    def _apply_language(self, locale: str) -> str:
        resolved = i18n.set_language(locale)
        if self.config.language != resolved:
            self.config = replace(self.config, language=resolved)
        self._reset_rebuilt_views()
        return resolved

    def set_language(self, locale: str) -> str:
        """Switch the UI language, persist it and rebuild localized views."""
        resolved = self._apply_language(locale)
        with contextlib.suppress(Exception):
            remember_language(resolved)
        self._dismiss_dialog()
        self._render()
        self._update_page()
        return resolved

    def toggle_language(self, event: Any = None) -> str:
        """Toggle between Chinese and English."""
        target = "en" if i18n.current_language() == "zh" else "zh"
        return self.set_language(target)

    def _on_brightness_change(self, event: Any = None) -> None:
        if self._theme_name != "system":
            return
        self._apply_theme("system")
        self._render()
        self._update_page()

    def _toggle_theme(self, event: Any = None) -> None:
        name = "light" if self._tokens_current.mode == "dark" else "dark"
        with contextlib.suppress(Exception):
            remember_theme(name)
        self._apply_theme(name)
        self._dismiss_dialog()
        self._render()
        self._update_page()

    # -- rendering ----------------------------------------------------------

    def _layout(self) -> Any:
        try:
            width = int(self._page_width or self.page.width or self.config.width)
        except Exception:
            width = self.config.width
        self.controller.viewport_width = width
        return layout_for(width)

    def _sidebar_actual_width(self, layout: Any) -> int:
        base = self._sidebar_width or layout.sidebar_width
        return max(160, min(base, max(160, int(layout.width * 0.45))))

    def _right_actual_width(self, layout: Any | None = None) -> int:
        resolved: Any = self._layout() if layout is None else layout
        base = self._right_width or (380 if resolved.ultrawide else 340)
        return max(220, min(base, max(220, int(resolved.width * 0.5))))

    def _dialog_insets(self) -> ft.Padding:
        layout = self._layout()
        margin = 12 if layout.compact else 16
        vertical = 12 if layout.compact else 20
        sidebar = (
            self._sidebar_actual_width(layout)
            if self._sidebar_visible(layout) and self._panel_side("sidebar") == "left"
            else 0
        )
        context_visible = self._right_visible(layout) and (
            self.controller.active_runtime is not None or self.controller.inbox_open
        )
        context = (
            self._right_actual_width(layout)
            if context_visible and self._panel_side("context") == "right"
            else 0
        )
        return ft.Padding.only(
            left=sidebar + margin,
            right=context + margin,
            top=vertical,
            bottom=vertical,
        )

    def _dialog_width(self, preferred: int) -> int:
        layout = self._layout()
        sidebar = (
            self._sidebar_actual_width(layout)
            if self._sidebar_visible(layout) and self._panel_side("sidebar") == "left"
            else 0
        )
        context_visible = self._right_visible(layout) and (
            self.controller.active_runtime is not None or self.controller.inbox_open
        )
        context = (
            self._right_actual_width(layout)
            if context_visible and self._panel_side("context") == "right"
            else 0
        )
        margin = 12 if layout.compact else 16
        chrome = 2 * margin + (32 if layout.compact else 40)
        available = max(120, layout.width - sidebar - context - chrome)
        return max(120, min(preferred, available))

    def _dialog_height(self, preferred: int) -> int:
        try:
            height = int(self._page_height or self.page.height or self.config.height)
        except Exception:
            height = self.config.height
        compact = self._layout().compact
        vertical = 12 if compact else 20
        chrome = 60 if compact else 120
        available = max(90, height - 2 * vertical - chrome)
        return max(90, min(preferred, available))

    def _dialog_bounds(self) -> dialogs.DialogBounds:
        return dialogs.DialogBounds(
            tokens=self._tokens_current,
            inset=self._dialog_insets(),
            width=self._dialog_width,
            height=self._dialog_height,
        )

    def _sidebar_visible(self, layout: Any) -> bool:
        return layout.sidebar_default if self._sidebar_open is None else self._sidebar_open

    def _toggle_sidebar(self) -> None:
        layout = self._layout()
        self._sidebar_open = not self._sidebar_visible(layout)
        self.controller.notify()

    def _drag_x(self, event: Any) -> float:
        position = getattr(event, "global_position", None)
        value = getattr(position, "x", None)
        if isinstance(value, (int, float)):
            return float(value)
        delta = getattr(event, "primary_delta", None)
        return float(delta) if isinstance(delta, (int, float)) else 0.0

    def _default_panel_side(self, panel: str) -> str:
        return "left" if panel == "sidebar" else "right"

    def _panel_side(self, panel: str) -> str:
        return self._panel_sides.get(panel, self._default_panel_side(panel))

    def _panel_actual_width(self, panel: str) -> int:
        layout = self._layout()
        if panel == "sidebar":
            return self._sidebar_actual_width(layout)
        return self._right_actual_width(layout)

    def _panel_max_height(self) -> int:
        try:
            height = int(self._page_height or self.page.height or self.config.height)
        except Exception:
            height = self.config.height
        return max(120, min(360, height - 40 - 26 - 160))

    def _panel_actual_height(self, panel: str) -> int:
        default = 220 if panel == "sidebar" else 180
        base = self._panel_heights.get(panel, default)
        return max(120, min(base, self._panel_max_height()))

    def _start_panel_drag(self, panel: str, event: Any) -> None:
        side = self._panel_side(panel)
        vertical = side in ("top", "bottom")
        axis = "y" if vertical else "x"
        start = (
            self._panel_actual_height(panel)
            if vertical
            else self._panel_actual_width(panel)
        )
        self._panel_drags[panel] = (start, self._drag_axis_pos(event, axis), vertical)

    def _update_panel_drag(self, panel: str, event: Any) -> None:
        state = self._panel_drags.get(panel)
        if state is None:
            return
        start_size, start_pos, vertical = state
        side = self._panel_side(panel)
        if vertical:
            delta = self._drag_axis_pos(event, "y") - start_pos
            height = start_size + (delta if side == "top" else -delta)
            height = max(120, min(self._panel_max_height(), round(height)))
            if height != self._panel_actual_height(panel):
                self._panel_heights[panel] = height
                container = (
                    self._sidebar_container
                    if panel == "sidebar"
                    else self._context_container
                )
                container.height = height
                self._update_page()
            return
        delta = self._drag_axis_pos(event, "x") - start_pos
        width = start_size + (delta if side == "left" else -delta)
        low, high = (180, 420) if panel == "sidebar" else (240, 520)
        width = max(low, min(high, round(width)))
        current = self._sidebar_width if panel == "sidebar" else self._right_width
        if width != (current or self._panel_actual_width(panel)):
            if panel == "sidebar":
                self._sidebar_width = width
                self._sidebar_container.width = width
            else:
                self._right_width = width
                self._context_container.width = width
            self._update_page()

    def _end_panel_drag(self, panel: str, event: Any = None) -> None:
        self._panel_drags.pop(panel, None)
        self._persist_layout()

    def _start_sidebar_drag(self, event: Any) -> None:
        self._start_panel_drag("sidebar", event)

    def _update_sidebar_drag(self, event: Any) -> None:
        self._update_panel_drag("sidebar", event)

    def _end_sidebar_drag(self, event: Any = None) -> None:
        self._end_panel_drag("sidebar", event)

    def _start_right_drag(self, event: Any) -> None:
        self._start_panel_drag("context", event)

    def _update_right_drag(self, event: Any) -> None:
        self._update_panel_drag("context", event)

    def _end_right_drag(self, event: Any = None) -> None:
        self._end_panel_drag("context", event)

    def _dock_grip(self, panel: str, tokens: Any) -> ft.Control:
        label = t("侧栏") if panel == "sidebar" else t("上下文栏")
        return components.drag_handle(panel, label, tokens)

    def _dock_target(self, panel: str, control: ft.Control) -> ft.DragTarget:
        cached = self._dock_targets.get(panel)
        if cached is not None and cached.content is control:
            return cached
        target = ft.DragTarget(
            group="dock",
            content=control,
            on_accept=lambda event, target=panel: self._dock_dropped(event, target),
            key=f"dock-target-{panel}",
        )
        self._dock_targets[panel] = target
        return target

    def _dock_dropped(self, event: Any, target_panel: str) -> None:
        source = getattr(getattr(event, "src", None), "data", None)
        if source not in self._panel_sides or source == target_panel:
            return
        self._dock_panel(str(source), self._panel_side(target_panel))

    def _dock_panel(self, panel: str, side: str) -> None:
        if (
            side not in ("left", "right", "top", "bottom")
            or panel not in self._panel_sides
        ):
            return
        old_side = self._panel_side(panel)
        if old_side == side:
            return
        other = "context" if panel == "sidebar" else "sidebar"
        self._panel_sides[panel] = side
        if self._panel_side(other) == side:
            self._panel_sides[other] = old_side
        self._clear_dock_highlight()
        self._render()
        self._update_page()
        self._persist_layout()

    def _clear_dock_highlight(self) -> None:
        if self._dock_hover_edge is None:
            return
        self._dock_hover_edge = None
        self._center_dock_frame.border = None

    def _dock_center_source(self, event: Any) -> str | None:
        source = getattr(getattr(event, "src", None), "data", None)
        if isinstance(source, str) and source in self._panel_sides:
            return source
        return None

    def _dock_center_edge(self, event: Any) -> str | None:
        position = getattr(event, "local_position", None)
        if position is None:
            return None
        x = getattr(position, "x", None)
        y = getattr(position, "y", None)
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        width, height = self._center_dock_size
        if width <= 0 or height <= 0:
            return None
        fx = float(x) / width
        fy = float(y) / height
        candidates = (
            ("left", fx),
            ("right", 1.0 - fx),
            ("top", fy),
            ("bottom", 1.0 - fy),
        )
        edge, distance = min(candidates, key=lambda item: item[1])
        if distance > 0.25:
            return None
        return edge

    def _dock_center_move(self, event: Any) -> None:
        source = self._dock_center_source(event)
        edge = self._dock_center_edge(event) if source is not None else None
        if edge == self._dock_hover_edge:
            return
        self._clear_dock_highlight()
        if edge is None:
            self._update_page()
            return
        self._dock_hover_edge = edge
        accent = self._tokens_current.accent
        self._center_dock_frame.border = ft.Border.only(
            left=ft.BorderSide(2, accent) if edge == "left" else None,
            right=ft.BorderSide(2, accent) if edge == "right" else None,
            top=ft.BorderSide(2, accent) if edge == "top" else None,
            bottom=ft.BorderSide(2, accent) if edge == "bottom" else None,
        )
        self._update_page()

    def _dock_center_leave(self, event: Any = None) -> None:
        if self._dock_hover_edge is None:
            return
        self._clear_dock_highlight()
        self._update_page()

    def _dock_center_dropped(self, event: Any) -> None:
        source = self._dock_center_source(event)
        edge = self._dock_center_edge(event) if source is not None else None
        self._clear_dock_highlight()
        if source is None or edge is None:
            self._update_page()
            return
        self._dock_panel(source, edge)

    def _make_splitter(self, panel: str, tokens: Any) -> ft.GestureDetector:
        vertical = self._panel_side(panel) in ("top", "bottom")
        cached = self._panel_splitters.get(panel)
        if cached is not None and cached[0] == vertical:
            return cached[1]
        splitter = components.splitter(
            tokens,
            vertical=vertical,
            tooltip=t("拖动调整高度") if vertical else t("拖动调整宽度"),
            on_start=lambda event, name=panel: self._start_panel_drag(name, event),
            on_update=lambda event, name=panel: self._update_panel_drag(name, event),
            on_end=lambda event, name=panel: self._end_panel_drag(name, event),
        )
        self._panel_splitters[panel] = (vertical, splitter)
        return splitter

    def _focus_workspace_pane(self, kind: str) -> None:
        workspace = self.controller.workspace
        pane = workspace.code_pane() if kind == "code" else workspace.session_pane()
        if pane is not None:
            workspace.focus(pane.id)
            self.controller.notify()

    def _focus_pane(self, pane_id: str) -> None:
        if self.controller.workspace.focus(pane_id):
            self.controller.notify()

    def _workspace_switcher_row(self, tokens: Any) -> ft.Row:
        workspace = self.controller.workspace
        panes = workspace.panes()
        focused = workspace.focused_pane()
        session_total = sum(1 for pane in panes if pane.kind == "session")
        code_total = sum(1 for pane in panes if pane.kind == "code")
        session_seen = 0
        code_seen = 0
        controls: list[ft.Control] = []
        for index, pane in enumerate(panes):
            if pane.kind == "session":
                session_seen += 1
                label = (
                    t("会话 {index}", index=session_seen)
                    if session_total > 1
                    else t("会话")
                )
            elif pane.kind == "code":
                code_seen += 1
                label = (
                    t("代码 {index}", index=code_seen)
                    if code_total > 1
                    else t("代码 1")
                )
            else:
                active = pane.active()
                title = active.title if active is not None and active.title else ""
                if title == "当前会话":
                    title = t(title)
                label = title or t("面板 {index}", index=index + 1)
            controls.append(
                widgets.flat_button(
                    label,
                    lambda pid=pane.id: self._focus_pane(pid),
                    tokens,
                    compact=True,
                    active=focused is not None and focused.id == pane.id,
                )
            )
        return ft.Row(
            controls=controls,
            spacing=6,
            scroll=ft.ScrollMode.AUTO,
        )

    def _center_width(self) -> int:
        layout = self._layout()
        sidebar = (
            self._sidebar_actual_width(layout)
            if self._sidebar_visible(layout)
            and self._panel_side("sidebar") in ("left", "right")
            else 0
        )
        context_visible = self._right_visible(layout) and (
            self.controller.active_runtime is not None or self.controller.inbox_open
        )
        context = (
            self._right_actual_width(layout)
            if context_visible and self._panel_side("context") in ("left", "right")
            else 0
        )
        return max(240, layout.width - sidebar - context - 8)

    def _activate_pane_tab(self, pane_id: str, tab_id: str) -> None:
        workspace = self.controller.workspace
        if not tab_id:
            workspace.focus(pane_id)
            self.controller.notify()
            return
        pane = workspace.pane(pane_id)
        if pane is None or not pane.activate(tab_id):
            return
        workspace.focus(pane.id)
        tab = pane.tab(tab_id)
        if (
            tab is not None
            and tab.kind == "session"
            and tab.ref in self.controller.views
        ):
            self.controller.active_runtime = tab.ref
            self.controller.hidden_runtimes.discard(tab.ref)
        self.controller.workspace_changed()

    def _close_pane_tab(self, pane_id: str, tab_id: str) -> None:
        workspace = self.controller.workspace
        pane = workspace.pane(pane_id)
        if pane is None:
            return
        tab = pane.tab(tab_id)
        if tab is None:
            return
        if tab.kind == "session":
            self.controller.close_tab(tab.ref)
        else:
            self.controller.close_file(tab.ref)

    def _toggle_split(self) -> None:
        controller = self.controller
        workspace = controller.workspace
        visible = controller.visible_runtimes()
        if self._split_runtime is not None:
            found = workspace.find("session", self._split_runtime)
            session_pane = workspace.session_pane()
            if found is not None and session_pane is not None:
                pane, tab = found
                if pane.id != session_pane.id:
                    workspace.move_tab(tab.id, session_pane.id)
                    workspace.focus(session_pane.id)
                    self._split_runtime = None
                    controller.workspace_changed()
                    return
            if len(visible) < 2:
                self._split_runtime = None
                controller.notify()
                return
        active = controller.active_runtime
        others = [runtime for runtime in visible if runtime != active]
        if active is None or not others:
            self.show_notice("(open another session before splitting)")
            return
        active_found = workspace.find("session", active)
        if active_found is None:
            workspace.open_session(active)
            active_found = workspace.find("session", active)
        secondary = others[0]
        secondary_found = workspace.find("session", secondary)
        if secondary_found is None:
            workspace.open_session(secondary)
            secondary_found = workspace.find("session", secondary)
        if active_found is None or secondary_found is None:
            return
        target_pane = active_found[0]
        sec_pane, sec_tab = secondary_found
        if sec_pane.id == target_pane.id and len(sec_pane.tabs) > 1:
            workspace.drop_tab(sec_tab.id, target_pane.id, "right")
        target_pane.activate(active_found[1].id)
        workspace.focus(target_pane.id)
        self._split_runtime = secondary
        controller.workspace_changed()

    def _drag_axis_pos(self, event: Any, axis: str) -> float:
        for attr in ("global_position", "local_position"):
            position = getattr(event, attr, None)
            if position is None:
                continue
            value = getattr(position, axis, None)
            if isinstance(value, (int, float)):
                return float(value)
        delta = getattr(event, "primary_delta", None)
        return float(delta) if isinstance(delta, (int, float)) else 0.0

    def _start_split_drag(self, node_id: str, index: int, event: Any) -> None:
        workspace = self.controller.workspace
        node = workspace.split(node_id)
        if node is None or index < 0 or index + 1 >= len(node.ratios):
            return
        # Narrow layouts stack a horizontal split into a column: the divider
        # then moves vertically, so follow what is rendered, not the model axis.
        layout = self._layout()
        display_axis = (
            "vertical" if node.axis == "horizontal" and layout.narrow else node.axis
        )
        axis = "y" if display_axis == "vertical" else "x"
        fallback = (
            self._center_width()
            if display_axis == "horizontal"
            else max(200, (self._page_height or self.config.height) - 120)
        )
        size = self._split_sizes.get(node_id) or float(fallback)
        self._split_drags[(node_id, index)] = (
            node.ratios[index],
            self._drag_axis_pos(event, axis),
            float(max(1.0, size)),
            axis,
        )

    def _update_split_drag(self, node_id: str, index: int, event: Any) -> None:
        state = self._split_drags.get((node_id, index))
        if state is None:
            return
        start_ratio, start_pos, size, axis = state
        workspace = self.controller.workspace
        node = workspace.split(node_id)
        if node is None or index + 1 >= len(node.ratios):
            return
        desired = start_ratio + (self._drag_axis_pos(event, axis) - start_pos) / size
        delta = desired - node.ratios[index]
        if abs(delta) < 1e-5:
            return
        if not workspace.adjust_split(node_id, index, delta):
            return
        children = self._split_children.get(node_id, [])
        for child, ratio in zip(children, node.ratios, strict=False):
            child.expand = max(1, round(ratio * 1000))
        self._update_page()

    def _end_split_drag(
        self,
        node_id: str | None = None,
        index: int | None = None,
        event: Any = None,
    ) -> None:
        _ = event
        if node_id is None or index is None:
            self._split_drags.clear()
        else:
            self._split_drags.pop((node_id, index), None)
        self._dirty = True
        self._tick()

    def _render_workspace(self, tokens: Any, layout: Any) -> None:
        controller = self.controller
        workspace = controller.workspace
        self._drag_hover = None
        center_width = self._center_width()
        panes = workspace.panes()
        live_panes = {pane.id for pane in panes}
        for cache in (
            self._pane_controls,
            self._pane_wrappers,
            self._pane_bodies,
            self._pane_targets,
            self._pane_tab_bars,
            self._pane_tab_targets,
            self._pane_tab_signatures,
            self._pane_sizes,
        ):
            for key in [item for item in cache if item not in live_panes]:
                cache.pop(key, None)
        live_splits: set[str] = set()

        def collect_splits(node: Any) -> None:
            if isinstance(node, Pane):
                return
            live_splits.add(node.id)
            for child in node.children:
                collect_splits(child)

        collect_splits(workspace.root)
        for cache in (self._split_controls, self._split_children, self._split_sizes):
            for key in [item for item in cache if item not in live_splits]:
                cache.pop(key, None)
        for key in [item for item in self._split_splitters if item[0] not in live_splits]:
            self._split_splitters.pop(key, None)
        if not any(pane.tabs for pane in panes):
            self._workspace_switcher.visible = False
            self._workspace_switcher.content = None
            self._workspace_host.content = self._empty_workspace(tokens)
        else:
            single_pane = (layout.narrow or center_width < 480) and len(panes) > 1
            if single_pane:
                focused = workspace.focused_pane() or panes[0]
                self._workspace_switcher.visible = True
                self._workspace_switcher.bgcolor = tokens.bg_base
                self._workspace_switcher.border = ft.Border.only(
                    bottom=ft.BorderSide(1, tokens.line_subtle)
                )
                self._workspace_switcher.content = self._workspace_switcher_row(tokens)
                control = self._render_node(
                    focused, tokens, layout, center_width, expand=True
                )
            else:
                self._workspace_switcher.visible = False
                self._workspace_switcher.content = None
                control = self._render_node(
                    workspace.root, tokens, layout, center_width, expand=True
                )
            self._workspace_host.content = control
        hidden = ft.Container(visible=False)
        session_pane = workspace.session_pane()
        self._tabs_box = (
            self._pane_tab_bars.get(session_pane.id, hidden)
            if session_pane is not None
            else hidden
        )
        self._center_body = (
            self._pane_bodies.get(session_pane.id, ft.Container(expand=True))
            if session_pane is not None
            else ft.Container(expand=True)
        )
        code_pane = workspace.code_pane()
        if code_pane is not None:
            self._code_pane_container = self._pane_controls.get(
                code_pane.id, ft.Container(visible=False)
            )
            self._code_tabs_box = self._pane_tab_bars.get(
                code_pane.id, ft.Container(visible=False)
            )
            self._code_body = self._pane_bodies.get(
                code_pane.id, ft.Container(expand=True)
            )
        else:
            self._code_pane_container = ft.Container(visible=False)
            self._code_tabs_box = ft.Container(visible=False)
            self._code_body = ft.Container(expand=True)

    def _render_node(
        self,
        node: Any,
        tokens: Any,
        layout: Any,
        width: float,
        *,
        expand: int | bool = True,
    ) -> Any:
        if isinstance(node, Pane):
            control = self._render_pane(node, tokens, layout, width)
            wrapper = self._pane_wrappers.get(node.id)
            if wrapper is None:
                wrapper = ft.Container(
                    content=control,
                    key=f"pane-wrap-{node.id}",
                )
                self._pane_wrappers[node.id] = wrapper
            elif wrapper.content is not control:
                wrapper.content = control
            wrapper.expand = expand
            return wrapper
        axis = "vertical" if (node.axis == "horizontal" and layout.narrow) else node.axis
        ratios = (
            list(node.ratios)
            if len(node.ratios) == len(node.children)
            else [1.0 / max(1, len(node.children)) for _ in node.children]
        )
        total = sum(ratios) or float(len(ratios) or 1)
        normalized = [ratio / total for ratio in ratios]
        controls: list[ft.Control] = []
        children_controls: list[Any] = []
        for index, child in enumerate(node.children):
            if index > 0:
                divider = index - 1
                splitter_key = (node.id, divider, axis)
                splitter = self._split_splitters.get(splitter_key)
                if splitter is None:
                    splitter = components.splitter(
                        tokens,
                        vertical=axis == "vertical",
                        tooltip=t("拖动调整分屏比例"),
                        on_start=lambda event, nid=node.id, div=divider: self._start_split_drag(
                            nid, div, event
                        ),
                        on_update=lambda event, nid=node.id, div=divider: self._update_split_drag(
                            nid, div, event
                        ),
                        on_end=lambda event, nid=node.id, div=divider: self._end_split_drag(
                            nid, div, event
                        ),
                    )
                    self._split_splitters[splitter_key] = splitter
                controls.append(splitter)
            ratio = (
                normalized[index]
                if index < len(normalized)
                else 1.0 / max(1, len(node.children))
            )
            flex = max(1, round(ratio * 1000))
            child_width = max(120.0, width * ratio - (2.0 if index > 0 else 0.0))
            child_control = self._render_node(
                child, tokens, layout, child_width, expand=flex
            )
            children_controls.append(child_control)
            controls.append(child_control)
        container = self._split_controls.get(node.id)
        expected_type = ft.Column if axis == "vertical" else ft.Row
        if not isinstance(container, expected_type):
            if axis == "vertical":
                container = ft.Column(
                    controls=controls,
                    spacing=0,
                    expand=True,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    key=f"split-{node.id}",
                )
            else:
                container = ft.Row(
                    controls=controls,
                    spacing=0,
                    expand=True,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                    key=f"split-{node.id}",
                )
        else:
            container.controls = controls
        self._split_children[node.id] = children_controls
        self._split_controls[node.id] = container
        size = (
            width
            if axis == "horizontal"
            else max(200.0, float(self._page_height or self.config.height) - 120.0)
        )
        self._split_sizes[node.id] = max(1.0, float(size))
        container.expand = expand
        return container

    def _context_signature_value(
        self, tokens: Any, inbox_open: bool, runtime: str | None
    ) -> Any:
        """Everything the context panel renders from, without control objects.

        The panel hosts a scrollable body; rebuilding it when nothing it shows
        changed remounts the scrollbar and makes it flicker during streaming.
        """
        controller = self.controller
        mode = tokens.mode
        actions = tuple(sorted(controller.action_keys.items()))

        def item_signature(item: Any) -> tuple[Any, ...]:
            return (
                item.id,
                item.kind,
                item.category,
                item.runtime,
                item.title,
                item.summary,
                item.status,
                item.submitted,
                item.project,
                item.cwd,
                item.tool,
                item.preview,
                item.session,
                item.created_at,
            )

        if inbox_open:
            items = tuple(item_signature(item) for item in controller.inbox_items("all"))
            detail = controller.inbox_detail
            detail_item = controller.inbox_item(detail) if detail is not None else None
            detail_signature = (
                item_signature(detail_item)
                if detail_item is not None
                else detail
            )
            return (
                "inbox",
                mode,
                controller.inbox_filter,
                detail,
                detail_signature,
                items,
                actions,
            )
        if runtime is None or runtime not in controller.views:
            return ("empty", mode, runtime)
        view = controller.views[runtime]
        state = view.state
        entry = controller.project_for(runtime)
        summary = controller.summary(runtime)
        approvals = tuple(
            (rid, notice.id, notice.tool, notice.preview, notice.session, notice.submitted)
            for notice, rid in controller.pending_approvals()
        )
        return (
            "inspector",
            mode,
            runtime,
            controller.inspector_tab(runtime),
            summary.title,
            summary.state not in ("exited", "failed"),
            state.connected,
            entry.name if entry is not None else "",
            str(entry.root) if entry is not None else "",
            state.selected_change,
            tuple(
                (
                    card.change.verb,
                    card.change.path,
                    card.change.added,
                    card.change.removed,
                    card.change.diff,
                )
                for card in state.changes
            ),
            tuple(
                (
                    task.id,
                    task.state,
                    task.command,
                    task.exit_code,
                    task.started_at,
                    task.finished_at,
                    task.cwd,
                )
                for task in state.tasks.values()
            ),
            tuple(state.usage_log),
            approvals,
            actions,
        )

    def _pane_tab_signature(
        self,
        pane: Any,
        tokens: Any,
        *,
        split_active: bool,
        is_session_pane: bool,
    ) -> Any:
        """Pane tab strip inputs; an unchanged signature keeps the strip mounted."""
        controller = self.controller
        dirty = self._dirty_file_paths()
        tabs: list[tuple[Any, ...]] = []
        for tab in pane.tabs:
            if tab.kind == "file":
                tabs.append(
                    (tab.id, tab.kind, tab.ref, tab.title, tab.ref in dirty)
                )
            elif tab.kind == "session" and tab.ref in controller.views:
                summary = controller.summary(tab.ref)
                tabs.append(
                    (
                        tab.id,
                        tab.kind,
                        tab.ref,
                        tab.title,
                        summary.title,
                        summary.session,
                        summary.state,
                    )
                )
            else:
                tabs.append((tab.id, tab.kind, tab.ref, tab.title))
        return (
            pane.id,
            pane.active_tab_id,
            tuple(tabs),
            tokens.mode,
            split_active,
            is_session_pane,
        )

    def _render_pane(
        self,
        pane: Any,
        tokens: Any,
        layout: Any,
        width: float,
    ) -> Any:
        _ = layout
        controller = self.controller
        workspace = controller.workspace
        session_pane = workspace.session_pane()
        is_session_pane = session_pane is not None and pane.id == session_pane.id
        target = self._pane_targets.get(pane.id)
        body = self._pane_bodies.get(pane.id)
        pane_container = self._pane_controls.get(pane.id)
        split_active = self._split_runtime is not None
        tab_signature = self._pane_tab_signature(
            pane, tokens, split_active=split_active, is_session_pane=is_session_pane
        )
        if (
            self._pane_tab_signatures.get(pane.id) == tab_signature
            and pane.id in self._pane_tab_targets
            and pane.id in self._pane_tab_bars
        ):
            tabs_target = self._pane_tab_targets[pane.id]
            strip = self._pane_tab_bars[pane.id]
        else:
            tabs_target, strip = build_pane_tabs(
                pane,
                controller,
                tokens,
                dirty_files=self._dirty_file_paths(),
                on_activate=self._activate_pane_tab,
                on_close=self._close_pane_tab,
                on_drag_accept=self._workspace_tab_dropped,
                on_new_session=(
                    (lambda: controller.spawn(controller.new_session()))
                    if is_session_pane
                    else None
                ),
                on_toggle_split=self._toggle_split if is_session_pane else None,
                split_active=split_active,
                target=self._pane_tab_targets.get(pane.id),
                strip=self._pane_tab_bars.get(pane.id),
            )
            self._pane_tab_targets[pane.id] = tabs_target
            self._pane_tab_bars[pane.id] = strip
            self._pane_tab_signatures[pane.id] = tab_signature
        if target is None or body is None or pane_container is None:
            body = ft.Container(expand=True)
            pane_container = ft.Container(
                content=ft.Column(
                    controls=[tabs_target, body],
                    spacing=0,
                    expand=True,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
                expand=True,
                bgcolor=tokens.bg_pane,
                key=f"pane-{pane.id}",
            )
            target = ft.DragTarget(
                group="workspace",
                content=pane_container,
                on_accept=lambda event, pid=pane.id: self._workspace_pane_dropped(
                    event, pid
                ),
                on_move=lambda event, pid=pane.id: self._workspace_pane_drag_move(
                    pid, event
                ),
                on_leave=lambda event, pid=pane.id: self._workspace_pane_drag_leave(
                    pid
                ),
                key=f"pane-target-{pane.id}",
            )
            self._pane_targets[pane.id] = target
            self._pane_controls[pane.id] = pane_container
            self._pane_bodies[pane.id] = body
        else:
            pane_container.bgcolor = tokens.bg_pane
        active = pane.active()
        if active is None:
            body.content = ft.Container(
                content=ft.Text(t("空面板 · 拖入标签"), size=12, color=tokens.text_tertiary),
                expand=True,
                alignment=ft.Alignment.CENTER,
            )
        elif active.kind == "file":
            editor = self._editor_view(active.ref)
            editor.set_available_width(max(240, int(width - 32)))
            editor.sync()
            body.content = editor.control
        elif active.ref in controller.views:
            workbench = self._workbench(active.ref)
            workbench.set_available_width(max(220, int(width - 36)))
            workbench.sync()
            body.content = workbench.control
        else:
            body.content = ft.Container(
                content=ft.Text(t("会话不可用"), size=12, color=tokens.text_tertiary),
                expand=True,
                alignment=ft.Alignment.CENTER,
            )
        height = max(160.0, float(self._page_height or self.config.height) - 110.0)
        self._pane_sizes[pane.id] = (max(160.0, float(width)), height)
        return target

    def _parse_workspace_drag(self, data: Any) -> tuple[str, str, str | None] | None:
        if not isinstance(data, str):
            return None
        if data.startswith("tab:"):
            parts = data.split(":", 2)
            if len(parts) == 3 and parts[1]:
                return ("tab", parts[1], parts[2])
            return None
        if data.startswith("pane:"):
            pane_id = data[5:]
            return ("pane", pane_id, None) if pane_id else None
        if data.startswith("file:"):
            path = data[5:]
            return ("file", path, None) if path else None
        if data.startswith("session:"):
            runtime = data[8:]
            return ("session", runtime, None) if runtime else None
        return None

    def _drag_source(self, event: Any) -> tuple[str, str, str | None] | None:
        source = getattr(event, "src", None)
        return self._parse_workspace_drag(getattr(source, "data", None))

    def _apply_workspace_drop(
        self,
        parsed: tuple[str, str, str | None] | None,
        target_pane_id: str,
        *,
        edge: str = "center",
        target_tab_id: str | None = None,
        strip: bool = False,
    ) -> bool:
        if parsed is None:
            return False
        kind, source_pane_id, source_tab_id = parsed
        workspace = self.controller.workspace
        target_pane = workspace.pane(target_pane_id)
        if target_pane is None:
            return False
        changed = False
        if kind == "file":
            path = source_pane_id
            if target_tab_id is not None:
                target_index = next(
                    (
                        index
                        for index, tab in enumerate(target_pane.tabs)
                        if tab.id == target_tab_id
                    ),
                    None,
                )
                if target_index is None:
                    return False
                drop_edge = "center"
            elif strip:
                target_index = None
                drop_edge = "center"
            else:
                target_index = None
                drop_edge = edge
            changed = workspace.open_file_at(
                path,
                target_pane_id,
                drop_edge,
                target_index,
            )
            if changed:
                self._buffer_for(path)
                self._lsp_open(path)
        elif kind == "session":
            runtime = source_pane_id
            if runtime not in self.controller.views:
                return False
            title = self.controller.summary(runtime).title
            drop_edge = "center" if (strip or target_tab_id is not None) else edge
            changed = workspace.open_session_at(
                runtime,
                target_pane_id,
                drop_edge,
                title,
            )
            if changed:
                self.controller.hidden_runtimes.discard(runtime)
                self.controller.active_runtime = runtime
        elif kind == "tab" and source_tab_id is not None:
            if target_tab_id is not None:
                target_index = next(
                    (
                        index
                        for index, tab in enumerate(target_pane.tabs)
                        if tab.id == target_tab_id
                    ),
                    None,
                )
                if target_index is None:
                    return False
                same_pane = source_pane_id == target_pane_id
                changed = (
                    workspace.move_tab(
                        source_tab_id,
                        target_pane_id,
                        target_index,
                        activate=not same_pane,
                    )
                    is not None
                )
            elif strip:
                same_pane = source_pane_id == target_pane_id
                changed = (
                    workspace.move_tab(
                        source_tab_id,
                        target_pane_id,
                        None,
                        activate=not same_pane,
                    )
                    is not None
                )
            elif source_pane_id == target_pane_id and edge == "center":
                changed = workspace.drop_tab(source_tab_id, target_pane_id, "center")
            else:
                changed = workspace.drop_tab(source_tab_id, target_pane_id, edge)
        elif kind == "pane" and source_pane_id != target_pane_id:
            changed = (
                workspace.merge_pane(source_pane_id, target_pane_id)
                if strip
                else workspace.move_pane(source_pane_id, target_pane_id, edge)
            )
        if changed:
            self.controller.workspace_changed()
        return changed

    def _drop_workspace_data(
        self,
        data: str,
        target_pane_id: str,
        *,
        edge: str = "center",
        target_tab_id: str | None = None,
        strip: bool = False,
    ) -> bool:
        return self._apply_workspace_drop(
            self._parse_workspace_drag(data),
            target_pane_id,
            edge=edge,
            target_tab_id=target_tab_id,
            strip=strip,
        )

    def _workspace_tab_dropped(
        self,
        event: Any,
        target_pane_id: str,
        target_tab_id: str | None,
    ) -> None:
        parsed = self._drag_source(event)
        changed = self._apply_workspace_drop(
            parsed,
            target_pane_id,
            strip=True,
            target_tab_id=target_tab_id,
        )
        if not changed:
            self._update_page()

    def _workspace_pane_dropped(
        self,
        event: Any,
        target_pane_id: str,
        edge: str | None = None,
    ) -> None:
        parsed = self._drag_source(event)
        if parsed is None:
            return
        if edge is None:
            edge = self._edge_for_position(target_pane_id, event)
        changed = self._apply_workspace_drop(
            parsed,
            target_pane_id,
            edge=edge,
        )
        self._clear_pane_highlight()
        if not changed:
            self._update_page()

    def _edge_for_position(self, pane_id: str, event: Any) -> str:
        position = getattr(event, "local_position", None)
        if position is None:
            position = getattr(event, "global_position", None)
        if position is None:
            return "center"
        x = getattr(position, "x", None)
        y = getattr(position, "y", None)
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return "center"
        width, height = self._pane_sizes.get(pane_id, (0.0, 0.0))
        if width <= 0 or height <= 0:
            return "center"
        fx = float(x) / width
        fy = float(y) / height
        candidates = (
            ("left", fx),
            ("right", 1.0 - fx),
            ("top", fy),
            ("bottom", 1.0 - fy),
        )
        edge, distance = min(candidates, key=lambda item: item[1])
        return edge if distance <= 0.25 else "center"

    def _workspace_pane_drag_move(self, pane_id: str, event: Any) -> None:
        edge = self._edge_for_position(pane_id, event)
        if self._drag_hover == (pane_id, edge):
            return
        self._clear_pane_highlight()
        self._drag_hover = (pane_id, edge)
        container = self._pane_controls.get(pane_id)
        if container is None:
            return
        accent = self._tokens_current.accent
        if edge == "center":
            border = ft.Border.all(1, accent)
        else:
            border = ft.Border.only(
                left=ft.BorderSide(2, accent) if edge == "left" else None,
                right=ft.BorderSide(2, accent) if edge == "right" else None,
                top=ft.BorderSide(2, accent) if edge == "top" else None,
                bottom=ft.BorderSide(2, accent) if edge == "bottom" else None,
            )
        container.border = border
        self._update_page()

    def _clear_pane_highlight(self) -> None:
        if self._drag_hover is None:
            return
        pane_id, _ = self._drag_hover
        self._drag_hover = None
        container = self._pane_controls.get(pane_id)
        if container is not None:
            container.border = None

    def _workspace_pane_drag_leave(self, pane_id: str) -> None:
        if self._drag_hover is None or self._drag_hover[0] != pane_id:
            return
        self._clear_pane_highlight()
        self._update_page()

    def _set_sidebar_mode(self, mode: str) -> None:
        if mode in ("sessions", "files", "notes") and mode != self._sidebar_mode:
            self._sidebar_mode = mode
            self.controller.notify()

    def _toggle_dir(self, path: str) -> None:
        if path in self._collapsed_dirs:
            self._collapsed_dirs.remove(path)
        else:
            self._collapsed_dirs.add(path)
        self.controller.notify()

    def _refresh_files(self) -> None:
        self._collapsed_dirs.clear()
        self._sidebar_revision += 1
        self.controller.notify()

    def _buffer_for(self, path: str) -> FileBuffer:
        buffer = self._buffers.get(path)
        if buffer is None:
            buffer = load_buffer(self.controller, path)
            self._buffers[path] = buffer
        return buffer

    def _editor_view(self, path: str) -> EditorView:
        view = self._editors.get(path)
        if view is None:
            view = EditorView(
                path,
                self._buffer_for(path),
                self.controller,
                tokens_provider=lambda: self._tokens_current,
                on_change=self._lsp_changed,
                on_save=self._lsp_saved,
                diagnostics_provider=(
                    self._lsp.diagnostics if self._lsp is not None else None
                ),
                lsp_status=(self._lsp.status if self._lsp is not None else None),
                on_send_annotations=self._send_annotations_to_composer,
                annotations=self._notes_store.notes_for(path),
                on_notes_changed=self._save_notes,
            )
            self._editors[path] = view
        return view

    def _open_file(self, path: str) -> None:
        self._buffer_for(path)
        self.controller.open_file(path)
        self._lsp_open(path)

    def _lsp_open(self, path: str) -> None:
        if self._lsp is None:
            return
        buffer = self._buffers.get(path)
        if buffer is None or buffer.error is not None:
            return
        root = project_root_for(self.controller, path)
        if root is None:
            return
        self._lsp.open_document(path, buffer.content, root)

    def _lsp_changed(self, path: str, text: str) -> None:
        if self._lsp is not None:
            self._lsp.change_document(path, text)

    def _lsp_saved(self, path: str, text: str) -> None:
        if self._lsp is not None:
            self._lsp.save_document(path, text)

    def _on_lsp_diagnostics(
        self, path: str, diagnostics: tuple[LspDiagnostic, ...]
    ) -> None:
        def apply() -> None:
            self.controller.notify()
            self._dirty = True

        self.controller.dispatcher.schedule(apply)

    def _dirty_file_paths(self) -> set[str]:
        return {path for path, buffer in self._buffers.items() if buffer.dirty}

    def _project_root(self) -> Path | None:
        entry = self.controller.active_project_entry()
        return entry.root if entry is not None else None

    def _open_file_prompt(self, kind: str, target: str = "") -> None:
        if self._dialogs_blocked():
            return
        root = self._project_root()
        if root is None:
            self.show_notice("(open a project before managing files)")
            return
        tokens = self._tokens_current
        titles = {
            "new_file": t("新建文件"),
            "new_folder": t("新建文件夹"),
            "rename": t("重命名"),
        }
        prefill = ""
        if kind == "rename" and target:
            prefill = project_relative(root, target)
        field = widgets.text_field(
            tokens,
            value=prefill,
            label=t("项目内相对路径"),
            hint=t("例如 src/new_file.py"),
            autofocus=True,
            on_submit=lambda _e: self._submit_file_prompt(),
        )
        error = ft.Text("", size=11.5, color=tokens.error, visible=False)
        self._file_prompt_kind = kind
        self._file_prompt_target = target
        self._file_prompt_field = field
        self._file_prompt_error = error
        dialog = dialogs.alert(
            self._dialog_bounds(),
            title=titles.get(kind, t("文件")),
            content=ft.Column(controls=[field, error], spacing=8, tight=True),
            actions=[
                widgets.flat_button("cancel", self._dismiss_dialog, tokens, compact=True),
                widgets.flat_button(
                    t("确定"),
                    self._submit_file_prompt,
                    tokens,
                    primary=True,
                    compact=True,
                ),
            ],
            preferred_width=420,
            on_dismiss=self._dismiss_dialog,
        )
        self._show_dialog(dialog, "file", preferred_width=420)
        self._update_page()

    def _prompt_error(self, message: str) -> None:
        if self._file_prompt_error is not None:
            self._file_prompt_error.value = message
            self._file_prompt_error.visible = True
        self._update_page()

    def _submit_file_prompt(self) -> None:
        kind = self._file_prompt_kind
        field = self._file_prompt_field
        if kind is None or field is None:
            return
        root = self._project_root()
        if root is None:
            self._dismiss_dialog()
            return
        value = (field.value or "").strip()
        try:
            if kind == "new_file":
                created = create_project_file(root, value)
                self._dismiss_dialog()
                self._open_file(str(created.resolve()))
                self._collapsed_dirs.clear()
                self._sidebar_revision += 1
            elif kind == "new_folder":
                create_project_directory(root, value)
                self._dismiss_dialog()
                self._collapsed_dirs.clear()
                self._sidebar_revision += 1
            elif kind == "rename":
                source = self._file_prompt_target
                if not source:
                    raise ValueError(t("未选择要重命名的路径"))
                renamed = rename_project_entry(root, source, value)
                self._dismiss_dialog()
                self._remap_open_paths(Path(source).resolve(), renamed.resolve())
                self._collapsed_dirs.clear()
                self._sidebar_revision += 1
            else:
                self._dismiss_dialog()
                return
        except (OSError, ValueError) as exc:
            self._prompt_error(str(exc))
            return
        self.controller.notify()
        self._dirty = True

    def _remap_open_paths(self, old: Path, new: Path) -> None:
        old_text = str(old)
        new_text = str(new)

        def remap(path: str) -> str:
            if path == old_text:
                return new_text
            prefix = old_text + os.sep
            if path.startswith(prefix):
                return new_text + path[len(old_text) :]
            return path

        active = self.controller.active_file
        self.controller.workspace.remap_files(
            remap,
            active=remap(active) if active is not None else None,
        )
        new_buffers: dict[str, FileBuffer] = {}
        for path, buffer in self._buffers.items():
            key = remap(path)
            buffer.path = Path(key)
            new_buffers[key] = buffer
        self._buffers = new_buffers
        new_editors: dict[str, EditorView] = {}
        for path, view in self._editors.items():
            key = remap(path)
            view.path = key
            view.buffer = new_buffers.get(key, view.buffer)
            new_editors[key] = view
            if self._lsp is not None and key != path:
                self._lsp.close_document(path)
                self._lsp_open(key)
        self._editors = new_editors
        self._notes_store.remap(remap)
        self._save_notes()

    def _open_delete_dialog(self, target: str) -> None:
        if self._dialogs_blocked():
            return
        root = self._project_root()
        if root is None:
            return
        path = Path(target).resolve()
        buffer = self._buffers.get(str(path))
        if buffer is not None and buffer.dirty:
            self.show_notice(t("(文件有未保存修改; 请先保存或还原再删除)"))
            return
        if path.is_dir() and any(path.iterdir()):
            self.show_notice(t("(目录非空; 仅支持删除空目录)"))
            return
        tokens = self._tokens_current
        rel = project_relative(root, path)
        self._delete_target = str(path)
        self._delete_runtime = self.controller.active_runtime
        dialog = dialogs.alert(
            self._dialog_bounds(),
            title=t("删除"),
            content=ft.Text(
                t("确定删除 {rel} ?", rel=rel),
                size=12,
                color=tokens.text_primary,
                selectable=True,
            ),
            actions=[
                widgets.flat_button("cancel", self._dismiss_dialog, tokens, compact=True),
                widgets.flat_button(
                    t("删除"),
                    self._confirm_delete,
                    tokens,
                    danger=True,
                    compact=True,
                ),
            ],
            preferred_width=380,
            on_dismiss=self._dismiss_dialog,
        )
        self._show_dialog(dialog, "delete", preferred_width=380)
        self._update_page()

    def _confirm_delete(self) -> None:
        target = self._delete_target
        root = self._project_root()
        if target is None or root is None:
            self._dismiss_dialog()
            return
        path = Path(target)
        try:
            delete_project_entry(root, path)
        except (OSError, ValueError) as exc:
            self._dismiss_dialog()
            self.show_notice(f"({exc})")
            return
        self._dismiss_dialog()
        self._sidebar_revision += 1
        prefix = target + os.sep
        for open_path in list(self.controller.open_files):
            if open_path == target or open_path.startswith(prefix):
                self.controller.close_file(open_path)
                if self._lsp is not None:
                    self._lsp.close_document(open_path)
                self._buffers.pop(open_path, None)
                self._editors.pop(open_path, None)
        if self._notes_store.drop_paths(
            lambda item: item == target or item.startswith(prefix)
        ):
            self._save_notes()
        self.controller.notify()
        self._dirty = True

    def _right_visible(self, layout: Any) -> bool:
        return layout.right_resident if self._right_open is None else self._right_open

    def _toggle_inbox(self) -> None:
        controller = self.controller
        layout = self._layout()
        visible = self._right_visible(layout) and (
            controller.active_runtime is not None or controller.inbox_open
        )
        if controller.inbox_open and visible:
            controller.close_inbox()
        else:
            self._right_open = True
            controller.open_inbox()

    def _toggle_right(self) -> None:
        layout = self._layout()
        self._right_open = not self._right_visible(layout)
        self.controller.notify()

    def _close_right(self) -> None:
        self._right_open = False
        if self.controller.inbox_open:
            self.controller.close_inbox()
        else:
            self.controller.notify()

    def _sidebar_signature_value(self) -> Any:
        controller = self.controller
        mode = self._sidebar_mode
        if mode == "notes":
            notes = tuple(
                (
                    note.id,
                    note.path,
                    note.line,
                    note.end_line,
                    note.note,
                    note.quoted,
                    note.id in self._note_selected_ids,
                )
                for note in self._notes_store.all_notes()
            )
            return (mode, notes)
        if mode == "files":
            return (
                mode,
                controller.active_file,
                self._sidebar_revision,
                tuple(sorted(self._collapsed_dirs)),
                tuple(sorted(self._dirty_file_paths())),
                tuple(
                    (entry.key, entry.name, str(entry.root))
                    for entry in controller.registry.projects
                ),
                controller.active_project_key,
            )
        entries = tuple(
            (entry.key, entry.name, str(entry.root))
            for entry in controller.registry.projects
        )
        collapsed = tuple(sorted(controller.collapsed_projects))
        summaries = tuple(
            (
                entry.key,
                tuple(
                    (summary.runtime, summary.title, summary.state, summary.hidden)
                    for summary in controller.summaries_for_project(entry.key)
                ),
            )
            for entry in controller.registry.projects
        )
        return (mode, entries, collapsed, summaries, controller.active_runtime)

    def _render(self) -> None:
        tokens = self._tokens_current
        tokens = theme.resolve(tokens.mode)
        self._tokens_current = tokens
        layout = self._layout()
        controller = self.controller

        # App bar.
        self._app_bar.bgcolor = tokens.bg_base
        self._app_bar.border = ft.Border.only(bottom=ft.BorderSide(1, tokens.line_subtle))
        self._app_bar.content = self._appbar_row(tokens, layout)

        # Body regions: dockable sidebar/context panels around the workspace.
        sidebar_visible = self._sidebar_visible(layout)
        sidebar_side = self._panel_side("sidebar")
        vertical_sidebar = sidebar_side in ("top", "bottom")
        sidebar_width = self._sidebar_actual_width(layout)
        sidebar_height = self._panel_actual_height("sidebar")
        self._sidebar_container.visible = sidebar_visible
        self._sidebar_container.width = None if vertical_sidebar else sidebar_width
        self._sidebar_container.height = sidebar_height if vertical_sidebar else None
        self._sidebar_container.bgcolor = tokens.bg_base
        sidebar_dock = self._dock_grip("sidebar", tokens)
        if sidebar_visible:
            sidebar_signature = self._sidebar_signature_value()
            if (
                self._sidebar_container.content is None
                or sidebar_signature != self._sidebar_signature
            ):
                file_controls = None
                if self._sidebar_mode == "files":
                    file_controls = file_tree_controls(
                        controller,
                        tokens,
                        collapsed=self._collapsed_dirs,
                        dirty_files=self._dirty_file_paths(),
                        on_toggle_dir=self._toggle_dir,
                        on_open_file=self._open_file,
                        on_refresh=self._refresh_files,
                        on_new_file=lambda: self._open_file_prompt("new_file"),
                        on_new_folder=lambda: self._open_file_prompt("new_folder"),
                        on_rename=lambda path: self._open_file_prompt("rename", path),
                        on_delete=self._open_delete_dialog,
                    )
                note_controls = (
                    self._note_sidebar_controls(tokens)
                    if self._sidebar_mode == "notes"
                    else None
                )
                self._sidebar_container.content = build_sidebar(
                    controller,
                    tokens,
                    mode=self._sidebar_mode,
                    file_controls=file_controls,
                    note_controls=note_controls,
                    dock_handle=sidebar_dock,
                    on_set_mode=self._set_sidebar_mode,
                    on_add_project=self._open_add_project,
                    on_toggle_inbox=self._toggle_inbox,
                    more_menu=self._more_popup(tokens, sidebar=True),
                )
                self._sidebar_signature = sidebar_signature
        right_visible = self._right_visible(layout)
        inbox_open = controller.inbox_open
        show_context = right_visible and (
            controller.active_runtime is not None or inbox_open
        )
        context_side = self._panel_side("context")
        vertical_context = context_side in ("top", "bottom")
        context_width = self._right_actual_width(layout)
        context_height = self._panel_actual_height("context")
        if (
            sidebar_visible
            and show_context
            and layout.width < 1100
            and not vertical_sidebar
            and not vertical_context
        ):
            max_side = max(300, layout.width - 300)
            if sidebar_width + context_width > max_side:
                sidebar_width = max(150, min(sidebar_width, int(max_side * 0.45)))
                context_width = max(180, min(context_width, max_side - sidebar_width))
        self._context_container.visible = show_context
        self._context_container.width = None if vertical_context else context_width
        self._context_container.height = context_height if vertical_context else None
        self._context_container.bgcolor = tokens.bg_base
        context_line = tokens.accent if inbox_open else tokens.line_subtle
        self._context_container.border = ft.Border.only(
            left=ft.BorderSide(1, context_line) if context_side == "right" else None,
            right=ft.BorderSide(1, context_line) if context_side == "left" else None,
            top=ft.BorderSide(1, context_line) if context_side == "bottom" else None,
            bottom=ft.BorderSide(1, context_line) if context_side == "top" else None,
        )
        context_dock = self._dock_grip("context", tokens)
        if show_context:
            context_signature = self._context_signature_value(
                tokens, inbox_open, controller.active_runtime
            )
            if (
                self._context_container.content is None
                or context_signature != self._context_signature
            ):
                if inbox_open:
                    context_body = build_inbox(
                        controller,
                        tokens,
                        emphasized=True,
                        dock_handle=context_dock,
                        on_close=self._close_right,
                    )
                else:
                    context_body = build_inspector(
                        controller,
                        controller.active_runtime or "",
                        tokens,
                        dock_handle=context_dock,
                        on_close=self._close_right,
                    )
                self._context_container.content = ft.Container(
                    content=context_body,
                    padding=ft.Padding.only(left=12, right=12, top=10, bottom=12),
                    expand=True,
                )
                self._context_signature = context_signature
        else:
            self._context_container.content = None
            self._context_signature = None

        dock_lists: dict[str, list[ft.Control]] = {
            "left": [],
            "right": [],
            "top": [],
            "bottom": [],
        }
        top_height = 0
        bottom_height = 0
        for panel in ("sidebar", "context"):
            visible = sidebar_visible if panel == "sidebar" else show_context
            if not visible:
                continue
            side = self._panel_side(panel)
            vertical = side in ("top", "bottom")
            height = self._panel_actual_height(panel)
            if panel == "sidebar":
                control = self._sidebar_container
                control.width = None if vertical else sidebar_width
                control.height = height if vertical else None
            else:
                control = self._context_container
                control.width = None if vertical else context_width
                control.height = height if vertical else None
            if side == "top":
                top_height += height + 4
            elif side == "bottom":
                bottom_height += height + 4
            target = self._dock_target(panel, control)
            splitter = self._make_splitter(panel, tokens)
            if side == "left":
                dock_lists["left"].extend([target, splitter])
            elif side == "right":
                dock_lists["right"].extend([splitter, target])
            elif side == "top":
                dock_lists["top"].extend([target, splitter])
            else:
                dock_lists["bottom"].extend([splitter, target])
        try:
            page_height = int(self._page_height or self.page.height or self.config.height)
        except Exception:
            page_height = self.config.height
        center_height = max(160, page_height - 40 - 26 - top_height - bottom_height - 8)
        self._center_dock_size = (float(self._center_width()), float(center_height))
        self._body_row.controls = [
            *dock_lists["left"],
            self._center_dock_host,
            *dock_lists["right"],
        ]
        self._body.controls = [
            *dock_lists["top"],
            self._body_row,
            *dock_lists["bottom"],
        ]

        self._center_container.bgcolor = tokens.bg_pane
        self._render_workspace(tokens, layout)

        # Status bar.
        self._status_bar.bgcolor = tokens.bg_base
        self._status_bar.border = ft.Border.only(top=ft.BorderSide(1, tokens.line_subtle))
        self._status_text.color = tokens.text_secondary
        self._status_text.value = self._status_line(layout)
        status_color = tokens.text_tertiary
        active_runtime = controller.active_runtime
        active_view = controller.views.get(active_runtime) if active_runtime else None
        if active_view is not None:
            state = active_view.state
            if state.approval is not None or state.state == "waiting":
                status_color = tokens.warn
            elif state.turn_active:
                status_color = tokens.accent
            elif state.connected:
                status_color = tokens.ok
        self._status_dot.bgcolor = status_color

        self._sync_panels()
        self._resize_active_dialog()

    def open_model_picker(self, runtime: str | None = None) -> None:
        """Open the model menu for the conversation on screen."""
        controller = self.controller
        target = runtime or self._interaction_runtime() or controller.active_conversation()
        if target is None or target not in controller.views:
            self.show_notice("(open a conversation before choosing its model)")
            return
        controller.spawn(controller.run_command("model", target))

    def _empty_workspace(self, tokens: Any) -> ft.Container:
        return ft.Container(
            content=components.empty_state(
                tokens,
                icon_name="user",
                title=t("没有打开的会话"),
                subtitle=t("Ctrl+K 搜索项目或新建一个会话"),
                actions=[
                    widgets.flat_button(
                        t("+ 新建会话"),
                        lambda: self.controller.spawn(self.controller.new_session()),
                        tokens,
                        primary=True,
                        compact=True,
                    )
                ],
                top_padding=0,
                bottom_padding=0,
            ),
            expand=True,
            alignment=ft.Alignment.CENTER,
        )

    def _breadcrumb(self, tokens: Any) -> str:
        controller = self.controller
        if controller.active_file is not None:
            buffer = self._buffer_for(controller.active_file)
            entry = controller.active_project_entry()
            project = entry.name if entry is not None else ""
            return f"{project} \u203a {buffer.relative}" if project else buffer.relative
        summary = controller.active_summary()
        if summary is None:
            return t("未打开会话")
        title = summary.title or summary.session or t("新会话")
        if title == "当前会话":
            title = t(title)
        return f"{summary.project_name} \u203a {title}"

    def _status_line(self, layout: Any) -> str:
        controller = self.controller
        if controller.active_file is not None:
            buffer = self._buffer_for(controller.active_file)
            dirty = t(" · 已修改") if buffer.dirty else ""
            return t(
                "{relative}{dirty} · 编辑 · Ctrl+K command",
                relative=buffer.relative,
                dirty=dirty,
            )
        runtime = controller.active_runtime
        if runtime is None:
            return workbench_text(
                left=t("未打开会话"), right="", hint="Ctrl+K command"
            )
        view = controller.views.get(runtime)
        summary = controller.summary(runtime)
        if view is None:
            return workbench_text(left="", right="", project=summary.project_name)
        state = view.state
        wait_state = "waiting" if state.approval is not None else state.state
        snapshot = compose_status(
            state.status_left,
            state.status_right,
            model=state.model_label(),
            review=state.review,
            usage=state.usage_log,
            state=wait_state,
            tool=state.tool,
            elapsed=state.elapsed(),
            narrow=layout.width < 1120,
        )
        running_tasks = sum(1 for task in summary.tasks if task.state == "running")
        return workbench_text(
            left=snapshot.left,
            right=snapshot.right,
            project=summary.project_name if layout.width >= 820 else "",
            tasks=running_tasks if layout.width >= 560 else 0,
            pending=len(controller.pending_approvals()) if layout.width >= 480 else 0,
            hint="Ctrl+K command" if layout.width >= 760 else "",
        )

    def show_toast(self, text: str) -> None:
        """Show a transient floating toast instead of inserting a transcript notice."""
        if not text:
            return
        if not self._mounted:
            self._pending_notices.append(text)
            self._dirty = True
            return
        if self._dialog_open:
            # keep toasts out of the modal dialog stack; show once it closes
            self._pending_toasts.append(text)
            return
        tokens = self._tokens_current
        snack = ft.SnackBar(
            content=ft.Text(text, size=12, color=tokens.text_primary),
            bgcolor=tokens.bg_raised,
            behavior=ft.SnackBarBehavior.FLOATING,
            duration=3200,
            margin=ft.Margin.only(left=16, right=16, bottom=46),
            padding=ft.Padding.symmetric(horizontal=14, vertical=10),
            elevation=0,
            shape=ft.RoundedRectangleBorder(radius=8),
            show_close_icon=False,
        )
        with contextlib.suppress(Exception):
            self.page.show_dialog(snack)

    def show_notice(self, text: str) -> None:
        self.show_toast(text)

    # -- panels / dialogs ---------------------------------------------------

    def _dismiss_dialog(self) -> None:
        was_open = self._dialog_open
        if self._dialog_open:
            with contextlib.suppress(Exception):
                self.page.pop_dialog()
            self._dialog_open = False
            self._dialog_kind = None
            self._dialog_sig = None
            self._active_dialog = None
            self._dialog_preferred = None
            self._dialog_content_box = None
            self._dialog_inner_width = None
            self._form_fields = None
            self._form_panel = None
        if was_open:
            self._focus_active_input()
        if self._pending_toasts and not self._dialog_open:
            toasts, self._pending_toasts = self._pending_toasts, []
            for text in toasts:
                self.show_toast(text)

    def _focus_active_input(self) -> None:
        """Return focus to the active composer after a modal closes."""
        runtime = self._interaction_runtime()
        if runtime is None:
            return
        workbench = self._workbenches.get(runtime)
        if workbench is None or getattr(workbench.editor, "disabled", False):
            return
        if self._mounted:
            self.controller.spawn(workbench.editor.focus())

    def _show_dialog(
        self,
        dialog: Any,
        kind: str,
        *,
        preferred_width: int | None = None,
        preferred_height: int | None = None,
        inner_width: tuple[Any, int] | None = None,
    ) -> None:
        with contextlib.suppress(Exception):
            self.page.show_dialog(dialog)
        self._dialog_open = True
        self._dialog_kind = kind
        self._active_dialog = dialog
        self._dialog_preferred = (
            (preferred_width, preferred_height)
            if preferred_width is not None
            else None
        )
        content = getattr(dialog, "content", None)
        self._dialog_content_box = content if isinstance(content, ft.Container) else None
        self._dialog_inner_width = inner_width

    def _resize_active_dialog(self) -> None:
        dialog = self._active_dialog
        preferred = self._dialog_preferred
        if not self._dialog_open or dialog is None or preferred is None:
            return
        bounds = self._dialog_bounds()
        preferred_width, preferred_height = preferred
        with contextlib.suppress(Exception):
            dialog.inset_padding = bounds.inset
        box = self._dialog_content_box
        if box is not None:
            with contextlib.suppress(Exception):
                box.width = bounds.fit_width(preferred_width)
                if preferred_height is not None:
                    box.height = bounds.fit_height(preferred_height)
        if self._dialog_inner_width is not None:
            inner, inner_preferred = self._dialog_inner_width
            with contextlib.suppress(Exception):
                inner.width = bounds.fit_width(inner_preferred)
        if self._dialog_kind == "palette" and self._palette_holder is not None:
            palette_height = bounds.fit_height(420)
            with contextlib.suppress(Exception):
                self._palette_holder.width = bounds.fit_width(560)
                self._palette_holder.height = max(80, palette_height - 70)

    def _sync_panels(self) -> None:
        if self._palette_open or self._dialog_kind == "menu" or self._dialog_kind == "add_project":
            return
        target: tuple[str, str, Any] | None = None
        order = list(self.controller.runtime_order)
        if self.controller.active_runtime in order:
            order.remove(self.controller.active_runtime)
            order.insert(0, self.controller.active_runtime)
        for runtime in order:
            view = self.controller.views.get(runtime)
            if view is not None and view.state.panel is not None:
                name, panel_view = view.state.panel
                target = (runtime, name, panel_view)
                break
        if target is None:
            if self._dialog_kind == "panel":
                self._dismiss_dialog()
            return
        runtime, name, panel_view = target
        signature = (runtime, name, id(panel_view))
        if signature == self._dialog_sig and self._dialog_kind == "panel":
            return
        if self._dialog_open:
            with contextlib.suppress(Exception):
                self.page.pop_dialog()
            self._dialog_open = False
            self._dialog_kind = None
        self._form_fields = None
        self._form_panel = None
        kind = getattr(panel_view, "kind", "info")
        if kind == "options":
            # Option panels are menus rendered inline by the workbench, not
            # modal dialogs: the conversation and composer stay in context.
            if self._dialog_kind == "panel":
                self._dismiss_dialog()
            self._dialog_sig = signature
            return
        tokens = self._tokens_current
        bounds = self._dialog_bounds()
        dialog_title = t("模型设置") if name == "model" else (panel_view.title or name)
        preferred_width = 480
        preferred_height: int | None = None
        inner_width: tuple[Any, int] | None = None
        if kind == "options":
            rows = panel_surfaces.option_rows(
                panel_view,
                on_choose=lambda value, rid=runtime, panel=name: self._submit_panel(rid, panel, value),
                tokens=tokens,
            )
            preferred_height = min(
                420, max(120, 46 * max(1, len(panel_view.options)))
            )
            dialog = dialogs.options(
                bounds,
                title=dialog_title,
                content=ft.Column([rows], scroll=ft.ScrollMode.AUTO, tight=True),
                on_close=self.close_panel,
                preferred_width=preferred_width,
                preferred_height=preferred_height,
            )
        elif kind == "form":
            preferred_width = 460
            content, fields = panel_surfaces.form_fields(
                panel_view,
                tokens=tokens,
                width=bounds.fit_width(preferred_width),
                on_submit=self._submit_form,
            )
            self._form_fields = fields
            self._form_panel = (runtime, name)
            inner_width = (content, preferred_width)
            dialog = dialogs.form(
                bounds,
                title=dialog_title,
                content=content,
                on_cancel=self.close_panel,
                on_save=self._submit_form,
                preferred_width=preferred_width,
            )
        else:
            preferred_width = 520
            content = panel_surfaces.info_body(
                panel_view, tokens=tokens, width=bounds.fit_width(preferred_width)
            )
            inner_width = (content, preferred_width)
            dialog = dialogs.info(
                bounds,
                title=dialog_title,
                content=content,
                on_close=self.close_panel,
                preferred_width=preferred_width,
            )
        self._dialog_sig = signature
        self._show_dialog(
            dialog,
            "panel",
            preferred_width=preferred_width,
            preferred_height=preferred_height,
            inner_width=inner_width,
        )

    def _submit_panel(self, runtime: str, name: str, value: str | Mapping[str, str]) -> None:
        self.controller.spawn(self.controller.submit_panel(runtime, name, value))

    def _submit_form(self) -> None:
        fields = self._form_fields
        panel = self._form_panel
        if fields is None or panel is None:
            return
        value = {key: (control.value or "") for key, control in fields.items()}
        runtime, name = panel
        self.controller.spawn(self.controller.submit_panel(runtime, name, value))

    def submit_panel(self, name: str, value: str | Mapping[str, str]) -> None:
        """Submit a panel on the focused runtime (keyboard/test seam)."""
        runtime = self._interaction_runtime()
        if runtime is None:
            return
        self._submit_panel(runtime, name, value)

    def close_panel(self) -> None:
        controller = self.controller
        runtime = self._interaction_runtime()
        if runtime is None and controller.runtime_order:
            runtime = controller.runtime_order[0]
        view = controller.views.get(runtime) if runtime is not None else None
        if view is not None:
            state = view.state
            if state.approval is not None and state.approval.submitted is None:
                # The approval must be answered; closing just removes dialogs.
                self._dismiss_dialog()
                controller.notify()
                return
            state.panel = None
            if state.bar is not None and state.bar[0] != "approval":
                state.bar = None
        self._dismiss_dialog()
        controller.notify()
        self._dirty = True

    def open_panel(self, name: str, payload: str | None = None) -> None:
        runtime = self._interaction_runtime()
        if runtime is not None:
            self.controller.spawn(self.controller.open_panel(runtime, name, payload))

    # -- command palette ----------------------------------------------------

    def _palette_items(self) -> list[Any]:
        return palette_items(self.controller, self._palette_query)

    def open_palette(self, query: str = "") -> None:
        if self._palette_open:
            self._palette_query = query
            self._palette_index = 0
            self._refresh_palette()
            return
        self._palette_open = True
        self._palette_query = query
        self._palette_index = 0
        tokens = self._tokens_current
        bounds = self._dialog_bounds()
        palette_width = bounds.fit_width(560)
        palette_height = bounds.fit_height(420)
        self._palette_field = widgets.text_field(
            tokens,
            value=query,
            hint=t("搜索项目、会话、命令…"),
            autofocus=True,
            bare=True,
            on_change=lambda e: self._palette_set_query(
                getattr(e, "data", None)
                or getattr(self._palette_field, "value", None)
                or ""
            ),
            on_submit=lambda _e: self._palette_activate(self._palette_index),
        )
        self._palette_holder = ft.Container(
            content=palette_list(
                self._palette_items(),
                self._palette_index,
                self._palette_activate,
                tokens=tokens,
            ),
            width=palette_width,
            height=max(80, palette_height - 70),
        )
        dialog = dialogs.alert(
            bounds,
            title=t("命令与搜索"),
            content=ft.Column(
                controls=[
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                icons.glyph("search", size=12, tokens=tokens),
                                self._palette_field,
                            ],
                            spacing=6,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                        ),
                        bgcolor=tokens.bg_pane,
                        border=ft.Border.all(1, tokens.line_subtle),
                        border_radius=6,
                        padding=ft.Padding.symmetric(horizontal=8, vertical=2),
                    ),
                    self._palette_holder,
                ],
                spacing=8,
                tight=True,
            ),
            actions=[widgets.flat_button("close", self.close_palette, tokens, compact=True)],
            preferred_width=560,
            preferred_height=420,
            on_dismiss=self.close_palette,
        )
        self._show_dialog(
            dialog, "palette", preferred_width=560, preferred_height=420
        )
        self._dirty = True

    def _refresh_palette(self) -> None:
        if not self._palette_open or self._palette_holder is None:
            return
        items = self._palette_items()
        if items:
            self._palette_index = max(0, min(self._palette_index, len(items) - 1))
        else:
            self._palette_index = 0
        self._palette_holder.content = palette_list(
            items,
            self._palette_index,
            self._palette_activate,
            tokens=self._tokens_current,
        )
        self._dirty = True

    def _palette_set_query(self, query: str) -> None:
        self._palette_query = query
        self._palette_index = 0
        if self._palette_field is not None and self._palette_field.value != query:
            self._palette_field.value = query
        self._refresh_palette()
        self._update_page()

    def _palette_move(self, delta: int) -> None:
        items = self._palette_items()
        if not items:
            return
        self._palette_index = max(0, min(self._palette_index + delta, len(items) - 1))
        self._refresh_palette()
        self._update_page()

    def _palette_activate(self, index: int) -> None:
        items = self._palette_items()
        if not items or index < 0 or index >= len(items):
            return
        item = items[index]
        self.close_palette()
        controller = self.controller
        kind, _, ident = item.key.partition(":")
        if kind == "command":
            if ident == "export":
                runtime = self._interaction_runtime() or controller.active_runtime
                if runtime is not None and runtime in controller.views:
                    self._workbench(runtime).export_transcript("")
                else:
                    self.show_toast("(open a conversation before exporting)")
            else:
                controller.spawn(controller.run_command(ident))
        elif kind == "project":
            controller.spawn(controller.open_project_workbench(ident))
        elif kind == "session":
            controller.open_workbench(ident)
        self._dirty = True

    def close_palette(self) -> None:
        if not self._palette_open:
            return
        self._palette_open = False
        self._palette_field = None
        self._palette_holder = None
        if self._dialog_kind == "palette":
            self._dismiss_dialog()
        self._dirty = True

    def toggle_palette(self) -> None:
        if self._palette_open:
            self.close_palette()
        else:
            self.open_palette()

    # -- cross-file notes ---------------------------------------------------

    def _save_notes(self) -> None:
        with contextlib.suppress(Exception):
            gui_config.remember_notes(self._notes_store.records())

    def _note_display_path(self, path: str) -> str:
        try:
            resolved = Path(path).resolve()
        except OSError:
            return Path(path).name
        active_entry = self.controller.active_project_entry()
        active_key = getattr(active_entry, "key", None)
        for entry in self.controller.registry.projects:
            try:
                root = Path(entry.root).resolve()
            except OSError:
                continue
            if resolved == root or root in resolved.parents:
                try:
                    rel = resolved.relative_to(root).as_posix()
                except ValueError:
                    continue
                if active_key is not None and entry.key != active_key:
                    return f"{entry.name}/{rel}"
                return rel
        return resolved.name

    def _note_preview(self, note: Annotation) -> str:
        preview = note.quoted.strip().replace("\n", " ⏎ ")
        return preview if len(preview) <= 120 else preview[:117] + "…"

    def _refresh_note_views(self) -> None:
        for view in list(self._editors.values()):
            view.sync()

    def _note_sidebar_controls(self, tokens: Any) -> list[ft.Control]:
        notes = self._notes_store.all_notes()
        valid = {note.id for note in notes}
        self._note_selected_ids &= valid
        selected = self._notes_store.selected(self._note_selected_ids)
        all_selected = bool(notes) and len(self._note_selected_ids) == len(notes)
        controls: list[ft.Control] = [
            ft.Container(
                content=ft.Text(
                    t("笔记 · {count}", count=len(notes))
                    if notes
                    else t("笔记"),
                    size=10.5,
                    weight=ft.FontWeight.W_600,
                    color=tokens.text_tertiary,
                ),
                padding=ft.Padding.only(left=8, top=6, bottom=2),
            )
        ]
        if not notes:
            controls.append(
                ft.Container(
                    content=ft.Text(
                        t("暂无笔记; 选中代码后按 Ctrl+Alt+N 添加"),
                        size=11,
                        color=tokens.text_tertiary,
                    ),
                    padding=ft.Padding.only(left=8, right=8, top=6, bottom=6),
                )
            )
            return controls
        controls.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        widgets.flat_button(
                            t("取消全选") if all_selected else t("全选"),
                            self._toggle_all_notes,
                            tokens,
                            compact=True,
                        ),
                        widgets.flat_button(
                            t("删除所选"),
                            self._remove_selected_notes,
                            tokens,
                            compact=True,
                            disabled=not selected,
                        ),
                        widgets.flat_button(
                            t("清空"),
                            self._clear_notes,
                            tokens,
                            compact=True,
                        ),
                    ],
                    spacing=4,
                    run_spacing=4,
                    wrap=True,
                ),
                padding=ft.Padding.only(left=4, right=4, bottom=2),
            )
        )
        controls.append(
            ft.Container(
                content=ft.Row(
                    controls=[
                        annotation_send_control(
                            selected,
                            self.controller,
                            self._send_annotations_to_composer,
                            t("发送所选 {count}", count=len(selected))
                            if selected
                            else t("发送所选"),
                            tokens,
                            compact=True,
                            primary=bool(selected),
                        ),
                        annotation_send_control(
                            notes,
                            self.controller,
                            self._send_annotations_to_composer,
                            t("发送全部 {count}", count=len(notes)),
                            tokens,
                            compact=True,
                            primary=not selected,
                        ),
                    ],
                    spacing=4,
                    run_spacing=4,
                    wrap=True,
                ),
                padding=ft.Padding.only(left=4, right=4, bottom=4),
            )
        )
        grouped: dict[str, list[Annotation]] = {}
        for note in notes:
            grouped.setdefault(note.path, []).append(note)
        paths = sorted(
            grouped,
            key=lambda item: (self._note_display_path(item).lower(), item),
        )
        for path in paths:
            display = self._note_display_path(path)
            controls.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            icons.glyph("file", size=11, tokens=tokens, width=12),
                            ft.Text(
                                display,
                                font_family="monospace",
                                size=10.5,
                                color=tokens.text_secondary,
                                expand=True,
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=5,
                    ),
                    padding=ft.Padding.only(left=8, right=6, top=6, bottom=2),
                    tooltip=path,
                )
            )
            for note in grouped[path]:
                is_selected = note.id in self._note_selected_ids
                body = ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Row(
                                controls=[
                                    components.badge(
                                        note.line_label,
                                        tokens,
                                        tone="muted",
                                        size=9.5,
                                        mono=True,
                                    ),
                                    ft.Text(
                                        self._note_preview(note) or t("(整行)"),
                                        font_family="monospace",
                                        size=10,
                                        color=tokens.text_tertiary,
                                        expand=True,
                                        max_lines=1,
                                        overflow=ft.TextOverflow.ELLIPSIS,
                                    ),
                                ],
                                spacing=4,
                                vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            ),
                            ft.Text(
                                note.note,
                                size=11,
                                color=tokens.text_primary,
                                max_lines=3,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=2,
                        tight=True,
                    ),
                    expand=True,
                    tooltip=t("打开文件并定位到该笔记"),
                    on_click=lambda _e, target_path=path, target_note=note: self._jump_to_note(
                        target_path, target_note
                    ),
                )
                controls.append(
                    ft.Container(
                        content=ft.Row(
                            controls=[
                                ft.Checkbox(
                                    value=is_selected,
                                    on_change=lambda _e, note_id=note.id: self._toggle_note_selected(
                                        note_id
                                    ),
                                    active_color=tokens.accent,
                                    check_color=tokens.bg_base,
                                    width=20,
                                    height=20,
                                    visual_density=ft.VisualDensity.COMPACT,
                                ),
                                body,
                            ],
                            spacing=4,
                            vertical_alignment=ft.CrossAxisAlignment.START,
                        ),
                        bgcolor=tokens.bg_raised,
                        border=ft.Border.all(
                            1,
                            tokens.accent if is_selected else tokens.line_subtle,
                        ),
                        border_radius=6,
                        padding=ft.Padding.symmetric(horizontal=4, vertical=6),
                    )
                )
        return controls

    def _toggle_note_selected(self, note_id: str, selected: bool | None = None) -> None:
        if self._notes_store.find(note_id) is None:
            return
        if selected is None:
            if note_id in self._note_selected_ids:
                self._note_selected_ids.discard(note_id)
            else:
                self._note_selected_ids.add(note_id)
        elif selected:
            self._note_selected_ids.add(note_id)
        else:
            self._note_selected_ids.discard(note_id)
        self.controller.notify()

    def _toggle_all_notes(self) -> None:
        notes = self._notes_store.all_notes()
        if not notes:
            return
        ids = {note.id for note in notes}
        if self._note_selected_ids == ids:
            self._note_selected_ids.clear()
        else:
            self._note_selected_ids = ids
        self.controller.notify()

    def _remove_selected_notes(self) -> None:
        if not self._note_selected_ids:
            return
        if not self._notes_store.remove_ids(set(self._note_selected_ids)):
            return
        self._note_selected_ids.clear()
        self._save_notes()
        self._refresh_note_views()
        self.controller.notify()

    def _clear_notes(self) -> None:
        if not self._notes_store.clear():
            return
        self._note_selected_ids.clear()
        self._save_notes()
        self._refresh_note_views()
        self.controller.notify()

    def _jump_to_note(self, path: str, annotation: Annotation) -> None:
        if not Path(path).is_file():
            self.show_notice(t("(笔记对应的文件不存在)"))
            return
        self._open_file(path)
        view = self._editor_view(path)
        if view.buffer.error is not None:
            self.show_notice(f"({view.buffer.error})")
            return
        view._show_preview = False
        view._show_diff = False
        start, end = annotation.selection_offsets(view.buffer.content)
        selection = ft.TextSelection(base_offset=start, extent_offset=end)
        view._selection = selection
        view._selected_text = view.buffer.content[start:end]
        view._editor.selection = selection
        view.sync()
        self.controller.notify()
        self._render()
        self._update_page()
        attached = False
        try:
            _ = view._editor.page
            attached = True
        except RuntimeError:
            attached = False
        if attached:
            self.controller.spawn(self._reveal_note_selection(path, selection))

    async def _reveal_note_selection(
        self, path: str, selection: ft.TextSelection
    ) -> None:
        import anyio

        await anyio.sleep(0.08)
        view = self._editors.get(path)
        if view is None:
            return
        with contextlib.suppress(Exception):
            await view._editor.reveal(selection)

    # -- add project --------------------------------------------------------

    def _open_add_project(self) -> None:
        if self._dialogs_blocked():
            return
        tokens = self._tokens_current
        bounds = self._dialog_bounds()
        content_width = max(280, bounds.fit_width(460) - 32)
        field = widgets.text_field(
            tokens,
            value="",
            hint="/path/to/project",
            autofocus=True,
            on_submit=lambda _e: self._submit_add_project(),
            on_change=self._add_project_path_changed,
        )
        field.width = content_width
        self._add_project_field = field
        error = ft.Text("", size=11.5, color=tokens.error, visible=False)
        self._add_project_error = error
        browser_path = ft.Text(
            "",
            size=11.5,
            color=tokens.text_secondary,
            expand=True,
            overflow=ft.TextOverflow.ELLIPSIS,
        )
        browser_list = ft.Column(
            controls=[],
            spacing=2,
            tight=True,
            scroll=ft.ScrollMode.AUTO,
        )
        browser = ft.Container(
            content=ft.Column(
                controls=[
                    ft.Row(
                        controls=[
                            widgets.flat_button(
                                t("上级"),
                                self._add_project_browse_up,
                                tokens,
                                compact=False,
                            ),
                            browser_path,
                        ],
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Container(
                        content=browser_list,
                        width=content_width,
                        height=180,
                        bgcolor=tokens.bg_pane,
                        border=ft.Border.all(1, tokens.line_subtle),
                        border_radius=6,
                        padding=4,
                        clip_behavior=ft.ClipBehavior.HARD_EDGE,
                    ),
                ],
                spacing=6,
                tight=True,
            ),
            visible=False,
        )
        self._add_project_browser = browser
        self._add_project_browser_list = browser_list
        self._add_project_browser_path = browser_path
        self._add_project_browse_dir = None

        dialog = dialogs.alert(
            bounds,
            title=t("添加项目"),
            content=ft.Column(
                controls=[
                    ft.Text(
                        t("项目目录"),
                        size=11.5,
                        weight=ft.FontWeight.W_500,
                        color=tokens.text_secondary,
                    ),
                    field,
                    ft.Row(
                        controls=[
                            widgets.flat_button(
                                t("选择目录…"),
                                self._show_add_project_browser,
                                tokens,
                                compact=False,
                            )
                        ],
                        spacing=0,
                    ),
                    browser,
                    error,
                ],
                spacing=8,
                tight=True,
            ),
            actions=[
                widgets.flat_button(
                    t("取消"), self._dismiss_dialog, tokens, compact=False
                ),
                widgets.flat_button(
                    t("添加"), self._submit_add_project, tokens, primary=True, compact=False
                ),
            ],
            preferred_width=460,
            on_dismiss=self._dismiss_dialog,
        )
        self._show_dialog(dialog, "add_project", preferred_width=460)
        self._dirty = True

    def _add_project_path_changed(self, event: Any = None) -> None:
        if self._add_project_error is not None and self._add_project_error.visible:
            self._add_project_error.visible = False
            self._update_page()

    def _show_add_project_browser(self) -> None:
        field = self._add_project_field
        raw = (field.value or "").strip() if field is not None else ""
        candidate = existing_directory(raw) if raw else None
        if candidate is None:
            candidate = existing_directory(str(Path.cwd())) or Path.home()
        if self._add_project_browser is not None:
            self._add_project_browser.visible = True
        self._load_add_project_dir(candidate)

    def _load_add_project_dir(self, directory: Path) -> None:
        try:
            resolved = directory.expanduser().resolve()
        except (OSError, ValueError):
            resolved = directory
        self._add_project_browse_dir = resolved
        if self._add_project_field is not None:
            self._add_project_field.value = str(resolved)
        if self._add_project_browser_path is not None:
            self._add_project_browser_path.value = str(resolved)
        if self._add_project_error is not None:
            self._add_project_error.visible = False
        rows: list[ft.Control] = []
        tokens = self._tokens_current
        try:
            children = sorted(
                (item for item in resolved.iterdir() if item.is_dir()),
                key=lambda item: item.name.lower(),
            )
        except OSError as exc:
            rows.append(
                ft.Text(
                    t("无法读取目录: {exc}", exc=exc),
                    size=11.5,
                    color=tokens.error,
                )
            )
        else:
            rows.extend(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            icons.glyph(
                                "folder_closed",
                                size=11,
                                tokens=tokens,
                                width=14,
                            ),
                            ft.Text(
                                child.name,
                                size=12,
                                color=tokens.text_primary,
                                expand=True,
                                max_lines=1,
                                overflow=ft.TextOverflow.ELLIPSIS,
                            ),
                        ],
                        spacing=6,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=ft.Padding.symmetric(horizontal=6, vertical=5),
                    border_radius=4,
                    tooltip=str(child),
                    on_click=lambda _e, target=child: self._load_add_project_dir(target),
                )
                for child in children[:200]
            )
            if not rows:
                rows.append(
                    ft.Text(
                        t("(没有子目录)"),
                        size=11.5,
                        color=tokens.text_tertiary,
                    )
                )
            if len(children) > 200:
                rows.append(
                    ft.Text(
                        t("… 其余目录未显示"),
                        size=11,
                        color=tokens.text_tertiary,
                    )
                )
        if self._add_project_browser_list is not None:
            self._add_project_browser_list.controls = rows
        self._update_page()

    def _add_project_browse_up(self) -> None:
        current = self._add_project_browse_dir
        if current is None:
            return
        parent = current.parent
        if parent == current:
            return
        self._load_add_project_dir(parent)

    def _open_image_picker(self, runtime: str) -> None:
        if self._dialogs_blocked() or runtime not in self.controller.views:
            return
        tokens = self._tokens_current
        entry = self.controller.project_for(runtime)
        root = entry.root if entry is not None else Path.cwd()
        field = widgets.text_field(
            tokens,
            value="",
            label=t("图片路径"),
            hint=t("项目内相对路径或绝对路径"),
            autofocus=True,
            on_submit=lambda _e: self._submit_image_picker(),
        )
        error = ft.Text("", size=11.5, color=tokens.error, visible=False)
        images = project_images(root, limit=60)
        rows: list[ft.Control] = []
        for relative in images[:24]:
            full = root / relative
            rows.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Image(
                                src=str(full),
                                width=42,
                                height=30,
                                fit=ft.BoxFit.COVER,
                                border_radius=4,
                            ),
                            ft.Text(
                                relative,
                                size=11.5,
                                color=tokens.text_primary,
                                overflow=ft.TextOverflow.ELLIPSIS,
                                expand=True,
                            ),
                        ],
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=ft.Padding.symmetric(horizontal=6, vertical=4),
                    border_radius=5,
                    on_click=lambda _e, value=relative: self._submit_image_picker(value),
                )
            )
        controls: list[ft.Control] = [field, error]
        if rows:
            controls.append(
                ft.Text(t("项目中的图片"), size=11, color=tokens.text_secondary)
            )
            controls.append(
                ft.Column(
                    controls=rows,
                    spacing=2,
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                    height=min(len(rows) * 40, 220),
                )
            )
        else:
            controls.append(
                ft.Text(
                    t("项目中没有支持的图片; 可输入路径, 或关闭后用 Ctrl+V 粘贴剪贴板图片。"),
                    size=11,
                    color=tokens.text_secondary,
                )
            )
        self._image_field = field
        self._image_error = error
        self._image_runtime = runtime
        dialog = dialogs.alert(
            self._dialog_bounds(),
            title=t("添加图片"),
            content=ft.Column(
                controls=controls,
                spacing=8,
                tight=True,
                scroll=ft.ScrollMode.AUTO,
                expand=True,
            ),
            actions=[
                widgets.flat_button("cancel", self._dismiss_dialog, tokens, compact=True),
                widgets.flat_button(
                    t("添加"),
                    lambda: self._submit_image_picker(),
                    tokens,
                    primary=True,
                    compact=True,
                ),
            ],
            preferred_width=460,
            preferred_height=420,
            on_dismiss=self._dismiss_dialog,
        )
        self._show_dialog(
            dialog, "image", preferred_width=460, preferred_height=420
        )
        self._update_page()

    def _submit_image_picker(self, value: str | None = None) -> None:
        field = self._image_field
        runtime = self._image_runtime
        if field is None or runtime is None:
            return
        if value is not None:
            field.value = value
        failure = self._workbench(runtime).add_image_path(field.value or "")
        if failure is not None:
            if self._image_error is not None:
                self._image_error.value = failure
                self._image_error.visible = True
            self._update_page()
            return
        self._dismiss_dialog()
        self._update_page()

    def _open_approvals(self) -> None:
        controller = self.controller
        self._right_open = True
        controller.open_inbox()
        controller.set_inbox_filter("decision")

    def _open_usage(self, runtime: str) -> None:
        """Show the runtime's usage tip as a transient toast; keep the sidebar closed."""
        if runtime not in self.controller.views:
            return
        self.show_toast(self._workbench(runtime).usage_tip_text())

    def _dialogs_blocked(self) -> bool:
        return self._dialog_open or self._palette_open

    def _submit_add_project(self) -> None:
        field = self._add_project_field
        text = (field.value or "") if field is not None else ""
        if not self.add_project(text):
            if self._add_project_error is not None:
                self._add_project_error.value = t("目录不存在或无法读取")
                self._add_project_error.visible = True
                self._update_page()
            return
        self._dismiss_dialog()

    def add_project(self, path: Path | str, *, name: str = "") -> bool:
        directory = existing_directory(str(path))
        if directory is None:
            self.show_notice(f"(project path is not a directory: {path})")
            return False
        try:
            self.controller.add_project(directory, name=name)
        except (OSError, ValueError) as exc:
            self.show_notice(f"({exc})")
            return False
        self._dirty = True
        return True

    def _more_actions(self) -> list[tuple[str, Callable[[], Any]]]:
        """The more menu's actions, shared by the app bar and sidebar entries."""

        def send(line: str) -> None:
            runtime = self._interaction_runtime() or (
                self.controller.runtime_order[0] if self.controller.runtime_order else None
            )
            if runtime is not None:
                self.controller.spawn(self.controller.send_line(runtime, line))

        def open_profile() -> None:
            self.open_panel("profile")

        def open_model() -> None:
            self.open_model_picker()

        def open_add_project() -> None:
            self._open_add_project()

        def reload_config() -> None:
            send("/reload")

        def toggle_theme() -> None:
            self._toggle_theme()

        def toggle_language() -> None:
            self.toggle_language()

        def export_transcript() -> None:
            runtime = self._interaction_runtime() or (
                self.controller.active_runtime
                or (
                    self.controller.runtime_order[0]
                    if self.controller.runtime_order
                    else None
                )
            )
            if runtime is not None and runtime in self.controller.views:
                self._workbench(runtime).export_transcript("")
            else:
                self.show_toast("(open a conversation before exporting)")

        def quit_app() -> None:
            runtime = self.controller.active_runtime or (
                self.controller.runtime_order[0] if self.controller.runtime_order else None
            )
            if runtime is not None:
                self.controller.spawn(self.controller.send_line(runtime, "/quit"))
            else:
                self.request_close()

        return [
            (t("模型设置"), open_model),
            ("add project", open_add_project),
            ("profiles", open_profile),
            (t("导出对话"), export_transcript),
            ("reload config", reload_config),
            ("toggle theme", toggle_theme),
            (t("语言：English"), toggle_language),  # noqa: RUF001
            ("quit", quit_app),
        ]

    def _more_popup(self, tokens: Any, *, sidebar: bool = False) -> ft.PopupMenuButton:
        """The more actions as an anchored dropdown menu."""
        content = None
        if sidebar:
            content = ft.Container(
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
                tooltip=t("更多"),
            )
        button = widgets.popup_menu(
            self._more_actions(),
            tokens,
            tooltip=t("更多"),
            icon="more",
            content=content,
        )
        if not sidebar:
            self._more_menu_button = button
        return button

    # -- theme menu / text dialogs -----------------------------------------

    def _show_more(self) -> ft.PopupMenuButton | None:
        """Compatibility seam: return the app-bar more dropdown button."""
        return self._more_menu_button

    def _send_annotations_to_composer(
        self,
        annotations: list[Annotation],
        runtime: str | None = None,
    ) -> bool:
        """Put one or more annotations into the chosen session's composer."""
        if not annotations:
            return False
        controller = self.controller
        if runtime is None or runtime not in controller.views:
            runtime = self._interaction_runtime()
        if runtime is None or runtime not in controller.views:
            visible = controller.visible_runtimes()
            runtime = visible[0] if visible else (
                controller.runtime_order[0] if controller.runtime_order else None
            )
        if runtime is None or runtime not in controller.views:
            self.show_notice(t("(没有可用的 Agent 会话)"))
            return False
        workbench = self._workbench(runtime)
        if workbench._locked(workbench.state):
            self.show_notice(t("(Agent 输入区已锁定; 请先处理待决定项)"))
            return False
        entry = controller.project_for(runtime) or controller.active_project_entry()
        fallback_root = Path(entry.root) if entry is not None else None
        messages: list[str] = []
        for annotation in annotations:
            relative = annotation.relative
            root = project_root_for(controller, annotation.path) or fallback_root
            if root is not None:
                with contextlib.suppress(OSError, ValueError):
                    relative = (
                        Path(annotation.path)
                        .resolve()
                        .relative_to(root.resolve())
                        .as_posix()
                    )
            messages.append(annotation.format_message(relative))
        message = "\n\n---\n\n".join(messages)
        controller.open_workbench(runtime)
        self._focus_runtime(runtime)
        if not workbench.insert_draft_text(message):
            self.show_notice(t("(无法写入会话输入框)"))
            return False
        self.controller.notify()
        self._dirty = True
        title = runtime
        with contextlib.suppress(Exception):
            title = controller.summary(runtime).title or runtime
        if title == "当前会话":
            title = t(title)
        self.show_toast(t("已填入输入框 · {title}", title=title))
        return True

    def _send_annotation_to_agent(self, annotation: Annotation) -> bool:
        """Compatibility wrapper: put one annotation into the composer."""
        return self._send_annotations_to_composer([annotation], None)

    def _show_text_dialog(self, title: str, body: str, *, monospace: bool = True) -> None:
        if self._dialog_open and self._dialog_kind != "menu":
            with contextlib.suppress(Exception):
                self.page.pop_dialog()
            self._dialog_open = False
        tokens = self._tokens_current
        dialog = dialogs.alert(
            self._dialog_bounds(),
            title=title,
            content=ft.Container(
                content=ft.Column(
                    [
                        ft.Text(
                            body,
                            selectable=True,
                            font_family="monospace" if monospace else None,
                            size=12,
                            color=tokens.text_primary,
                        )
                    ],
                    scroll=ft.ScrollMode.AUTO,
                ),
                bgcolor=tokens.bg_pane,
                border=ft.Border.all(1, tokens.line_subtle),
                border_radius=6,
                padding=10,
            ),
            actions=[widgets.flat_button("close", self._dismiss_text_dialog, tokens, compact=True)],
            preferred_width=720,
            preferred_height=460,
            on_dismiss=self._dismiss_text_dialog,
        )
        self._show_dialog(
            dialog, "text", preferred_width=720, preferred_height=460
        )
        self._update_page()

    def _dismiss_text_dialog(self) -> None:
        self._dismiss_dialog()
        self._dirty = True

    # -- workspace persistence ---------------------------------------------

    def _layout_snapshot(self) -> dict[str, Any]:
        return {
            "workspace": self.controller.workspace.snapshot(),
            "panel_sides": dict(self._panel_sides),
            "panel_heights": dict(self._panel_heights),
            "sidebar_width": self._sidebar_width,
            "right_width": self._right_width,
            "sidebar_open": self._sidebar_open,
            "right_open": self._right_open,
            "sidebar_mode": self._sidebar_mode,
            "active_runtime": self.controller.active_runtime,
        }

    def _persist_layout(self, *, force: bool = False) -> None:
        if not self._layout_ready:
            return
        entry = self.controller.active_project_entry()
        if entry is None:
            return
        snapshot = self._layout_snapshot()
        if not force and snapshot == self._last_layout:
            return
        self._last_layout = snapshot
        with contextlib.suppress(Exception):
            gui_config.remember_workspace_layout(entry.key, snapshot)

    def _restore_layout(self) -> None:
        entry = self.controller.active_project_entry()
        if entry is not None:
            data = gui_config.load_workspace_layout(entry.key)
            if isinstance(data, Mapping):
                self._apply_saved_layout(data)
        self._last_layout = self._layout_snapshot()
        self._layout_ready = True

    def _apply_saved_layout(self, data: Mapping[str, Any]) -> None:
        sides = data.get("panel_sides")
        if isinstance(sides, Mapping):
            for panel in ("sidebar", "context"):
                side = sides.get(panel)
                if side in ("left", "right", "top", "bottom"):
                    self._panel_sides[panel] = str(side)
            if self._panel_sides["sidebar"] == self._panel_sides["context"]:
                fallback = (
                    "bottom" if self._panel_sides["sidebar"] != "bottom" else "right"
                )
                self._panel_sides["context"] = fallback
        heights = data.get("panel_heights")
        if isinstance(heights, Mapping):
            for panel in ("sidebar", "context"):
                value = heights.get(panel)
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value > 0
                ):
                    self._panel_heights[panel] = value
        for attr, key in (
            ("_sidebar_width", "sidebar_width"),
            ("_right_width", "right_width"),
        ):
            value = data.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                setattr(self, attr, value)
        for attr, key in (
            ("_sidebar_open", "sidebar_open"),
            ("_right_open", "right_open"),
        ):
            value = data.get(key)
            if value is None or isinstance(value, bool):
                setattr(self, attr, value)
        mode = data.get("sidebar_mode")
        if mode in ("sessions", "files", "notes"):
            self._sidebar_mode = str(mode)
        ws_data = data.get("workspace")
        if not isinstance(ws_data, Mapping):
            return
        controller = self.controller
        dropped = controller.workspace.restore_snapshot(
            ws_data,
            available_sessions=set(controller.runtime_order),
            valid_file=lambda path: Path(path).is_file(),
        )
        focused = controller.workspace.focused_pane()
        saved_runtime = data.get("active_runtime")
        active = focused.active() if focused is not None else None
        if (
            active is not None
            and active.kind == "session"
            and active.ref in controller.views
        ):
            controller.active_runtime = active.ref
        elif isinstance(saved_runtime, str) and saved_runtime in controller.views:
            controller.active_runtime = saved_runtime
        controller.workspace_changed()
        for path in controller.open_files:
            self._buffer_for(path)
            self._lsp_open(path)
        if dropped:
            names = ", ".join(Path(path).name for path in dropped[:3])
            more = "…" if len(dropped) > 3 else ""
            self._pending_notices.append(
                t(
                    "(已移除不存在的文件标签: {names}{more})",
                    names=names,
                    more=more,
                )
            )

    def _close_active_tab(self) -> None:
        pane = self.controller.workspace.focused_pane()
        if pane is None:
            return
        tab = pane.active() or (pane.tabs[0] if pane.tabs else None)
        if tab is None:
            return
        self._close_pane_tab(pane.id, tab.id)

    def _cycle_tab(self, delta: int) -> None:
        pane = self.controller.workspace.focused_pane()
        if pane is None or not pane.tabs:
            return
        index = next(
            (
                position
                for position, tab in enumerate(pane.tabs)
                if tab.id == pane.active_tab_id
            ),
            0,
        )
        target = pane.tabs[(index + delta) % len(pane.tabs)]
        self._activate_pane_tab(pane.id, target.id)

    def _cycle_pane(self, delta: int) -> None:
        workspace = self.controller.workspace
        panes = workspace.panes()
        if not panes:
            return
        focused = workspace.focused_pane()
        index = panes.index(focused) if focused in panes else 0
        target = panes[(index + delta) % len(panes)]
        workspace.focus(target.id)
        tab = target.active()
        if (
            tab is not None
            and tab.kind == "session"
            and tab.ref in self.controller.views
        ):
            self.controller.active_runtime = tab.ref
            self.controller.hidden_runtimes.discard(tab.ref)
        self.controller.workspace_changed()

    # -- keyboard -----------------------------------------------------------


    def _on_keyboard(self, event: Any) -> None:
        key = str(getattr(event, "key", ""))
        ctrl = bool(getattr(event, "ctrl", False))
        alt = bool(getattr(event, "alt", False))
        shift = bool(getattr(event, "shift", False))
        pressed = gui_keys.chord_from_event(key, ctrl=ctrl, alt=alt, shift=shift)

        if self._palette_open:
            if pressed in ("down", "up"):
                self._palette_move(1 if pressed == "down" else -1)
                return
            if pressed == "enter":
                self._palette_activate(self._palette_index)
                return
            if pressed in ("escape", "ctrl+k"):
                self.close_palette()
                return
            return

        if self._dialog_open and pressed != "escape":
            # A modal dialog owns the keyboard; page-level shortcuts must not
            # fire behind it.
            return

        workbench: WorkbenchView | None = None
        target_runtime = self._interaction_runtime()
        if target_runtime is not None:
            workbench = self._workbenches.get(target_runtime)
            if workbench is not None and workbench.handle_key(pressed):
                return

        action = gui_keys.action_for(self._chords, pressed)
        if action in ("approve", "refuse", "always"):
            runtime = target_runtime
            view = self.controller.views.get(runtime) if runtime is not None else None
            if runtime is not None and view is not None:
                notice = view.state.approval
                if notice is not None and notice.submitted is None:
                    decision = {"approve": "allow", "refuse": "deny", "always": "always"}[action]
                    self.controller.spawn(
                        self.controller.answer_approval(runtime, decision, notice.id)
                    )
            return
        if action == "command_palette":
            self.toggle_palette()
            return
        if action == "new_session":
            self.controller.spawn(self.controller.new_session())
            return
        if action == "new_project":
            self._open_add_project()
            return
        if action == "cancel_turn":
            if self._palette_open:
                self.close_palette()
                return
            if self._dialog_open and self._dialog_kind in (
                "panel",
                "text",
                "menu",
                "add_project",
                "image",
                "file",
                "delete",
            ):
                if self._dialog_kind == "panel":
                    self.close_panel()
                else:
                    self._dismiss_dialog()
                return
            if self.controller.inbox_detail is not None:
                self.controller.close_inbox_detail()
                return
            if workbench is not None and workbench.state.turn_active:
                self.controller.cancel(workbench.runtime)
            return
        if action in ("open_changes", "toggle_inspector"):
            self.controller.focus_changes()
            self._toggle_right()
            return
        if action == "toggle_sidebar":
            self._toggle_sidebar()
            return
        if action == "next_decision":
            self.controller.next_decision()
            return
        if action in ("focus_center", "focus_right", "focus_input"):
            target = {
                "focus_center": "center",
                "focus_right": "right",
                "focus_input": "input",
            }[action]
            self.controller.set_focused_panel(target)
            self.focused_input = target == "input"
            return
        if action == "focus_cycle":
            order = ["center", "right", "input"]
            current = self.controller.focused_panel
            nxt = order[(order.index(current) + 1) % len(order)] if current in order else order[0]
            self.controller.set_focused_panel(nxt)
            self.focused_input = nxt == "input"
            return
        if action == "close_tab":
            self._close_active_tab()
            return
        if action in ("next_tab", "prev_tab"):
            self._cycle_tab(1 if action == "next_tab" else -1)
            return
        if action in ("focus_pane_next", "focus_pane_prev"):
            self._cycle_pane(1 if action == "focus_pane_next" else -1)
            return
        if action == "split_toggle":
            self._toggle_split()
            return
        if workbench is None:
            return
        if action == "open_usage":
            workbench.open_usage()
            return
        if action == "toggle_detail":
            workbench.toggle_detail()
            return
        if action == "open_detail":
            workbench.open_detail()
            return
        if action in ("detail_up", "detail_down"):
            delta = -1 if action == "detail_up" else 1
            workbench.state.select_detail(workbench.state.detail_index + delta)
            self.controller.notify()
            return
        if action == "history_prev":
            if workbench._editor_focused:
                workbench.history_prev()
                self.controller.notify()
            return
        if action == "history_next":
            if workbench._editor_focused:
                workbench.history_next()
                self.controller.notify()
            return
        if action == "paste_image":
            if workbench._editor_focused and (workbench.editor.value or "").strip():
                return
            workbench._paste_image_now()
            return


__all__ = [
    "FletApp",
    "PanelAction",
    "action_button",
    "markdown",
]
