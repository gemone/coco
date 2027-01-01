"""The terminal front: a Textual host rendering projected resource views.

The TUI is a resource consumer. Conversation blocks (user, assistant, thought,
review) still arrive as bus events; every functional surface -- the approval
bar, model/session/profile/command menus, tool and change rows, inbox,
inspector and status segments -- is rendered generically from projected
``ResourceDefinition`` views. Search text, selected rows, form drafts and
scroll position stay here on the front.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import stat
import time
import types
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from coco.agent import attachments, keymap, state, statusbar
from coco.agent.bridge import Bridge
from coco.agent.front_kernel import FrontKernel, KernelView, action_hint
from coco.agent.presentation import MISSING, result_message, result_tone
from coco.agent.tui_render import (
    form_fields,
    list_rows,
    render_status,
    render_view,
)
from coco.agent.tui_theme import (
    DEFAULT_NAME,
    PLAIN_TEXTUAL,
    Theme,
    ThemeError,
    available_names,
    colours_enabled,
    load_custom_themes,
    markdown_renderable,
    resolve_theme,
)
from coco.api.errors import CocoError
from coco.api.front import (
    DefinitionFrame,
    ResourceSnapshotFrame,
)
from coco.api.models import ImagePart, Message
from coco.api.resources import (
    IntentReply,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
)
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme as TextualTheme
from textual.widgets import Input, Static, TextArea

#: How close together two ctrl+c presses exit.
_EXIT_WINDOW = 1.5

#: How long a clipboard read and materialization may take before giving up.
_PASTE_TIMEOUT = 6.0

#: The front's own slash commands, answered without a runtime command.
_FRONT_COMMANDS: tuple[tuple[str, str], ...] = (
    ("export", "save the conversation transcript"),
    ("quit", "leave the session"),
    ("theme", "list or switch the terminal theme"),
)

#: Characters kept in a registered Textual theme name.
_THEME_NAME_SAFE = re.compile(r"[^A-Za-z0-9_-]+")

#: Image extensions recognised in the prompt's attachment hint.
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})


class _Block:
    """One transcript entry: a renderable factory restyled on a theme switch."""

    def __init__(self, make: Callable[[], Any]) -> None:
        self.make = make
        self.renderable = make()

    def refresh(self) -> Any:
        self.renderable = self.make()
        return self.renderable

    def __rich_console__(self, console: Any, options: Any) -> Any:
        yield from console.render(self.renderable, options)


class _PromptArea(TextArea):
    """The prompt editor: yields the approval keys while a bar is pending."""

    def check_consume_key(self, key: str, character: str | None = None) -> bool:
        app = self.app
        if isinstance(app, ChatApp) and app._approval_pending():
            chord = app._approval_chord(key)
            if chord is not None:
                return False
        return super().check_consume_key(key, character)


class _OverlayPanel(Vertical, can_focus=True):
    """The overlay surface: a focusable list or a form of real inputs."""

    def __init__(self, chat: ChatApp) -> None:
        super().__init__(id="overlay")
        self._chat = chat
        self._text = Static("", id="overlay-text")
        self._slots: list[tuple[Static, Input, Mapping[str, Any]]] = []
        self._footer: Static | None = None
        self._form_key: tuple[Any, ...] | None = None
        self._form_view: Any = None
        self.display = False

    def compose(self) -> ComposeResult:
        yield self._text

    def on_key(self, event: events.Key) -> None:
        if self._chat._overlay_key(event):
            event.stop()
            event.prevent_default()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._chat._overlay_submit()

    def build_list(self, renderable: Any) -> None:
        """Show a rendered list overlay; drop any form rows."""
        self._clear_rows()
        self._form_key = None
        self._text.update(renderable)

    def build_form(
        self,
        view: Any,
        *,
        key: tuple[Any, ...],
        values: Mapping[str, str],
        error: str,
        field_error: str,
        theme: Theme,
        keys: Mapping[str, str],
    ) -> None:
        """Show a form overlay with one real input per field."""
        self._clear_rows()
        self._form_key = key
        lines: list[Any] = [Text(str(view.data.get("title", "") or view.title), style=theme.emphasis)]
        body = view.data.get("body")
        if body:
            lines.append(Text(str(body)))
        self._text.update(_join(lines))
        for field in form_fields(view):
            name = str(field.get("name", ""))
            value = values.get(name, str(field.get("default", "") or ""))
            label = str(field.get("label", name))
            invalid = name == field_error or (field.get("required") and not value)
            label_widget = Static(
                Text(f"{label}: ", style=theme.tone("error") if invalid else ""),
                classes="overlay-label",
            )
            widget = Input(
                value=value,
                placeholder=str(field.get("placeholder", "") or ""),
                password=bool(field.get("secret")),
                compact=True,
                classes="overlay-input",
            )
            if invalid:
                widget.add_class("-invalid")
            self._slots.append((label_widget, widget, field))
            self.mount(label_widget, widget)
        submit = view.data.get("submit_action")
        footer: list[Any] = []
        if isinstance(submit, Mapping):
            footer.append(Text(f"[{action_hint(submit, keys)}]", style=theme.tone("accent")))
        if error:
            footer.append(Text(error, style=theme.tone("error")))
        if footer:
            self._footer = Static(_join(footer), classes="overlay-footer")
            self.mount(self._footer)

    def _clear_rows(self) -> None:
        for label_widget, widget, _field in self._slots:
            label_widget.remove()
            widget.remove()
        self._slots = []
        if self._footer is not None:
            self._footer.remove()
            self._footer = None

    def focus_field(self, name: str = "") -> None:
        if self._slots:
            for _label, widget, field in self._slots:
                if not name or str(field.get("name", "")) == name:
                    widget.focus()
                    return
        self.focus()

    def form_values(self) -> dict[str, str]:
        return {
            str(field.get("name", "")): widget.value
            for _label, widget, field in self._slots
        }

    def field_names(self) -> tuple[str, ...]:
        return tuple(str(field.get("name", "")) for _label, _widget, field in self._slots)

    def select_field(self, step: int) -> None:
        """Move focus to the next or previous form input."""
        if not self._slots:
            return
        inputs = [widget for _label, widget, _field in self._slots]
        focused = self.app.focused
        index = next((i for i, widget in enumerate(inputs) if widget is focused), -step)
        inputs[(index + step) % len(inputs)].focus()


class ChatApp(App[None]):
    """The terminal application: transcript, prompt editor and resource surfaces."""

    CSS = """
    #root { height: 100%; background: $surface; }
    #transcript-scroll { height: 1fr; padding: 0 2; }
    #transcript { height: auto; }
    #surfaces { height: auto; padding: 0 2; }
    #overlay { height: auto; }
    .overlay-label { width: auto; height: 1; }
    .overlay-input { height: 1; padding: 0 1; border: none; }
    .overlay-input:focus { border: none; text-style: bold; }
    .overlay-input.-invalid { color: $error; }
    .overlay-footer { height: auto; }
    #completion { height: auto; padding: 0 2; }
    #prompt-hint { height: auto; padding: 0 2; }
    #prompt-row { height: auto; margin: 1 2 0 2; border: round $panel; padding: 0 1; }
    #prompt-row:focus-within { border: round $primary; }
    #prompt-prefix { width: 2; height: 1; color: $accent; }
    #prompt-editor {
        width: 1fr;
        height: auto;
        min-height: 1;
        max-height: 8;
        border: none;
        padding: 0;
        background: transparent;
    }
    #status { height: 1; padding: 0 2; color: $text-muted; }
    """

    BINDINGS: ClassVar[list[BindingType]] = []

    def __init__(
        self,
        bridge: Bridge,
        *,
        commands: Sequence[tuple[str, str]] = (),
        notice: str | None = None,
        history_of: Callable[[], Sequence[str]] | None = None,
        on_history: Callable[[str], None] | None = None,
        status: Sequence[Sequence[str]] = (),
        action_keys: Mapping[str, str] | None = None,
        on_ready: Callable[[], None] | None = None,
        definitions: Sequence[ResourceDefinition] = (),
        resources: Sequence[Resource] = (),
        resource_version: int = 0,
        runtime: str = "local",
        theme: str | None = None,
    ) -> None:
        super().__init__()
        self._bridge = bridge
        self._runtime = runtime
        self._custom_themes, problems = load_custom_themes()
        self._theme_problems = list(problems)
        self._theme_name = theme or DEFAULT_NAME
        try:
            self._theme = self._resolve(self._theme_name)
        except ThemeError as exc:
            self._theme_problems.append(str(exc))
            self._theme_name = DEFAULT_NAME
            self._theme = self._resolve(self._theme_name)
        self._apply_textual_theme()
        if action_keys is None:
            action_keys = {entry.action: entry.keys[0] for entry in keymap.DEFAULTS if entry.keys}
        self._action_keys: dict[str, str] = dict(action_keys)
        self._notice = notice
        self.commands: list[tuple[str, str]] = [*_FRONT_COMMANDS, *commands]
        self._history_of = history_of
        self._on_history = on_history
        self._history: list[str] = []
        self._cursor = 0
        self._draft = ""
        self._exit_armed: float | None = None
        self._on_ready = on_ready
        self._status_left = tuple(status[0]) if status else statusbar.DEFAULTS[0]
        self._status_right = tuple(status[1]) if status else statusbar.DEFAULTS[1]
        self._kernel = FrontKernel()
        self._kernel.apply_definitions(DefinitionFrame(runtime=self._runtime, definitions=tuple(definitions)))
        self._kernel.apply_snapshot(
            ResourceSnapshotFrame(
                runtime=self._runtime,
                resources=tuple(resources),
                resource_version=resource_version,
            )
        )
        #: Local front state: overlay view name/kind, search text, selected row,
        #: form draft values and the last rejected-form error.
        self._overlay: KernelView | None = None
        self._overlay_filter = ""
        self._overlay_selected = 0
        self._overlay_action_index: int | None = None
        self._pending_active_delete: str | None = None
        self._last_active_session = ""
        self._form_values: dict[str, str] = {}
        self._form_error = ""
        self._form_target: tuple[str, str] | None = None
        self._form_action = ""
        self._overlay_row: tuple[str, str] | None = None
        self._form_field_error = ""
        self._form_epoch = 0
        self._form_view: Any = None
        self._overlay_focus_dirty = False
        self._inspector_open = False
        self._inspector_kind: str | None = None
        self._detail_target = 0
        self._overlay_panel: _OverlayPanel | None = None
        self._mounted = False
        self._transcript_blocks: list[_Block] = []
        self._export_entries: list[dict[str, Any]] = []
        self._live_export: dict[str, Any] | None = None
        self._completion_kind: str | None = None
        self._completion_items: tuple[tuple[str, str], ...] = ()
        self._completion_index = 0
        self._live_text = ""
        self._live_block: _Block | None = None
        self._reasoning_entry: dict[str, Any] | None = None
        self._reasoning_entries: list[dict[str, Any]] = []
        # Reasoning entries opened by the current, not yet committed, reply;
        # a restart drops them along with the live block.
        self._attempt_reasoning: list[dict[str, Any]] = []
        self._reasoning_expanded = False
        self._inline_views: dict[str, KernelView] = {}
        self._inline_blocks: dict[str, _Block] = {}

    # -- theme --------------------------------------------------------------

    def _plain_colours(self) -> bool:
        if not colours_enabled():
            return True
        console = getattr(self, "console", None)
        return console is not None and console.color_system is None

    def _resolve(self, name: str) -> Theme:
        return resolve_theme(
            name, custom=self._custom_themes, plain=self._plain_colours()
        )

    def _apply_textual_theme(self) -> None:
        theme = self._theme
        if theme.plain:
            self.theme = PLAIN_TEXTUAL[theme.dark]
            return
        textual_name = "coco-" + _THEME_NAME_SAFE.sub("-", theme.name).strip("-")
        self.register_theme(
            TextualTheme(
                name=textual_name,
                primary=theme.primary,
                accent=theme.accent,
                surface=theme.surface,
                panel=theme.panel,
                dark=theme.dark,
                variables={"text-muted": theme.text_muted},
            )
        )
        self.theme = textual_name

    @property
    def theme_name(self) -> str:
        """The active preference name (a built-in or custom theme name)."""
        return self._theme_name

    @property
    def active_theme(self) -> Theme:
        """The resolved theme every renderer reads."""
        return self._theme

    def set_theme(self, name: str) -> bool:
        """Switch and persist the terminal theme; unknown names keep the current one."""
        try:
            resolved = self._resolve(name)
        except ThemeError as exc:
            self._note(f"({exc})")
            return False
        self._theme_name = name
        self._theme = resolved
        self._apply_textual_theme()
        try:
            state.write_theme(name)
        except (CocoError, OSError) as exc:
            self._note(f"(cannot remember theme: {exc})")
        for entry in self._transcript_blocks:
            entry.refresh()
        self.refresh_surfaces()
        self._repaint_transcript()
        return True

    def _note(self, message: str) -> None:
        if self._mounted:
            self._append_text(message, "warning")
        else:
            self._notice = message

    @classmethod
    def configured(cls, bindings: Sequence[BindingType]) -> type[ChatApp]:
        """A ChatApp subclass whose binding list replaces the default one."""
        return types.new_class(
            cls.__name__,
            (cls,),
            {"inherit_bindings": False},
            lambda namespace: namespace.update({"BINDINGS": list(bindings)}),
        )

    # -- history ring (preserved front-local state) --------------------------

    def _ring(self) -> list[str]:
        if self._history_of is None:
            return self._history
        fresh = list(self._history_of())
        cursor = len(fresh) if fresh != self._history else min(self._cursor, len(fresh))
        self._history = fresh
        self._cursor = cursor
        return self._history

    def _remember(self, line: str) -> None:
        ring = self._ring()
        if line and (not ring or line != ring[-1]):
            ring.append(line)
            if self._on_history is not None:
                with contextlib.suppress(Exception):
                    self._on_history(line)
        self._cursor = len(ring)
        self._draft = ""

    # -- composition and lifecycle ------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="root"):
            yield VerticalScroll(Static("", id="transcript"), id="transcript-scroll")
            yield Static("", id="surfaces")
            self._overlay_panel = _OverlayPanel(self)
            yield self._overlay_panel
            yield Static("", id="completion")
            yield Static("", id="prompt-hint")
            with Horizontal(id="prompt-row"):
                yield Static(chr(0x276F), id="prompt-prefix")
                yield _PromptArea(id="prompt-editor")
            yield Static("", id="status")

    async def on_mount(self) -> None:
        self._mounted = True
        if self._notice:
            self._append_text(self._notice, "warning")
        for problem in self._theme_problems:
            self._append_text(problem, "warning")
        self.refresh_surfaces()
        if self._overlay is None:
            self.set_focus(self.query_one("#prompt-editor", TextArea))
        else:
            self._overlay_focus_dirty = True
            self._sync_overlay_panel()
        self._refresh_completion()
        self._refresh_prompt_hints()
        if self._on_ready is not None:
            self._on_ready()

    def _append_text(self, text: str, tone: str = "neutral") -> None:
        """Append a styled text block; the style follows the active theme."""
        self._append_block(
            _Block(
                lambda text=text, tone=tone: Text(text, style=self._theme.tone(tone))
            )
        )

    def _append_block(self, block: _Block) -> None:
        if not self._mounted:
            return
        transcript = self.query_one("#transcript", Static)
        self._transcript_blocks.append(block)
        transcript.update(block if len(self._transcript_blocks) == 1 else _join(self._transcript_blocks))
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        with contextlib.suppress(Exception):
            scroll.scroll_end(animate=False)

    # -- resource kernel wiring ---------------------------------------------

    @property
    def kernel(self) -> FrontKernel:
        return self._kernel

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "prompt-editor":
            self._refresh_completion()
            self._refresh_prompt_hints()

    def on_resource_event(self, event: ResourceEvent) -> None:
        """Apply one committed delta on the app thread and repaint."""
        self._kernel.apply_resource_event(self._runtime, event)
        self.refresh_surfaces()

    def load_resources(
        self, resources: Sequence[Resource], resource_version: int
    ) -> None:
        """Replace the resource snapshot after the watch cursor expired."""
        self._kernel.apply_snapshot(
            ResourceSnapshotFrame(
                runtime=self._runtime,
                resources=tuple(resources),
                resource_version=resource_version,
            )
        )
        self.refresh_surfaces()

    def show_intent_reply(self, request_id: str, reply: IntentReply, intent: ResourceIntent) -> None:
        """Handle one intent reply on the app thread.

        A refusal re-renders the form in place with the error and the draft
        values; a structured domain result is presented by the UI here.
        """
        del request_id
        if not reply.ok:
            if (
                intent.op == "action"
                and intent.action == "delete"
                and intent.name == self._pending_active_delete
            ):
                self._pending_active_delete = None
            self._form_error = reply.error or "the action was refused"
            self._form_field_error = self._reply_field_error(reply, self._form_error)
            self._form_epoch += 1
            self._overlay_focus_dirty = True
            self._render_overlay()
            self._append_text(self._form_error, "error")
            return
        self._form_error = ""
        self._form_field_error = ""
        self._form_values = {}
        message = result_message(reply.result)
        tone = result_tone(reply.result)
        deleted_active = self._pending_active_delete is not None and (
            intent.op == "action"
            and intent.action == "delete"
            and intent.name == self._pending_active_delete
        )
        if deleted_active:
            self._pending_active_delete = None
        if message:
            self._append_text(message, tone)
        if self._overlay is not None and self._overlay.view.component == "form":
            self.close_surface()
        self.refresh_surfaces()
        if deleted_active and not self._bridge.closed():
            self._bridge.send("/new")

    def _active_session_id(self) -> str:
        """The session this TUI is attached to, from projected state."""
        context = self._kernel.context(self._runtime)
        if context.session:
            return context.session
        for item in self._kernel.views(runtime=self._runtime, surface="overlay"):
            if not _kind_matches(item.kind, "Session") or item.view.view != "list":
                continue
            for row in list_rows(item.view):
                if row.current:
                    return row.name
        for resource in self._kernel.resources(self._runtime):
            definition = self._kernel.definition(self._runtime, resource.kind)
            kind = definition.kind if definition is not None else resource.kind
            if kind in ("Turn", "SessionUsage") and resource.metadata.namespace:
                return resource.metadata.namespace
        return self._last_active_session

    def _kind_is_session(self, kind: str) -> bool:
        definition = self._kernel.definition(self._runtime, kind)
        if definition is not None:
            return definition.kind == "Session"
        return _kind_matches(kind, "Session")

    def _reply_field_error(self, reply: IntentReply, message: str) -> str:
        """The form field a rejected reply points at, when it names one."""
        fields: set[str] = set()
        if self._overlay is not None and self._overlay.view.component == "form":
            fields = {str(field.get("name", "")) for field in form_fields(self._overlay.view)}
        raw = str(getattr(reply, "error_field", "") or "")
        for prefix in ("args.", "spec.", "status."):
            if raw.startswith(prefix):
                raw = raw[len(prefix):]
                break
        if raw in fields:
            return raw
        head = message.split(":", 1)[0].strip() if ":" in message else ""
        return head if head in fields else ""

    def close_surface(self) -> None:
        self._overlay = None
        self._form_error = ""
        self._form_field_error = ""
        self._form_values = {}
        self._form_epoch += 1
        self._overlay_focus_dirty = True
        self._render_overlay()

    def action_close_commands(self) -> None:
        """Escape closes the open overlay or form, else the completion popup."""
        if self._overlay is not None:
            self.close_surface()
            return
        if self._completion_kind is not None:
            self._clear_completion()

    def action_open_detail(self) -> None:
        """ctrl+o toggles the inspector detail surfaces."""
        self._inspector_open = not self._inspector_open
        items = self._inspector_items()
        if items:
            index = max(0, min(self._detail_target, len(items) - 1))
            self._detail_target = index
            self._inspector_kind = items[index].kind
        else:
            self._detail_target = 0
            self._inspector_kind = None
        self.refresh_surfaces()

    def action_toggle_detail(self) -> None:
        """ctrl+t expands or collapses every thinking block in the transcript."""
        self._reasoning_expanded = not self._reasoning_expanded
        for entry in self._reasoning_entries:
            old = entry.get("block")
            if old is None:
                continue
            replacement = _Block(partial(self._reasoning_renderable, str(entry.get("text", ""))))
            entry["block"] = replacement
            self._replace_block(old, replacement)

    # -- generic surface rendering ------------------------------------------

    def _sync_inline_views(self) -> bool:
        """Flow ``inline`` resource rows into the transcript in arrival order.

        Tool calls, changes and notices are events in the conversation, not
        pinned bottom panels: a new resource appends one transcript block,
        status updates replace that block in place, and deletion (or a failed
        ``when`` condition) removes it.
        """
        current_items = self._kernel.views(runtime=self._runtime, surface="inline")
        current: dict[str, KernelView] = {}
        for item in current_items:
            view = item.view
            key = f"{item.runtime}|{view.kind}|{view.namespace}|{view.name}|{view.view}"
            current[key] = item
        changed = False
        for key in list(self._inline_blocks):
            if key in current:
                continue
            block = self._inline_blocks.pop(key)
            self._inline_views.pop(key, None)
            for index in range(len(self._transcript_blocks) - 1, -1, -1):
                if self._transcript_blocks[index] is block:
                    del self._transcript_blocks[index]
                    break
            changed = True
        for key, item in current.items():
            previous = self._inline_views.get(key)
            if previous is not None and previous.view == item.view:
                continue
            view = item.view
            block = _Block(
                lambda view=view: render_view(
                    view, keys=self._action_keys, theme=self._theme
                )
            )
            self._inline_views[key] = item
            if previous is None:
                self._inline_blocks[key] = block
                self._transcript_blocks.append(block)
            else:
                old = self._inline_blocks.get(key)
                self._inline_blocks[key] = block
                for index in range(len(self._transcript_blocks) - 1, -1, -1):
                    if self._transcript_blocks[index] is old:
                        self._transcript_blocks[index] = block
                        break
            changed = True
        return changed

    def refresh_surfaces(self) -> None:
        """Repaint the generic surfaces and the mounted overlay.

        Inline events (tools, changes, notices) live in the transcript flow;
        the surfaces carry only docked actions, toasts and the inbox. The
        inspector is a detail pane toggled with ``ctrl+o``, never permanent.
        """
        if not self._mounted:
            return
        active = self._active_session_id()
        if active:
            self._last_active_session = active
        transcript_changed = self._sync_inline_views()
        surfaces = self.query_one("#surfaces", Static)
        blocks: list[Any] = []
        keys = self._action_keys
        if self._inspector_open:
            blocks.append(self._render_inspector_pane())
        for surface in ("bar", "toast", "inbox"):
            blocks.extend(
                render_view(item.view, keys=keys, theme=self._theme)
                for item in self._kernel.views(runtime=self._runtime, surface=surface)
            )
        separated: list[Any] = []
        for block in blocks:
            if separated:
                separated.append(Text(""))
            separated.append(block)
        surfaces.update(_join(separated) if separated else Text(""))
        self._sync_overlay_panel()
        self._paint_status()
        if transcript_changed:
            self._repaint_transcript()

    def _status_views(self) -> tuple[KernelView, ...]:
        """Project status views, one per label, current model/profile first.

        A per-resource status view group (every model's label, for example)
        keeps the view whose resource name matches the projection context;
        other groups fall back to their last view. A ``Model`` group has no
        fallback: an unselected configured model is not reported as active.

        Within one resource, later views of the same label win: the ``Turn``
        retry and failure views share the ``state`` label with its base view
        and override it.
        """
        raw = self._kernel.views(runtime=self._runtime, surface="status")
        context = self._kernel.context(self._runtime)
        preferred = {name for name in (context.model, context.profile) if name}
        groups: dict[tuple[str, str], dict[tuple[str, str], KernelView]] = {}
        order: list[tuple[str, str]] = []
        for item in raw:
            label = _status_label(item)
            key = (item.kind, label)
            if key not in groups:
                groups[key] = {}
                order.append(key)
            groups[key][(item.namespace, item.name)] = item
        selected: list[KernelView] = []
        for key in order:
            group = list(groups[key].values())
            is_model = _kind_matches(group[0].kind, "Model")
            if len(group) == 1 and not is_model:
                selected.append(group[0])
                continue
            matched = [item for item in group if item.name in preferred]
            if matched:
                selected.append(matched[0])
            elif not is_model:
                selected.append(group[-1])
        return tuple(selected)

    def _ordered_status(self) -> tuple[KernelView, ...]:
        """Order projected status views by the status.yaml layout, then extras."""
        views = self._status_views()
        by_label: dict[str, KernelView] = {}
        for item in views:
            by_label.setdefault(_status_label(item), item)
        chosen: list[KernelView] = []
        seen: set[str] = set()
        for label in (*self._status_left, *self._status_right):
            item = by_label.get(label)
            if item is not None and label not in seen:
                seen.add(label)
                chosen.append(item)
        extras = [item for item in views if _status_label(item) not in seen]
        extras.sort(key=lambda item: (_status_order(item), item.kind, item.name))
        chosen.extend(extras)
        return tuple(chosen)

    def _paint_status(self) -> None:
        if not self._mounted:
            return
        line = Text()
        for item in self._ordered_status():
            rendered = render_status(item.view, theme=self._theme)
            if not rendered.plain.strip():
                continue
            if line.plain:
                line.append("  ", style=self._theme.tone("muted"))
            line.append_text(rendered)
        self.query_one("#status", Static).update(line)

    def _sync_overlay_panel(self) -> None:
        """Update the mounted focusable overlay; hide it when closed."""
        panel = self._overlay_panel
        if panel is None:
            return
        if self._overlay is None:
            panel.display = False
            panel.build_list(Text(""))
            self._refresh_completion()
            if self._overlay_focus_dirty:
                self._overlay_focus_dirty = False
                self._focus_prompt()
            return
        panel.display = True
        view = self._overlay.view
        if view.component == "form":
            key = (
                self._form_epoch,
                tuple(sorted(self._form_values.items())),
                self._form_error,
                self._form_field_error,
            )
            if panel._form_key != key or panel._form_view is not view:
                panel.build_form(
                    view,
                    key=key,
                    values=self._form_values,
                    error=self._form_error,
                    field_error=self._form_field_error,
                    theme=self._theme,
                    keys=self._action_keys,
                )
                panel._form_view = view
                self._overlay_focus_dirty = True
            if self._overlay_focus_dirty:
                self._overlay_focus_dirty = False
                panel.focus_field(self._form_field_error)
        else:
            panel.build_list(
                render_view(
                    view,
                    keys=self._action_keys,
                    search=self._overlay_filter,
                    selected=self._overlay_selected,
                    actions=self.overlay_actions(),
                    selected_action=self._overlay_action_index,
                    theme=self._theme,
                )
            )
            if self._overlay_focus_dirty:
                self._overlay_focus_dirty = False
                panel.focus()

    def _focus_prompt(self) -> None:
        if self._mounted:
            self.set_focus(self.query_one("#prompt-editor", TextArea))

    def _render_overlay(self) -> None:
        self.refresh_surfaces()

    def open_kind_surface(self, name: str, *, view: str | None = None) -> KernelView | None:
        """Open the first overlay view of the named functional kind."""
        candidates = [
            item
            for item in self._kernel.views(runtime=self._runtime, surface="overlay")
            if _kind_matches(item.view.kind, name)
        ]
        if not candidates:
            self.show_notice(f"(no {name} view in this definition set)")
            return None
        chosen = candidates[0]
        if view is not None:
            for item in candidates:
                if item.view.view == view:
                    chosen = item
                    break
        self._overlay = chosen
        self._overlay_filter = ""
        self._overlay_selected = 0
        self._overlay_action_index = None
        self._form_error = ""
        self._form_field_error = ""
        self._form_values = {}
        self._form_target = None
        self._form_action = ""
        self._form_view = None
        self._overlay_focus_dirty = True
        self._render_overlay()
        return chosen

    # -- local overlay interaction ------------------------------------------

    def set_overlay_filter(self, text: str) -> None:
        self._overlay_filter = text
        self._overlay_selected = 0
        self._overlay_action_index = None
        self._render_overlay()

    def overlay_rows(self) -> tuple[Any, ...]:
        if self._overlay is None or self._overlay.view.component != "list":
            return ()
        return list_rows(self._overlay.view, self._overlay_filter)

    def select_overlay_row(self, index: int) -> None:
        if self._overlay is None:
            return
        rows = self.overlay_rows()
        if not rows:
            return
        self._overlay_selected = max(0, min(index, len(rows) - 1))
        self._overlay_action_index = None
        self._render_overlay()

    def overlay_actions(self) -> tuple[Mapping[str, Any], ...]:
        """The selected row's actions followed by the kind-level actions."""
        if self._overlay is None or self._overlay.view.component != "list":
            return ()
        data = self._overlay.view.data
        rows = self.overlay_rows()
        selected = self._overlay_selected
        row = rows[selected] if 0 <= selected < len(rows) else None
        entries: list[Mapping[str, Any]] = []
        if row is not None:
            raw_row = data.get("row_actions")
            if isinstance(raw_row, Sequence) and not isinstance(
                raw_row, (str, bytes)
            ):
                row_actions = tuple(
                    action for action in raw_row if isinstance(action, Mapping)
                )
            else:
                single = data.get("row_action")
                row_actions = (single,) if isinstance(single, Mapping) else ()
            entries.extend(row_actions)
        raw_kind = data.get("kind_actions") or data.get("actions") or ()
        if isinstance(raw_kind, Sequence) and not isinstance(raw_kind, (str, bytes)):
            entries.extend(
                action for action in raw_kind if isinstance(action, Mapping)
            )
        return tuple(entries)

    def _cycle_overlay_action(self, step: int = 1) -> None:
        entries = self.overlay_actions()
        if not entries:
            return
        if self._overlay_action_index is None:
            self._overlay_action_index = 0 if step > 0 else len(entries) - 1
        else:
            next_index = self._overlay_action_index + step
            if 0 <= next_index < len(entries):
                self._overlay_action_index = next_index
            else:
                self._overlay_action_index = None
        self._render_overlay()

    def _activate_overlay_action(self, entry: Mapping[str, Any]) -> bool:
        if self._overlay is None:
            return False
        view = self._overlay.view
        action_name = str(entry.get("name", ""))
        if not action_name:
            return False
        rows = self.overlay_rows()
        row = (
            rows[self._overlay_selected]
            if 0 <= self._overlay_selected < len(rows)
            else None
        )
        if entry.get("kind_level", True) or row is None:
            namespace, name = "", ""
        else:
            namespace, name = row.namespace, row.name
        return self.open_action_form(
            kind=view.kind,
            action=action_name,
            namespace=namespace,
            name=name,
        )

    def activate_overlay_row(self, index: int | None = None) -> bool:
        """Activate a list row's action: a form for inputs, else an intent."""
        if self._overlay is None:
            return False
        view = self._overlay.view
        if index is None and self._overlay_action_index is not None:
            entries = self.overlay_actions()
            if entries:
                return self._activate_overlay_action(
                    entries[min(self._overlay_action_index, len(entries) - 1)]
                )
        rows = self.overlay_rows()
        if index is None:
            index = self._overlay_selected
        if not rows or index < 0 or index >= len(rows):
            return False
        row = rows[index]
        action = view.data.get("row_action")
        if not isinstance(action, Mapping):
            return False
        action_name = str(action.get("name", ""))
        return self.open_action_form(
            kind=view.kind,
            action=action_name,
            namespace=row.namespace,
            name=row.name,
        )

    def open_action_form(
        self,
        *,
        kind: str,
        action: str,
        namespace: str,
        name: str,
    ) -> bool:
        """Open a generic form for an action's input schema, or submit it."""
        spec = self._kernel.action_spec(self._runtime, kind, action)
        if spec is None:
            return False
        inputs = spec.get("input") or ()
        if not inputs:
            return self.submit_action(
                kind=kind,
                action=action,
                namespace=namespace,
                name=name,
            )
        form = self._kernel.action_form(self._runtime, kind, action, namespace=namespace, name=name)
        if form is None:
            return False
        self._overlay = form
        self._form_target = (namespace, name)
        self._form_action = action
        self._form_error = ""
        self._form_field_error = ""
        self._form_values = {}
        self._form_view = None
        self._overlay_focus_dirty = True
        self._render_overlay()
        return True

    def activate_kind_action(self, action: str) -> bool:
        """Open or submit a kind-level action from the current overlay kind."""
        if self._overlay is None:
            return False
        return self.open_action_form(kind=self._overlay.kind, action=action, namespace="", name="")

    def submit_action(
        self,
        *,
        kind: str,
        action: str,
        namespace: str = "",
        name: str = "",
        args: Mapping[str, Any] | None = None,
    ) -> bool:
        """Send one action as a ``ResourceIntent`` through the front channel."""
        if (
            action == "delete"
            and name
            and name == self._active_session_id()
            and self._kind_is_session(kind)
        ):
            self._pending_active_delete = name
        intent = self._kernel.intent_for(
            runtime=self._runtime,
            kind=kind,
            action=action,
            namespace=namespace,
            name=name,
            args=args,
        )
        self._bridge.resource_intent(intent)
        return True

    # -- overlay keyboard routing -------------------------------------------

    def _overlay_key(self, event: events.Key) -> bool:
        """Handle one key while an overlay holds the focus.

        Escape closes the overlay; a list consumes Up/Down, printable filter
        text and Enter; a form leaves its inputs to Textual except for field
        traversal.
        """
        if self._overlay is None:
            return False
        component = self._overlay.view.component
        key = event.key
        if key in ("escape", "esc"):
            self.close_surface()
            return True
        if component == "list":
            if key in ("down", "up"):
                self._move_overlay_selection(1 if key == "down" else -1)
                return True
            if key in ("shift+tab", "backtab"):
                self._cycle_overlay_action(-1)
                return True
            if key in ("enter", "return"):
                self.activate_overlay_row()
                return True
            if key in ("backspace", "delete"):
                if self._overlay_filter:
                    self.set_overlay_filter(self._overlay_filter[:-1])
                return True
            character = event.character
            if character and character.isprintable() and not event.control:
                self.set_overlay_filter(self._overlay_filter + character)
                return True
            return False
        if component == "form":
            if key == "tab":
                if self._overlay_panel is not None:
                    self._overlay_panel.select_field(1)
                return True
            if key in ("shift+tab", "backtab"):
                if self._overlay_panel is not None:
                    self._overlay_panel.select_field(-1)
                return True
        return False

    def _move_overlay_selection(self, step: int) -> None:
        rows = self.overlay_rows()
        if not rows:
            return
        index = (self._overlay_selected + step) % len(rows)
        self._overlay_selected = index
        self._render_overlay()

    def _overlay_submit(self) -> None:
        """Enter on a form: submit the current inputs, keeping the draft."""
        if self._overlay is None or self._overlay.view.component != "form":
            return
        panel = self._overlay_panel
        values = panel.form_values() if panel is not None else dict(self._form_values)
        # A cleared required field is reported before the intent is sent.
        for field in form_fields(self._overlay.view):
            name = str(field.get("name", ""))
            if field.get("required") and not values.get(name, "").strip():
                self._form_error = f"{name}: required"
                self._form_field_error = name
                self._form_values = values
                self._form_epoch += 1
                self._render_overlay()
                return
        self._form_error = ""
        self._form_field_error = ""
        self._form_epoch += 1
        self.submit_action_args(values)

    # -- approval keys -------------------------------------------------------

    def _approval_pending(self) -> bool:
        """Whether a bar surface currently has an approval action."""
        return any(
            isinstance(item.data.get("actions"), Sequence)
            and bool(item.data.get("actions"))
            for item in self._kernel.views(runtime=self._runtime, surface="bar")
        )

    def _approval_chord(self, key: str) -> str | None:
        """The approval action an editor key would trigger, or None."""
        if self._overlay is not None or not self._approval_pending():
            return None
        for action in ("approve", "refuse", "refuse_note", "always"):
            if self._action_keys.get(action) == key:
                return action
        return None

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Gate key actions that only apply while their surface owns the floor."""
        overlay_open = self._overlay is not None
        component = self._overlay.view.component if self._overlay is not None else ""
        if action in ("approve", "refuse", "refuse_note", "always"):
            return self._approval_pending() and not overlay_open
        completion = self._completion_active()
        if action in ("command_up", "command_down"):
            return (overlay_open and component == "list") or completion
        if action == "close_commands":
            return overlay_open or completion
        if action == "swallow_tab":
            return not (overlay_open and component == "form")
        if action in ("submit_prompt", "prompt_newline", "paste_image"):
            return not overlay_open
        if action in ("open_detail", "open_usage"):
            return not overlay_open
        if action == "open_changes":
            return not overlay_open
        if action in ("history_prev", "history_next"):
            return not overlay_open
        if action in ("detail_up", "detail_down", "toggle_detail"):
            return not overlay_open
        if action == "stop_task":
            return not overlay_open
        if action == "cancel_turn":
            return not overlay_open
        return True

    # -- keymap actions ------------------------------------------------------

    def action_command_down(self) -> None:
        """down: highlight the next overlay row or completion item."""
        if self._completion_active():
            self._move_completion(1)
            return
        self._move_overlay_selection(1)

    def action_command_up(self) -> None:
        """up: highlight the previous overlay row or completion item."""
        if self._completion_active():
            self._move_completion(-1)
            return
        self._move_overlay_selection(-1)

    def action_swallow_tab(self) -> None:
        """tab: select the next overlay action or accept the completion."""
        if self._overlay is not None:
            if self._overlay.view.component == "list":
                self._cycle_overlay_action()
            return
        if self._completion_active():
            self._accept_completion()

    def action_detail_up(self) -> None:
        """alt+up: point the inspector at the previous detail item."""
        self._move_inspector(-1)

    def action_detail_down(self) -> None:
        """alt+down: point the inspector at the next detail item."""
        self._move_inspector(1)

    def action_stop_task(self) -> None:
        """ctrl+x: stop the selected running task, or the first running task."""
        target: KernelView | None = None
        if self._inspector_open:
            items = self._inspector_items()
            if items:
                candidate = items[max(0, min(self._detail_target, len(items) - 1))]
                if _kind_matches(candidate.kind, "Task"):
                    resource = self._kernel.resource(
                        self._runtime,
                        candidate.kind,
                        candidate.namespace,
                        candidate.name,
                    )
                    if resource is None or resource.status.get("state") == "running":
                        target = candidate
        if target is None:
            for item in self._kernel.views(runtime=self._runtime, surface="inbox"):
                if not _kind_matches(item.kind, "Task"):
                    continue
                if str(item.data.get("summary", "")) != "running":
                    continue
                if any(
                    isinstance(action, Mapping) and action.get("name") == "stop"
                    for action in item.data.get("actions", ())
                ):
                    target = item
                    break
        if target is None:
            self.show_notice("(no running tasks)")
            return
        self.submit_action(
            kind=target.kind,
            action="stop",
            namespace=target.namespace,
            name=target.name,
        )

    def _inspector_items(self) -> tuple[KernelView, ...]:
        return tuple(
            item
            for item in self._kernel.views(runtime=self._runtime, surface="inspector")
        )

    def _clamp_inspector(self) -> None:
        items = self._inspector_items()
        if not items:
            self._detail_target = 0
            self._inspector_kind = None
            return
        self._detail_target = max(0, min(self._detail_target, len(items) - 1))
        self._inspector_kind = items[self._detail_target].kind

    def _render_inspector_pane(self) -> Any:
        """The inspector's item list with the selected item's detail below."""
        items = self._inspector_items()
        if not items:
            return Text("(no inspector detail)", style=self._theme.tone("muted"))
        self._clamp_inspector()
        lines: list[Any] = []
        for index, item in enumerate(items):
            view = item.view
            title = str(view.data.get("title", "") or view.title or view.kind)
            marker = "> " if index == self._detail_target else "  "
            style = (
                self._theme.with_attrs("accent", "bold")
                if index == self._detail_target
                else self._theme.tone("muted")
            )
            lines.append(
                Text(f"{marker}{title}  {view.kind.rsplit('/', 1)[-1]}", style=style)
            )
        lines.append(Text(""))
        lines.append(
            render_view(
                items[self._detail_target].view,
                keys=self._action_keys,
                theme=self._theme,
            )
        )
        return _join(lines)

    def _move_inspector(self, step: int) -> None:
        items = self._inspector_items()
        if not items:
            self._detail_target = 0
            self._inspector_kind = None
            return
        if not self._inspector_open:
            self._inspector_open = True
        self._detail_target = (self._detail_target + step) % len(items)
        self._inspector_kind = items[self._detail_target].kind
        self.refresh_surfaces()

    def action_prompt_newline(self) -> None:
        """shift+enter / ctrl+j / alt+enter: insert a newline in the prompt."""
        if not self._mounted or self._overlay is not None:
            return
        editor = self.query_one("#prompt-editor", TextArea)
        if self.focused is editor:
            editor.insert("\n")
            self._refresh_completion()
            self._refresh_prompt_hints()

    async def action_paste_image(self) -> None:
        """alt+v: attach the clipboard image to the prompt as an @path."""
        if self._overlay is not None:
            return
        try:
            image = await asyncio.wait_for(
                asyncio.to_thread(attachments.clipboard_image, _PASTE_TIMEOUT),
                timeout=_PASTE_TIMEOUT,
            )
            path = await asyncio.to_thread(attachments.materialize, image)
        except (attachments.AttachmentError, TimeoutError, OSError) as exc:
            self.show_notice(f"({exc})")
            return
        if self._overlay is not None:
            return
        editor = self.query_one("#prompt-editor", TextArea)
        token = f"@{path}"
        if any(char.isspace() for char in str(path)):
            token = f'@"{path}"'
        editor.insert(f"{token} ", maintain_selection_offset=False)
        self._refresh_completion()
        self._refresh_prompt_hints()
        self.show_notice(f"attached {token}")
        self._focus_prompt()

    def action_open_usage(self) -> None:
        """ctrl+u: open the usage records overlay, or the usage inspector."""
        if self._overlay is not None:
            return
        records = [
            item
            for item in self._kernel.views(runtime=self._runtime, surface="overlay")
            if _kind_matches(item.kind, "UsageRecord")
        ]
        rows = (
            list_rows(records[0].view) if records and records[0].view.component == "list" else ()
        )
        if records and rows:
            self.open_kind_surface("UsageRecord")
            return
        if self._select_inspector_kind("SessionUsage"):
            return
        if records:
            self.open_kind_surface("UsageRecord")
            return
        self.show_notice("(no usage records)")

    def _select_inspector_kind(self, hint: str) -> bool:
        """Open the inspector on the first item of the named kind."""
        items = self._inspector_items()
        for index, item in enumerate(items):
            if _kind_matches(item.kind, hint):
                if self._overlay is not None:
                    self.close_surface()
                self._inspector_open = True
                self._detail_target = index
                self._inspector_kind = item.kind
                self.refresh_surfaces()
                return True
        return False

    def open_changes_surface(self) -> bool:
        """Open the change review on the first ``Change`` inspector item."""
        if self._select_inspector_kind("Change"):
            return True
        self.show_notice("(no changes to review)")
        return False

    def action_open_changes(self) -> None:
        """ctrl+g: open the change review, or hide it when already showing."""
        if self._overlay is not None:
            return
        if self._inspector_open and self._inspector_kind is not None and _kind_matches(
            self._inspector_kind, "Change"
        ):
            self._inspector_open = False
            self._inspector_kind = None
            self.refresh_surfaces()
            return
        self.open_changes_surface()

    def submit_action_args(self, args: Mapping[str, str]) -> bool:
        """Submit the open action form, keeping draft values for re-render."""
        if self._overlay is None or self._form_target is None:
            return False
        kind = self._overlay.kind
        namespace, name = self._form_target
        self._form_values = dict(args)
        if (
            self._form_action == "delete"
            and name
            and name == self._active_session_id()
            and self._kind_is_session(kind)
        ):
            self._pending_active_delete = name
        intent = self._kernel.intent_for(
            runtime=self._runtime,
            kind=kind,
            action=self._form_action,
            namespace=namespace,
            name=name,
            args=args,
        )
        self._bridge.resource_intent(intent)
        return True

    # -- conversation events (existing channel) -----------------------------

    def _record(self, role: str, text: str = "", **extra: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {"role": role, "text": text, **extra}
        self._export_entries.append(entry)
        return entry

    def show_user(self, text: str, images: Sequence[ImagePart] = ()) -> None:
        suffix = f" [{len(images)} image]" if images else ""
        line = chr(0x276F) + " " + text + suffix
        self._append_text(line, "accent")
        self._record(
            "user", text, images=tuple(image.name or "image" for image in images)
        )

    def show_assistant(self, text: str) -> None:
        if not text:
            self._append_block(_Block(Text))
            return
        self._append_block(_Block(lambda text=text: markdown_renderable(text, self._theme)))
        self._record("assistant", text)

    def _live_markdown(self) -> Any:
        return markdown_renderable(self._live_text, self._theme)

    def _reasoning_renderable(self, text: str) -> Text:
        style = self._theme.with_attrs("muted", "italic")
        if self._reasoning_expanded:
            return Text(text, style=style)
        return Text(f"thinking · {len(text)} chars", style=style)

    def show_reasoning(self, text: str) -> None:
        """Append one reasoning fragment to the live (collapsed) block."""
        if self._reasoning_entry is None:
            self._reasoning_entry = {
                "text": "",
                "block": None,
                "export": self._record("reasoning"),
            }
            self._reasoning_entries.append(self._reasoning_entry)
            self._attempt_reasoning.append(self._reasoning_entry)
        entry = self._reasoning_entry
        entry["text"] = str(entry["text"]) + text
        export = entry.get("export")
        if isinstance(export, dict):
            export["text"] = entry["text"]
        replacement = _Block(
            partial(self._reasoning_renderable, str(entry["text"]))
        )
        old = entry.get("block")
        entry["block"] = replacement
        if old is None:
            self._transcript_blocks.append(replacement)
            self._repaint_transcript()
            return
        self._replace_block(old, replacement)

    def show_delta(self, text: str) -> None:
        """Append one streamed body fragment to the live reply block."""
        # Body text closes the live thinking block; reasoning that resumes
        # after it starts a fresh block.
        self._reasoning_entry = None
        self._live_text += text
        if self._live_export is None:
            self._live_export = self._record("assistant")
        self._live_export["text"] = self._live_text
        if self._live_block is None:
            self._live_block = _Block(self._live_markdown)
            self._transcript_blocks.append(self._live_block)
            self._repaint_transcript()
            return
        replacement = _Block(self._live_markdown)
        self._replace_block(self._live_block, replacement)
        self._live_block = replacement

    def _replace_block(self, old: Any, new: Any) -> None:
        for index in range(len(self._transcript_blocks) - 1, -1, -1):
            if self._transcript_blocks[index] is old:
                self._transcript_blocks[index] = new
                break
        self._repaint_transcript()

    def _repaint_transcript(self) -> None:
        if not self._mounted:
            return
        transcript = self.query_one("#transcript", Static)
        transcript.update(_join(self._transcript_blocks) if self._transcript_blocks else Text(""))
        scroll = self.query_one("#transcript-scroll", VerticalScroll)
        with contextlib.suppress(Exception):
            scroll.scroll_end(animate=False)

    def finish_assistant(self, reply: str) -> None:
        self._reasoning_entry = None
        self._attempt_reasoning = []
        live_export = self._live_export
        self._live_export = None
        if live_export is not None:
            if reply:
                live_export["text"] = reply
            elif not str(live_export.get("text", "")).strip():
                with contextlib.suppress(ValueError):
                    self._export_entries.remove(live_export)
            else:
                live_export["text"] = ""
        if self._live_block is not None:
            if reply:
                self._live_text = reply
                previous, self._live_block = (
                    self._live_block,
                    _Block(lambda reply=reply: markdown_renderable(reply, self._theme)),
                )
                # A notice or inline row can land between the last delta and
                # the finish event, so the live block may no longer be the
                # last entry; replace it by identity like the other sites.
                self._replace_block(previous, self._live_block)
            else:
                for index in range(len(self._transcript_blocks) - 1, -1, -1):
                    if self._transcript_blocks[index] is self._live_block:
                        del self._transcript_blocks[index]
                        break
                self._repaint_transcript()
            self._live_block = None
            self._live_text = ""
            return
        if reply:
            if live_export is None:
                self._record("assistant", reply)
            self._append_block(_Block(lambda reply=reply: markdown_renderable(reply, self._theme)))

    def restart_assistant(self) -> None:
        """Drop the live reply state when an attempt is restarted.

        A discarded attempt's deltas opened the live block (or its thinking);
        the next call replaces them, so the rejected text never merges into
        the committed reply. ``RETRY`` also marks rate-limit waits and
        call-timeout retries, where the live state is empty or partial and
        resetting it is the safe boundary.
        """
        self._reasoning_entry = None
        removed = False
        for entry in self._attempt_reasoning:
            block = entry.get("block")
            if block is not None:
                for index in range(len(self._transcript_blocks) - 1, -1, -1):
                    if self._transcript_blocks[index] is block:
                        del self._transcript_blocks[index]
                        removed = True
                        break
            export = entry.get("export")
            if isinstance(export, dict):
                with contextlib.suppress(ValueError):
                    self._export_entries.remove(export)
            with contextlib.suppress(ValueError):
                self._reasoning_entries.remove(entry)
        self._attempt_reasoning = []
        block, self._live_block = self._live_block, None
        self._live_text = ""
        if self._live_export is not None:
            with contextlib.suppress(ValueError):
                self._export_entries.remove(self._live_export)
            self._live_export = None
        if block is not None:
            for index in range(len(self._transcript_blocks) - 1, -1, -1):
                if self._transcript_blocks[index] is block:
                    del self._transcript_blocks[index]
                    removed = True
                    break
        if removed:
            self._repaint_transcript()

    def show_usage(self, detail: Mapping[str, object]) -> None:
        """Usage is displayed from projected resources; event detail is ignored."""
        del detail

    def show_review(self, text: str) -> None:
        self._append_text(text, "warning")
        self._record("notice", text)

    def show_tool(self, detail: Mapping[str, Any]) -> None:
        del detail

    def tool_started(self, tool: str) -> None:
        del tool

    def tool_finished(self) -> None:
        return None

    def turn_started(self) -> None:
        self.restart_assistant()
        self._paint_status()

    def turn_finished(self) -> None:
        self._paint_status()

    def show_notice(self, text: str) -> None:
        if self._mounted:
            self._append_text(text, "warning")
            self._record("notice", text)
        else:
            self._notice = text

    def show_model(self, selection: str | None) -> None:
        self._kernel.set_model(self._runtime, selection)
        self._paint_status()

    def show_session(self, session: str) -> None:
        self._kernel.set_session(self._runtime, session)
        self._paint_status()

    def set_model_labels(self, labels: Mapping[str, str]) -> None:
        del labels
        self._paint_status()

    def set_review(self, enabled: bool) -> None:
        del enabled
        self._paint_status()

    def load_history(self, messages: Sequence[Message]) -> None:
        if self._mounted:
            transcript = self.query_one("#transcript", Static)
            self._transcript_blocks = []
            transcript.update(Text(""))
        self._export_entries = []
        self._live_export = None
        for message in messages:
            if message.role == "user":
                self.show_user(message.text)
            elif message.role == "assistant" and message.text:
                self.show_assistant(message.text)

    # -- transcript export ---------------------------------------------------

    def transcript_markdown(self) -> str:
        """The recorded transcript as Markdown: user lines quoted, bodies kept."""
        parts: list[str] = []
        for entry in self._export_entries:
            text = str(entry.get("text", ""))
            if entry.get("role") == "user":
                part = f"> {text}" if text else ">"
                images = entry.get("images") or ()
                if images:
                    part += "\n\n" + "\n".join(f"- image: {name}" for name in images)
            else:
                part = text
            if part.strip():
                parts.append(part)
        return "\n\n".join(parts) + "\n"

    def export_transcript(self, argument: str) -> tuple[Path | None, str]:
        """``/export [path]``: write the transcript Markdown and report it.

        The transcript carries operator messages, so the file is created with
        mode 0600 regardless of the umask, and an existing file with wider bits
        is tightened best-effort, without failing the write.
        """
        name = argument.strip().strip("\"'") if argument else ""
        path = (
            Path(name).expanduser()
            if name
            else Path(f"coco-transcript-{time.strftime('%Y%m%d-%H%M%S')}.md")
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_TRUNC
                | getattr(os, "O_BINARY", 0)
            )
            fd = os.open(path, flags, 0o600)
            if stat.S_IMODE(os.fstat(fd).st_mode) & 0o077:
                with contextlib.suppress(OSError):
                    if hasattr(os, "fchmod"):
                        os.fchmod(fd, 0o600)
                    else:
                        path.chmod(0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(self.transcript_markdown())
        except OSError as exc:
            message = f"(export failed: {exc})"
            self.show_notice(message)
            return None, message
        message = f"exported transcript to {path.resolve()}"
        self.show_notice(message)
        return path, message

    # -- completion and prompt hints ----------------------------------------

    def _catalogue(self) -> tuple[tuple[str, str], ...]:
        """Slash commands: projected ``Command`` resources, then front commands."""
        entries: list[tuple[str, str]] = []
        seen: set[str] = set()
        for item in self._kernel.views(runtime=self._runtime, surface="overlay", kind=None):
            definition = self._kernel.definition(self._runtime, item.kind)
            if definition is None or definition.kind != "Command":
                continue
            for row in item.view.data.get("rows", ()):
                spec = row.get("spec") or {}
                name = str(spec.get("name") or row.get("name") or "")
                summary = str(spec.get("summary") or "")
                if name and name not in seen:
                    seen.add(name)
                    entries.append((name, summary))
        for name, summary in self.commands:
            if name not in seen:
                seen.add(name)
                entries.append((name, summary))
        return tuple(entries)

    def _slash_candidates(self, text: str) -> list[tuple[str, str]]:
        if not text.startswith("/") or any(char.isspace() for char in text):
            return []
        prefix = text[1:]
        return [
            (name, summary)
            for name, summary in self._catalogue()
            if name.startswith(prefix)
        ]

    def _mention_prefix(self, text: str) -> str | None:
        if not text or text.lstrip().startswith("/"):
            return None
        start = len(text)
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        token = text[start:]
        if not token.startswith("@"):
            return None
        return token[1:]

    def _project_root(self) -> Path:
        for resource in self._kernel.resources(self._runtime):
            definition = self._kernel.definition(self._runtime, resource.kind)
            if definition is None or definition.kind != "Session":
                continue
            project = resource.status.get("project")
            root = ""
            if isinstance(project, Mapping):
                root = str(project.get("root", "") or "")
            if not root:
                root = str(resource.status.get("cwd", "") or "")
            if root:
                return Path(root).expanduser()
        return Path.cwd()

    def _project_files(self, prefix: str) -> tuple[str, ...]:
        root = self._project_root()
        if not root.is_dir():
            return ()
        normalized = prefix.replace("\\", "/").lower()
        show_hidden = normalized.startswith(".")
        skipped = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache"}
        files: list[str] = []
        for current, dirs, names in os.walk(root):
            dirs[:] = sorted(
                name
                for name in dirs
                if name not in skipped and (show_hidden or not name.startswith("."))
            )
            for name in sorted(names):
                if not show_hidden and name.startswith("."):
                    continue
                path = Path(current) / name
                try:
                    relative = path.relative_to(root).as_posix()
                except ValueError:
                    continue
                files.append(relative)
                if len(files) >= 4000:
                    break
            if len(files) >= 4000:
                break
        ranked: list[tuple[int, int, str]] = []
        for path in files:
            lowered = path.lower()
            base = lowered.rsplit("/", 1)[-1]
            if not normalized or base.startswith(normalized):
                rank = 0
            elif lowered.startswith(normalized):
                rank = 1
            elif normalized in lowered:
                rank = 2
            else:
                continue
            ranked.append((rank, len(path), path))
        ranked.sort(key=lambda item: (item[0], item[1], item[2].lower()))
        return tuple(item[2] for item in ranked[:12])

    def _mention_candidates(self, prefix: str) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = []
        for path in self._project_files(prefix):
            kind = "image" if Path(path).suffix.lower() in _IMAGE_SUFFIXES else "file"
            results.append((path, kind))
        return results

    def _refresh_completion(self) -> None:
        """Rebuild the prompt's completion list from the typed draft."""
        if not self._mounted or self._overlay is not None:
            self._completion_kind = None
            self._completion_items = ()
            self._completion_index = 0
            self._paint_completion()
            return
        editor = self.query_one("#prompt-editor", TextArea)
        text = editor.text
        candidates = self._slash_candidates(text)
        if candidates:
            kind = "command"
            items = tuple(candidates)
        else:
            prefix = self._mention_prefix(text)
            if prefix is None:
                kind = None
                items = ()
            else:
                kind = "mention"
                items = tuple(self._mention_candidates(prefix))
        self._completion_kind = kind
        self._completion_items = items
        if self._completion_index >= len(items):
            self._completion_index = 0
        self._paint_completion()

    def _completion_active(self) -> bool:
        return (
            self._overlay is None
            and self._completion_kind is not None
            and bool(self._completion_items)
        )

    def _completion_exact(self) -> bool:
        """Whether the typed draft already names the selected candidate."""
        if not self._completion_active() or not self._mounted:
            return False
        editor = self.query_one("#prompt-editor", TextArea)
        value = self._completion_items[self._completion_index][0]
        prefix = "/" if self._completion_kind == "command" else "@"
        return editor.text == f"{prefix}{value}"

    def _move_completion(self, step: int) -> None:
        if not self._completion_items:
            return
        index = self._completion_index + step
        if index < 0:
            index = len(self._completion_items) - 1
        elif index >= len(self._completion_items):
            index = 0
        self._completion_index = index
        self._paint_completion()

    def _paint_completion(self) -> None:
        if not self._mounted:
            return
        with contextlib.suppress(Exception):
            widget = self.query_one("#completion", Static)
            if not self._completion_items or self._completion_kind is None:
                widget.update(Text(""))
                widget.display = False
                return
            lines: list[Any] = []
            for index, (value, description) in enumerate(self._completion_items):
                marker = "> " if index == self._completion_index else "  "
                shown = f"/{value}" if self._completion_kind == "command" else f"@{value}"
                label = f"{marker}{shown}  {description}".rstrip()
                style = (
                    self._theme.with_attrs("accent", "bold")
                    if index == self._completion_index
                    else self._theme.tone("muted")
                )
                lines.append(Text(label, style=style))
            widget.update(_join(lines))
            widget.display = True

    def _clear_completion(self) -> None:
        self._completion_kind = None
        self._completion_items = ()
        self._completion_index = 0
        self._paint_completion()

    def _refresh_prompt_hints(self) -> None:
        """Show a short hint for each ``@path`` / image path in the draft."""
        if not self._mounted:
            return
        with contextlib.suppress(Exception):
            widget = self.query_one("#prompt-hint", Static)
            editor = self.query_one("#prompt-editor", TextArea)
            hints: list[str] = []
            for token in attachments.split_tokens(editor.text):
                raw = attachments.unquote(token)
                explicit = raw.startswith("@")
                candidate = attachments.unquote(raw[1:] if explicit else raw)
                if not candidate:
                    continue
                looks_like_path = (
                    explicit
                    or "/" in candidate
                    or "\\" in candidate
                    or (len(candidate) >= 2 and candidate[1] == ":")
                )
                if not looks_like_path:
                    continue
                path = Path(candidate).expanduser()
                suffix = path.suffix.lower()
                if explicit:
                    state = "image" if path.is_file() and suffix in _IMAGE_SUFFIXES else "attachment"
                    hints.append(f"{state}: @{candidate}")
                elif path.is_file() and suffix in _IMAGE_SUFFIXES:
                    hints.append(f"image: {candidate}")
            if hints:
                widget.update(
                    Text("  ·  ".join(hints), style=self._theme.tone("muted"))
                )
                widget.display = True
            else:
                widget.update(Text(""))
                widget.display = False

    def _accept_completion(self) -> bool:
        """Fill the selected completion into the prompt editor."""
        if self._completion_kind is None or not self._completion_items or not self._mounted:
            return False
        value = self._completion_items[self._completion_index][0]
        editor = self.query_one("#prompt-editor", TextArea)
        if self._completion_kind == "command":
            editor.text = f"/{value} "
        else:
            text = editor.text
            start = len(text)
            while start > 0 and not text[start - 1].isspace():
                start -= 1
            resolved = str((self._project_root() / value).resolve())
            token = f"@{resolved}"
            if any(char.isspace() for char in resolved):
                token = f'@"{resolved}"'
            editor.text = text[:start] + token + " "
        editor.move_cursor(editor.document.end)
        self._clear_completion()
        self._refresh_prompt_hints()
        return True

    # -- input and local slash commands -------------------------------------

    def action_submit_prompt(self) -> None:
        editor = self.query_one("#prompt-editor", TextArea)
        if (
            self._completion_active()
            and not self._completion_exact()
            and self._accept_completion()
        ):
            return
        text = editor.text.strip()
        if not text:
            return
        editor.text = ""
        self._clear_completion()
        self._refresh_prompt_hints()
        if text == "/quit":
            self._quit()
            return
        if text.startswith("/"):
            name, _, arguments = text[1:].partition(" ")
            name, arguments = name.strip(), arguments.strip()
            if name == "export":
                self.export_transcript(arguments)
                return
            if name == "changes":
                self.open_changes_surface()
                return
            if name == "theme":
                self._theme_command(arguments)
                return
            if (
                name == "skills"
                and not arguments
                and any(
                    _kind_matches(item.kind, "Skill")
                    for item in self._kernel.views(
                        runtime=self._runtime, surface="overlay"
                    )
                )
            ):
                self.open_kind_surface("Skill")
                return
            if name in ("model", "sessions", "profile", "commands", "provider", "providers") and not arguments:
                self.open_kind_surface(
                    {
                        "model": "Model",
                        "sessions": "Session",
                        "profile": "Profile",
                        "commands": "Command",
                        "provider": "Provider",
                        "providers": "Provider",
                    }[name]
                )
                return
            if self.submit_command_resource(name, arguments):
                return
            self._bridge.send(text)
            return
        try:
            _, images = attachments.parse(text)
        except attachments.AttachmentError as exc:
            self.show_notice(f"({exc})")
            return
        self._remember(text)
        self.show_user(text, images)
        self._bridge.send(text)

    def _theme_command(self, arguments: str) -> None:
        """``/theme`` reports the active theme; ``/theme <name>`` switches."""
        names = ", ".join(available_names(self._custom_themes))
        if not arguments:
            self.show_notice(f"theme: {self._theme_name}; available: {names}")
            return
        if arguments not in available_names(self._custom_themes):
            self.show_notice(f"unknown theme {arguments!r}; available: {names}")
            return
        if self.set_theme(arguments):
            self.show_notice(f"theme: {self._theme_name}")

    def submit_command_resource(self, name: str, arguments: str) -> bool:
        """Submit a slash command through its ``Command`` resource action."""
        for item in self._kernel.views(runtime=self._runtime, surface="overlay", kind=None):
            view = item.view
            definition = self._kernel.definition(self._runtime, view.kind)
            if definition is None or definition.kind != "Command":
                continue
            for row in view.data.get("rows", ()):
                if str(row.get("name")) == name:
                    return self.submit_action(
                        kind=view.kind,
                        namespace=str(row.get("namespace", "")),
                        name=name,
                        action="invoke",
                        args={"arguments": arguments},
                    )
        return False

    def action_history_prev(self) -> None:
        if not self._mounted:
            return
        editor = self.query_one("#prompt-editor", TextArea)
        ring = self._ring()
        if self._cursor == len(ring):
            self._draft = editor.text
        if self._cursor > 0:
            self._cursor -= 1
            editor.text = ring[self._cursor]
            editor.move_cursor(editor.document.end)
            self._refresh_completion()
            self._refresh_prompt_hints()

    def action_history_next(self) -> None:
        if not self._mounted:
            return
        editor = self.query_one("#prompt-editor", TextArea)
        ring = self._ring()
        if self._cursor < len(ring):
            self._cursor += 1
            editor.text = ring[self._cursor] if self._cursor < len(ring) else self._draft
            editor.move_cursor(editor.document.end)
            self._refresh_completion()
            self._refresh_prompt_hints()

    def action_cancel_turn(self) -> None:
        now = time.monotonic()
        if self._exit_armed is not None and now - self._exit_armed <= _EXIT_WINDOW:
            self._quit()
            return
        self._exit_armed = now
        self._bridge.cancel()

    def submit_turn_cancel(self) -> bool:
        """Send ``Turn.cancel`` through the resource channel when a Turn exists."""
        turn_kind = None
        for item in self._kernel.views(runtime=self._runtime, surface="status"):
            if item.kind.rsplit("/", 1)[-1] == "Turn":
                turn_kind = item.kind
                turn_view = item
                break
        else:
            turn_view = None
        if turn_kind is None or turn_view is None:
            self._bridge.cancel()
            return False
        name = ""
        namespace = ""
        for resource in self._kernel.resources(self._runtime):
            if resource.kind == turn_kind and resource.status.get("state") not in (
                "done",
                "error",
                "stopped",
            ):
                namespace = resource.metadata.namespace
                name = resource.metadata.name
        if not name:
            self._bridge.cancel()
            return False
        return self.submit_action(
            kind=turn_kind,
            action="cancel",
            namespace=namespace,
            name=name,
        )

    def action_approve(self) -> None:
        self._submit_bar_key("approve")

    def action_refuse(self) -> None:
        self._submit_bar_key("refuse")

    def action_refuse_note(self) -> None:
        """The note-taking refusal: open the deny form for the pending bar."""
        for item in self._kernel.views(runtime=self._runtime, surface="bar"):
            for action in item.data.get("actions", ()):
                if isinstance(action, Mapping) and action.get("key") == "refuse":
                    self.open_action_form(
                        kind=item.kind,
                        action=str(action.get("name", "")),
                        namespace=item.namespace,
                        name=item.name,
                    )
                    return

    def action_always(self) -> None:
        self._submit_bar_key("always")

    def _submit_bar_key(self, key: str) -> None:
        for item in self._kernel.views(runtime=self._runtime, surface="bar"):
            for action in item.data.get("actions", ()):
                if isinstance(action, Mapping) and action.get("key") == key:
                    self.submit_action(
                        kind=item.kind,
                        namespace=item.namespace,
                        name=item.name,
                        action=str(action.get("name", "")),
                    )
                    return

    async def action_quit(self) -> None:
        self._quit()

    def _quit(self) -> None:
        with contextlib.suppress(Exception):
            self._bridge.close()
        with contextlib.suppress(Exception):
            self.exit()


def _status_label(item: KernelView) -> str:
    label = str(item.data.get("label", "") or "")
    return label or item.kind.rsplit("/", 1)[-1]


def _status_order(item: KernelView) -> int:
    try:
        return int(item.data.get("order", 0) or 0)
    except TypeError, ValueError:
        return 0


def _kind_matches(kind: str, hint: str) -> bool:
    local = kind.rsplit("/", 1)[-1].lower()
    return local == hint.lower()


def _join(renderables: Sequence[Any]) -> Any:
    from rich.console import Group

    return Group(*renderables)


__all__ = ["ChatApp"]
