"""The terminal front: a Textual host rendering projected resource views.

The TUI is a resource consumer. Conversation blocks (user, assistant, thought,
review) still arrive as bus events; every functional surface -- the approval
bar, model/session/profile/command menus, tool and change rows, inbox,
inspector and status segments -- is rendered generically from projected
``ResourceDefinition`` views. Search text, selected rows, form drafts and
scroll position stay here on the front.
"""

from __future__ import annotations

import contextlib
import re
import time
import types
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, ClassVar

from coco.agent import keymap, state, statusbar
from coco.agent.bridge import Bridge
from coco.agent.front_kernel import FrontKernel, KernelView
from coco.agent.presentation import MISSING, result_message
from coco.agent.tui_render import (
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
from textual.app import App, ComposeResult
from textual.binding import BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme as TextualTheme
from textual.widgets import Static, TextArea

#: How close together two ctrl+c presses exit.
_EXIT_WINDOW = 1.5

#: The front's own slash commands, answered without a runtime command.
_FRONT_COMMANDS: tuple[tuple[str, str], ...] = (
    ("export", "save the conversation transcript"),
    ("quit", "leave the session"),
    ("theme", "list or switch the terminal theme"),
)

#: Characters kept in a registered Textual theme name.
_THEME_NAME_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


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


class ChatApp(App[None]):
    """The terminal application: transcript, prompt editor and resource surfaces."""

    CSS = """
    #root { height: 100%; background: $surface; }
    #transcript-scroll { height: 1fr; padding: 0 2; }
    #transcript { height: auto; }
    #surfaces { height: auto; padding: 0 2; }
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
        self._form_values: dict[str, str] = {}
        self._form_error = ""
        self._form_target: tuple[str, str] | None = None
        self._form_action = ""
        self._overlay_row: tuple[str, str] | None = None
        self._inspector_open = False
        self._mounted = False
        self._transcript_blocks: list[_Block] = []
        self._live_text = ""
        self._live_block: _Block | None = None
        self._reasoning_entry: dict[str, Any] | None = None
        self._reasoning_entries: list[dict[str, Any]] = []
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
            with Horizontal(id="prompt-row"):
                yield Static(chr(0x276F), id="prompt-prefix")
                yield TextArea(id="prompt-editor")
            yield Static("", id="status")

    async def on_mount(self) -> None:
        self._mounted = True
        if self._notice:
            self._append_text(self._notice, "warning")
        for problem in self._theme_problems:
            self._append_text(problem, "warning")
        self.refresh_surfaces()
        self.set_focus(self.query_one("#prompt-editor", TextArea))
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
        del request_id, intent
        if not reply.ok:
            self._form_error = reply.error or "the action was refused"
            self._render_overlay()
            self._append_text(self._form_error, "error")
            return
        self._form_error = ""
        self._form_values = {}
        message = result_message(reply.result)
        if message:
            self._append_text(message, "accent")
        if self._overlay is not None and self._overlay.view.component == "form":
            self.close_surface()
        self.refresh_surfaces()

    def close_surface(self) -> None:
        self._overlay = None
        self._form_error = ""
        self._render_overlay()

    def action_close_commands(self) -> None:
        """Escape closes the open command overlay or form."""
        if self._overlay is not None:
            self.close_surface()

    def action_open_detail(self) -> None:
        """ctrl+o toggles the inspector detail surfaces."""
        self._inspector_open = not self._inspector_open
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
        """Repaint the generic surfaces from the kernel's current projections.

        Inline events (tools, changes, notices) live in the transcript flow;
        the surfaces carry only docked actions, toasts and the inbox. The
        inspector is a detail pane toggled with ``ctrl+o``, never permanent.
        """
        if not self._mounted:
            return
        transcript_changed = self._sync_inline_views()
        surfaces = self.query_one("#surfaces", Static)
        blocks: list[Any] = []
        keys = self._action_keys
        shown = ("bar", "toast", "inbox")
        if self._inspector_open:
            shown = ("bar", "inspector", "toast", "inbox")
        blocks.extend(
            render_view(item.view, keys=keys, theme=self._theme)
            for surface in shown
            for item in self._kernel.views(runtime=self._runtime, surface=surface)
        )
        if self._overlay is not None:
            blocks.append(self._render_overlay_widget())
        separated: list[Any] = []
        for block in blocks:
            if separated:
                separated.append(Text(""))
            separated.append(block)
        surfaces.update(_join(separated) if separated else Text(""))
        self._paint_status()
        if transcript_changed:
            self._repaint_transcript()

    def _status_views(self) -> tuple[KernelView, ...]:
        """Project status views, one per label, current model/profile first.

        A per-resource status view group (every model's label, for example)
        keeps the view whose resource name matches the projection context;
        other groups fall back to their last view. A ``Model`` group has no
        fallback: an unselected configured model is not reported as active.
        """
        raw = self._kernel.views(runtime=self._runtime, surface="status")
        context = self._kernel.context(self._runtime)
        preferred = {name for name in (context.model, context.profile) if name}
        groups: dict[tuple[str, str], list[KernelView]] = {}
        order: list[tuple[str, str]] = []
        for item in raw:
            label = _status_label(item)
            key = (item.kind, label)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(item)
        selected: list[KernelView] = []
        for key in order:
            group = groups[key]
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

    def _render_overlay_widget(self) -> Any:
        if self._overlay is None:
            return Text("")
        view = self._overlay.view
        renderable = render_view(
            view,
            keys=self._action_keys,
            search=self._overlay_filter,
            theme=self._theme,
        )
        if view.component == "form" and (self._form_values or self._form_error):
            from coco.agent.tui_render import render_form

            renderable = render_form(
                view,
                keys=self._action_keys,
                values=self._form_values,
                error=self._form_error,
                theme=self._theme,
            )
        return renderable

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
        self._form_error = ""
        self._render_overlay()
        return chosen

    # -- local overlay interaction ------------------------------------------

    def set_overlay_filter(self, text: str) -> None:
        self._overlay_filter = text
        self._overlay_selected = 0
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

    def activate_overlay_row(self, index: int | None = None) -> bool:
        """Activate a list row's action: a form for inputs, else an intent."""
        if self._overlay is None:
            return False
        view = self._overlay.view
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
        self._form_values = {}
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

    def submit_action_args(self, args: Mapping[str, str]) -> bool:
        """Submit the open action form, keeping draft values for re-render."""
        if self._overlay is None or self._form_target is None:
            return False
        kind = self._overlay.kind
        namespace, name = self._form_target
        self._form_values = dict(args)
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

    def show_user(self, text: str, images: Sequence[ImagePart] = ()) -> None:
        suffix = f" [{len(images)} image]" if images else ""
        line = chr(0x276F) + " " + text + suffix
        self._append_text(line, "accent")

    def show_assistant(self, text: str) -> None:
        if not text:
            self._append_block(_Block(Text))
            return
        self._append_block(_Block(lambda text=text: markdown_renderable(text, self._theme)))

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
            self._reasoning_entry = {"text": "", "block": None}
            self._reasoning_entries.append(self._reasoning_entry)
        entry = self._reasoning_entry
        entry["text"] = str(entry["text"]) + text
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
        if self._live_block is not None:
            if reply:
                self._live_text = reply
                self._live_block = _Block(
                    lambda reply=reply: markdown_renderable(reply, self._theme)
                )
                self._transcript_blocks[-1] = self._live_block
                self._repaint_transcript()
            else:
                self._transcript_blocks.pop()
                self._repaint_transcript()
            self._live_block = None
            self._live_text = ""
            return
        if reply:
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
        block, self._live_block = self._live_block, None
        self._live_text = ""
        if block is not None:
            for index in range(len(self._transcript_blocks) - 1, -1, -1):
                if self._transcript_blocks[index] is block:
                    del self._transcript_blocks[index]
                    self._repaint_transcript()
                    break

    def show_usage(self, detail: Mapping[str, object]) -> None:
        """Usage is displayed from projected resources; event detail is ignored."""
        del detail

    def show_review(self, text: str) -> None:
        self._append_text(text, "warning")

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
        else:
            self._notice = text

    def show_model(self, selection: str | None) -> None:
        self._kernel.set_model(self._runtime, selection)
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
        for message in messages:
            if message.role == "user":
                self.show_user(message.text)
            elif message.role == "assistant" and message.text:
                self.show_assistant(message.text)

    # -- input and local slash commands -------------------------------------

    def action_submit_prompt(self) -> None:
        editor = self.query_one("#prompt-editor", TextArea)
        text = editor.text.strip()
        if not text:
            return
        editor.text = ""
        if text == "/quit":
            self._quit()
            return
        if text.startswith("/"):
            name, _, arguments = text[1:].partition(" ")
            name, arguments = name.strip(), arguments.strip()
            if name == "theme":
                self._theme_command(arguments)
                return
            if name in ("model", "sessions", "profile", "commands") and not arguments:
                self.open_kind_surface(
                    {"model": "Model", "sessions": "Session", "profile": "Profile", "commands": "Command"}[
                        name
                    ]
                )
                return
            if self.submit_command_resource(name, arguments):
                return
            self._bridge.send(text)
            return
        self._remember(text)
        self.show_user(text)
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

    def action_history_next(self) -> None:
        if not self._mounted:
            return
        editor = self.query_one("#prompt-editor", TextArea)
        ring = self._ring()
        if self._cursor < len(ring):
            self._cursor += 1
            editor.text = ring[self._cursor] if self._cursor < len(ring) else self._draft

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
