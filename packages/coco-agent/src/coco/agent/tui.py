"""The UI plugin: a textual chat front on a tty, line mode everywhere else.

``Gate`` and ``Console`` are the whole front contract (``coco.agent.capabilities``
documents both), so the drive never learns which frontend it got. On a tty the
front is a textual app on its own thread; a ``Bridge`` carries lines, cancels
and approvals across the thread boundary. Off a tty this file is the line-mode
implementation: stdin lines, typer.echo rendering, no prompts.
"""

import contextlib
import json
import os
import re
import signal
import sys
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, cast

import anyio
import typer
from coco.agent.bridge import Bridge
from coco.agent.capabilities import Console, Gate
from coco.api.context import Context
from coco.api.errors import CocoError, ProviderError
from coco.api.models import Event, EventKind
from coco.api.plugin import Plugin
from coco.api.provider import FacadePlugin, Model, model_pool
from coco.core import discovery
from coco.core.config import load
from coco.core.credentials import store
from coco.core.paths import config_file
from coco.core.toml import read_toml, write_toml
from rich.console import Group
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option


class ApprovalScreen(ModalScreen[bool]):
    """The y/n modal over the transcript; dismissing hands the answer over.

    The question is the drive's preview line -- tool name plus arguments --
    so the title repeats only its leading tool name. The body is one wrapped
    fact line: the preview already carries everything the modal knows.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "approve", "approve"),
        Binding("n", "refuse", "refuse"),
        Binding("escape", "refuse", "refuse"),
    ]

    def __init__(self, question: str) -> None:
        super().__init__()
        self._question = question

    def compose(self) -> ComposeResult:
        tool = self._question.split(maxsplit=1)[0] if self._question.strip() else ""
        with Container(id="approval") as box:
            box.border_title = f"approve {tool}" if tool else "approve"
            yield Static(Text(self._question), id="approval-question")
            yield Static("y allow    n deny    esc deny", id="approval-hint")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_refuse(self) -> None:
        self.dismiss(False)


#: The model menu's provider catalogue: provider key -> (config section, profile
#: name, default credential name). openai-responses shares the openai adapter's
#: credential -- one ``DEFAULT_SECRET`` covers both adapters of a distribution --
#: so the credential name is not derived from the key.
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "openai": ("openai", "openai", "openai_api_key"),
    "openai-responses": ("openai-responses", "openai-responses", "openai_api_key"),
    "anthropic": ("anthropic", "anthropic", "anthropic_api_key"),
}

#: The bundled echo profile the menu restarts into when the user picks echo.
ECHO_PROFILE = "agent"

#: The add-model form's config-name rule.
_NAME = re.compile(r"[a-z0-9_-]+")


def _suggest_name(model: str, taken: Collection[str]) -> str:
    """A config name derived from a model id: lowercased, foreign characters
    folded to dashes, and numbered past names the provider already uses."""
    base = re.sub(r"[^a-z0-9_-]+", "-", model.lower()).strip("-") or "model"
    name = base
    n = 2
    while name in taken:
        name = f"{base}-{n}"
        n += 1
    return name


#: The tool rail's argument summary width, ellipsis included.
_ARG_SUMMARY = 24

#: The ribbon's spinner frames, one per 0.12s tick while a turn runs.
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _clip(text: str, width: int = _ARG_SUMMARY) -> str:
    """Clip text to ``width`` characters, marking the cut with an ellipsis."""
    return text if len(text) <= width else text[: width - 1] + "…"


def _args_summary(arguments: str) -> str:
    """The rail's argument summary: the first value of the first key, clipped;
    the raw arguments when they do not parse; empty when there are none."""
    if not arguments:
        return ""
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return _clip(arguments)
    if not isinstance(parsed, dict):
        return _clip(arguments)
    if not parsed:
        return ""
    return _clip(str(next(iter(parsed.values()))))


def _tool_state(result: str) -> str:
    """The rail state a finished call lands in: failed on a tool error."""
    return (
        "failed"
        if result.startswith(("(error:", "(unknown tool:", "(invalid arguments:", "(denied"))
        else "done"
    )


def _tool_meta(state: str, result: str, error: str) -> Text | None:
    """The right-aligned rail metadata: the failure reason, or the exit code."""
    first = result.splitlines()[0] if result else ""
    if state == "failed" and first:
        return Text(first, style=error)
    if state == "done" and first.startswith("exit "):
        return Text(first, style="dim")
    return None


def _two_column(left: Text, right: Text) -> Table:
    """One line with the right side against the transcript's trailing edge."""
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1)
    grid.add_column(justify="right")
    grid.add_row(left, right)
    return grid


#: Below this many columns the right-aligned metadata is dropped: the rail
#: keeps its glyph and text, the exit codes and reasons give way to width.
_NARROW = 60


def _is_narrow(width: int) -> bool:
    """Narrow, unless the widget has not been laid out yet (width 0)."""
    return 0 < width < _NARROW


def _tool_line(
    tool: str,
    summary: str,
    state: str,
    result: str,
    *,
    accent: str,
    ok: str,
    error: str,
    narrow: bool = False,
) -> Text | Table:
    """One tool rail line; with meta it is a two-column grid so the meta sits
    against the right edge of the transcript."""
    glyph, style = {
        "running": ("▸", accent),
        "done": ("●", ok),
        "failed": ("✕", error),
    }[state]
    line = Text()
    line.append(f"{glyph} ", style=style)
    line.append(tool, style="bold")
    if summary:
        line.append(f"  {summary}")
    meta = _tool_meta(state, result, error)
    if meta is None or narrow:
        return line
    return _two_column(line, meta)


#: The user rail glyph (U+276F), built from its code point because the lint
#: reads the literal as ambiguous.
_USER_GLYPH = chr(0x276F)



class UserBlock(Static):
    """A user turn: the accent glyph and the plain text, never markup."""

    def __init__(self, text: str, *, accent: str) -> None:
        super().__init__(Text.assemble(Text(f"{_USER_GLYPH} ", style=accent), Text(text)))


class AgentBlock(Static):
    """An agent reply: rendered Markdown, indented, no glyph."""

    def __init__(self, text: str) -> None:
        super().__init__(Markdown(text))


class NoticeBlock(Static):
    """One notice line: the warning glyph and the plain text, never markup."""

    def __init__(self, text: str, *, warn: str) -> None:
        super().__init__(Text(f"⚠ {text}", style=warn))


class ToolBlock(Static):
    """One tool call; the same widget walks running -> done/failed in place.

    A completed call with a non-empty result grows one dim detail line under
    the rail (``n lines``); ``expanded`` unfolds the stored result
    beneath it. The loop already bounds results, so the whole text lives on
    the block and the fold adds no state of its own.
    """

    def __init__(
        self,
        tool: str,
        arguments: str = "",
        *,
        call: str | None = None,
        result: str | None = None,
        accent: str = "cyan",
        ok: str = "green",
        error: str = "red",
        muted: str = "dim",
    ) -> None:
        self.tool = tool
        self.call_id = call
        self.args_summary = _args_summary(arguments)
        self.state = "running" if result is None else _tool_state(result)
        self.result = result or ""
        #: Whether the stored result is unfolded under the rail.
        self.expanded = False
        self._accent = accent
        self._ok = ok
        self._error = error
        self._muted = muted
        super().__init__(self._content())

    def on_resize(self, _event: object) -> None:
        """The rail's metadata depends on the width; repaint when it changes."""
        self._paint()

    def _narrow(self) -> bool:
        """Narrow terminal, tolerating the pre-init render (``_content`` runs
        before ``Static.__init__`` has attached the widget; the size property
        refuses to answer until then)."""
        try:
            return _is_narrow(self.size.width)
        except (AttributeError, RuntimeError):
            return False

    def update_running(self) -> None:
        """Back to the running rail for a fresh attempt."""
        self.state = "running"
        self.result = ""
        self.expanded = False
        self._paint()

    def update_finished(self, result: str) -> None:
        """The result settles the rail: failed on a tool error, done otherwise."""
        self.result = result
        self.state = _tool_state(result)
        self._paint()

    def toggle(self) -> None:
        """Fold or unfold the stored result; idle states have nothing to fold."""
        if not self._has_detail():
            return
        self.expanded = not self.expanded
        self._paint()

    def _has_detail(self) -> bool:
        """Only a settled call carrying a result has a detail line."""
        return self.state != "running" and bool(self.result)

    def _content(self) -> Text | Table | Group:
        """The rail line, plus the fold summary and the result when unfolded."""
        main = _tool_line(
            self.tool,
            self.args_summary,
            self.state,
            self.result,
            accent=self._accent,
            ok=self._ok,
            error=self._error,
            narrow=self._narrow(),
        )
        if not self._has_detail():
            return main
        count = self.result.count("\n") + 1
        #: The block's own CSS indent is two columns; two more spaces put the
        #: detail rail at the design's four-column indent.
        details = [Text(f"  │ {count} lines", style=self._muted)]
        if self.expanded:
            details.extend(
                Text(f"  │ {line}", style=self._muted) for line in self.result.split("\n")
            )
        return Group(main, *details)

    def _paint(self) -> None:
        self.update(self._content())


class MenuPanel(Container):
    """The unified menu: an inline panel docked above the editor, toggled by
    ``/menu`` line -- it never covers the conversation.

    Rows: the active provider's named configs (a selection reuses the drive's
    existing ``/model <name>`` line over the bridge), echo and the add form on
    provider fronts, then every other provider -- offered as a switch row only
    once its section parses, and as an add-model row otherwise. That last rule
    is the trap guard: switching to an unconfigured provider would fail the
    next assembly loudly, so the menu never offers a row that leads there.
    No row is marked: no configuration default exists, and the drive's live
    /model choice is state the front cannot see.
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "close", "close")]

    def __init__(self, chat: ChatApp) -> None:
        # The app is passed in, not taken from ``self.app``: that property is
        # typed ``App``, and the screens need the concrete front.
        super().__init__()
        self._chat = chat

    def compose(self) -> ComposeResult:
        app = self._chat
        options: list[Option] = [
            Option(f"{app.provider} · {name} ({model})", id=f"model:{name}")
            for name, model in app.entries
        ]
        if app.provider is not None:
            # echo on a provider front is a real switch (back to the bundled
            # profile); on the echo front it would restart into itself.
            options.append(Option("echo · built-in", id="echo"))
            options.append(Option("add model…", id="add"))
        options.extend(
            Option(
                f"{provider} · {model}  · preset" + (f"  · {note}" if note else ""),
                id=f"preset:{provider}:{model}",
            )
            for provider, model, note in app.presets
        )
        for key in PROVIDERS:
            if key == app.provider:
                continue
            if key in app.configured:
                options.append(Option(f"switch provider · {key}", id=f"provider:{key}"))
            else:
                options.append(Option(f"add model · {key}", id=f"add:{key}"))
        yield OptionList(*options, id="menu", markup=False)

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def action_close(self) -> None:
        """escape: leave the menu, changing nothing."""
        self._chat.close_menu()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dispatch one row: send the /model line, push the form, or ask for the
        restart; the menu closes unless the form takes over the floor."""
        option_id = event.option.id or ""
        self._chat.close_menu()
        if option_id == "echo":
            self._chat.show_notice(f"switching to {ECHO_PROFILE}…")
            self._chat.request_restart(ECHO_PROFILE)
        elif option_id == "add":
            provider = self._chat.provider
            if provider is not None:  # the row only exists when a provider is active
                self._chat.push_screen(AddModelScreen(self._chat, provider))
        elif option_id.startswith("add:"):
            self._chat.push_screen(AddModelScreen(self._chat, option_id.removeprefix("add:")))
        elif option_id.startswith("preset:"):
            _, provider, model = option_id.split(":", 2)
            known = self._chat.names.get(provider, frozenset())
            self._chat.push_screen(
                AddModelScreen(
                    self._chat,
                    provider,
                    model=model,
                    name=_suggest_name(model, known),
                    key_saved=self._chat.has_key.get(provider, False),
                )
            )
        elif option_id.startswith("model:"):
            self._chat.switch_model(option_id.removeprefix("model:"))
        elif option_id.startswith("provider:"):
            profile = PROVIDERS[option_id.removeprefix("provider:")][1]
            self._chat.show_notice(f"switching to {profile}…")
            self._chat.request_restart(profile)


class CommandPanel(Container):
    """The slash completion: an inline candidate list docked above the editor.

    The editor keeps focus while the panel is up -- the panel mirrors what is
    being typed, it is never typed into. Rows read ``/name  summary``; the
    highlighted row's bare name is what an accept inserts.
    """

    def __init__(self, commands: Sequence[tuple[str, str]]) -> None:
        super().__init__()
        self.commands: list[tuple[str, str]] = list(commands)

    def compose(self) -> ComposeResult:
        yield OptionList(*self._options(), id="menu", markup=False)

    def _options(self) -> list[Option]:
        return [Option(f"/{name}  {summary}", id=name) for name, summary in self.commands]

    def on_mount(self) -> None:
        """Start on the first row; a fresh filter does the same."""
        self.query_one(OptionList).highlighted = 0

    def set_commands(self, commands: Sequence[tuple[str, str]]) -> None:
        """Replace the candidates and highlight the first; focus does not move."""
        self.commands = list(commands)
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options(self._options())
        options.highlighted = 0

    def selected(self) -> str | None:
        """The highlighted command's bare name."""
        options = self.query_one(OptionList)
        index = options.highlighted
        return None if index is None else options.get_option_at_index(index).id


class AddModelScreen(ModalScreen[None]):
    """The add-model form: one provider's new named config plus its credential.

    The provider is named by the menu row that pushed the form. Saving happens
    here, on the TUI thread -- one small config rewrite plus one credential
    entry, deliberately tiny file I/O with no loops, so the front stays
    responsive; handing it to the trio side would need a new bridge kind for
    one file write. The restart request at the end is the switch: the cli loop
    comes back with the provider's profile, a fresh solve over the just-written
    config, and the new config selected.
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "cancel")]

    def __init__(
        self,
        chat: ChatApp,
        provider: str,
        *,
        model: str = "",
        name: str = "",
        key_saved: bool = False,
    ) -> None:
        super().__init__()
        self._chat = chat
        self._provider = provider
        self._model = model
        self._name = name
        #: The provider already has a stored credential: an empty key keeps it.
        self._key_saved = key_saved

    def compose(self) -> ComposeResult:
        key_hint = "(already stored — leave empty to keep)" if self._key_saved else "(required)"
        with Container(id="add-model") as box:
            box.border_title = f"add model · {self._provider}"
            yield Static("name")
            yield Input(id="name", value=self._name, placeholder="fast")
            yield Static("model id")
            yield Input(id="model", value=self._model, placeholder="gpt-4o-mini")
            yield Static("base url (optional)")
            yield Input(id="base", placeholder="(provider default)")
            yield Static("api key (stored encrypted)")
            yield Input(id="key", placeholder=key_hint)
            yield Static("", id="error")

    def on_mount(self) -> None:
        self.query_one("#name", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter walks the fields in order; the last one submits the form.
        Stopped here so the app's own submitted-line handler never treats a
        form field as a chat line."""
        event.stop()
        if event.input.id == "key":
            self._save()
        elif event.input.id == "name":
            self.query_one("#model", Input).focus()
        elif event.input.id == "model":
            self.query_one("#base", Input).focus()
        elif event.input.id == "base":
            self.query_one("#key", Input).focus()

    def action_cancel(self) -> None:
        """escape: leave the form, saving nothing."""
        self.dismiss(None)

    def _save(self) -> None:
        """Validate, persist one merged rewrite of both files, then ask for the
        restart that switches provider; the form stays up over any problem.

        The config is re-read whole and re-written whole, so sections the front
        knows nothing about survive. The key is stored through the credential
        facade, so its encryption and the 0600 mode stay in one place.
        """
        name = self.query_one("#name", Input).value.strip()
        model_id = self.query_one("#model", Input).value.strip()
        base = self.query_one("#base", Input).value.strip()
        key = self.query_one("#key", Input).value.strip()
        if not name or not _NAME.fullmatch(name):
            error = "name: lowercase letters, digits, - and _ only"
        elif not model_id:
            error = "model id is required"
        elif not key and not self._key_saved:
            error = "api key is required"
        else:
            error = None
        if error is not None:
            self.query_one("#error", Static).update(error)
            return
        try:
            self._persist(name, model_id, base, key)
        except Exception as exc:  # a broken or unwritable file must not kill the front
            self.query_one("#error", Static).update(f"cannot save: {exc}")
            return
        profile = PROVIDERS[self._provider][1]
        self._chat.show_notice(f"switching to {profile}…")
        self._chat.request_restart(profile, model=name)
        self.dismiss()

    def _persist(self, name: str, model_id: str, base: str, key: str) -> None:
        """One merged rewrite of the config, then the credential when given."""
        raw = read_toml(config_file(), what="configuration")
        section = raw.setdefault(self._provider, {})
        models = section.setdefault("models", {})
        models[name] = {"model": model_id, **({"base_url": base} if base else {})}
        write_toml(config_file(), raw)
        if key:  # an empty key keeps the credential the provider already has
            store(PROVIDERS[self._provider][2], key)


class ChatApp(App[None]):
    """The chat front: transcript, context line, prompt, approval modal.

    Runs on its own thread under textual's event loop. The trio side never
    touches widgets directly -- every entry point below is either called by
    the app's own loop (key handlers) or crossed onto it via
    ``call_from_thread``. Rendering is deliberately markup-free: model output
    is data, not markup to interpret.
    """

    #: The terminal window title; the app draws no header bar of its own.
    TITLE = "coco chat"

    CSS = """
    Static#status { height: auto; width: 1fr; color: $text-muted; padding: 0 2; }
    #prompt-row { height: 3; width: 1fr; border: round $panel; padding: 0 1; }
    MenuPanel { height: auto; max-height: 14; margin: 0 2; border: round $panel; padding: 0 1; }
    MenuPanel #menu { border: none; width: 1fr; background: transparent; }
    MenuPanel #menu:focus { border: none; }
    CommandPanel { height: auto; max-height: 8; margin: 0 2; border: round $panel; padding: 0 1; }
    CommandPanel #menu { border: none; width: 1fr; background: transparent; }
    #prompt-row:focus-within { border: round $primary; }
    #log { height: 1fr; padding: 0 2; }
    #log Static { width: 1fr; }
    UserBlock { margin-top: 1; }
    AgentBlock { padding-left: 2; }
    ToolBlock { padding-left: 2; }
    NoticeBlock { padding-left: 2; }
    #prompt { width: 2; height: 1; color: $accent; }
    #prompt-row Input { border: none; height: 1; padding: 0; width: 1fr; background: transparent; }
    Input { border: round $panel; }
    Input:focus { border: round $primary; }
    ApprovalScreen { align: center bottom; }
    #approval { width: 70; max-width: 100%; height: auto; border: round $primary; background: $panel; padding: 1 2; margin-bottom: 2; }
    #approval-question { width: 1fr; }
    #approval-hint { height: 1; color: $text-muted; }
    #menu { border: round $primary; background: $panel; padding: 0 1; margin: 1 4; width: auto; max-width: 76; }
    #add-model { border: round $primary; background: $panel; padding: 1 2; width: 46; }
    """

    # Priority: the input owns ctrl+c/ctrl+d for copy/delete otherwise. The
    # history keys are the readline pair -- arrows stay with cursor movement
    # inside the input; walking submitted lines rides ctrl+p/ctrl+n instead.
    # The app keys ride the priority lane: with the prompt
    # focused it would otherwise land as the screen's focus-next.
    BINDINGS: ClassVar[list[BindingType]] = [
        # tab is not an entry: swallow it so focus traversal cannot move the
        # cursor off the prompt mid-typing.
        Binding("tab", "swallow_tab", "", priority=True, show=False),
        # Down/up move the completion highlight; the guard in ``check_action``
        # keeps them out of the way whenever the panel is down, so the menu's
        # own list and the editor keep their behaviour.
        Binding("down", "command_down", "", show=False),
        Binding("up", "command_up", "", show=False),
        Binding("escape", "close_commands", "", show=False),
        Binding("ctrl+c", "cancel_turn", "cancel", priority=True),
        Binding("ctrl+d", "quit", "quit", priority=True),
        Binding("ctrl+p", "history_prev", "prev", priority=True),
        Binding("ctrl+n", "history_next", "next", priority=True),
        Binding("ctrl+t", "toggle_detail", "expand", priority=True),
    ]

    def __init__(
        self,
        bridge: Bridge,
        *,
        provider: str | None = None,
        entries: Sequence[tuple[str, str]] = (),
        configured: Collection[str] = (),
        names: Mapping[str, frozenset[str]] = {},
        presets: Sequence[tuple[str, str, str]] = (),
        has_key: Mapping[str, bool] = {},
        open_menu: bool = False,
        commands: Sequence[tuple[str, str]] = (),
    ) -> None:
        super().__init__()
        self._bridge = bridge
        #: The active provider's key ("openai", ...); None on the echo front.
        self.provider: str | None = provider
        #: The active provider's named configs: (name, model id).
        self.entries: Sequence[tuple[str, str]] = entries
        #: Provider keys whose section parses -- the menu's switch targets.
        self.configured: frozenset[str] = frozenset(configured)
        #: Provider -> the config names it already uses, for suggested names.
        self.names: Mapping[str, frozenset[str]] = names
        #: The providers' static catalogues: (provider, model id, note).
        self.presets: Sequence[tuple[str, str, str]] = presets
        #: Provider -> whether a credential is already stored.
        self.has_key: Mapping[str, bool] = has_key
        #: First run with nothing configured: the menu is the session's first
        #: surface, so no silent echo stand-in is mistaken for a real model.
        self._open_menu = open_menu
        #: The completion catalogue: (bare name, one-line summary) pairs.
        self.commands: Sequence[tuple[str, str]] = commands
        self._history: list[str] = []
        self._cursor = 0  # index into the ring; len() is the bottom (newest+1)
        self._draft = ""
        #: The drive's /model choice; None means no config is selected.
        self._model: str | None = None
        #: The ribbon's turn state: ready, thinking, running or waiting.
        self._state = "ready"
        self._tool = ""
        self._turn_started: float | None = None
        self._frame = 0
        #: ctrl+t's target: the last completed tool block carrying a result.
        self._last_detail: ToolBlock | None = None
        #: The inline menu while it is open; None when docked away.
        self._menu: MenuPanel | None = None
        #: The slash completion panel while it is up; None when docked away.
        self._command_panel: CommandPanel | None = None

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        with Horizontal(id="prompt-row"):
            yield Static(f"{_USER_GLYPH} ", id="prompt")
            yield Input(placeholder="message", id="prompt-input")
        yield Static("ready", id="status")

    def on_mount(self) -> None:
        self.set_interval(0.12, self._tick)
        self._paint_ribbon()
        if self._open_menu:
            self.show_notice("no model provider configured yet — add one from the menu")
            self.toggle_menu()
        elif self.provider is None and self.configured:
            # echo is the active front while real providers sit configured:
            # say so instead of letting the echo reply pass for a model call.
            known = ", ".join(sorted(self.configured))
            self.show_notice(f"echo model in use — configured: {known}; /menu to switch")
        self.query_one(Input).focus()

    def switch_model(self, name: str) -> None:
        """One same-provider switch: the drive's existing /model line."""
        self._bridge.send(f"/model {name}")

    def action_swallow_tab(self) -> None:
        """Keep tab from moving focus: it accepts the highlighted command while
        the completion panel is up, and does nothing otherwise."""
        self._accept_command()

    def request_restart(self, profile: str, model: str | None = None) -> None:
        """Close the session asking for the named profile and, when given, the
        model config to select there -- the cli loop's restart is the provider
        switch."""
        self._bridge.request_restart(profile, model)

    def toggle_menu(self) -> None:
        """Open or close the inline menu above the editor -- the unified entry
        is the ``/menu`` line. A modal (the add form, an approval) owns the
        floor while it is up, so the entry does nothing then."""
        if isinstance(self.screen, ModalScreen):
            return
        if self._menu is not None:
            self.close_menu()
            return
        self.close_commands()  # the two panels never share the floor
        panel = MenuPanel(self)
        self._menu = panel
        self.mount(panel, before=self.query_one("#prompt-row"))

    def close_menu(self) -> None:
        """Take the menu down and put the cursor back in the editor."""
        panel, self._menu = self._menu, None
        if panel is not None:
            panel.remove()
        self.query_one(Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Slash completion: a bare ``/word`` opens the candidate list and
        narrows it as the word grows; anything else closes it."""
        if event.input.id == "prompt-input":
            self._complete(event.value)

    def _complete(self, value: str) -> None:
        """Recompute the candidates for the prompt's current value."""
        if not value.startswith("/") or " " in value:
            self.close_commands()
            return
        prefix = value[1:]
        candidates = [
            (name, summary) for name, summary in self.commands if name.startswith(prefix)
        ]
        if not candidates or self._menu is not None:
            self.close_commands()
            return
        panel = self._command_panel
        if panel is None:
            panel = CommandPanel(candidates)
            self._command_panel = panel
            self.mount(panel, before=self.query_one("#prompt-row"))
        else:
            panel.set_commands(candidates)

    def close_commands(self) -> None:
        """Take the completion panel down; the editor keeps the focus."""
        panel, self._command_panel = self._command_panel, None
        if panel is not None:
            panel.remove()

    def _accept_command(self) -> bool:
        """Insert the highlighted command as ``/name `` and put the panel away.
        Returns whether anything was accepted; submission stays with the next
        enter, so accepting never reaches the bridge."""
        panel = self._command_panel
        name = None if panel is None else panel.selected()
        if name is None:
            return False
        self.query_one(Input).value = f"/{name} "
        self.close_commands()
        return True

    def action_command_down(self) -> None:
        """down: walk the completion highlight down."""
        panel = self._command_panel
        if panel is not None:
            panel.query_one(OptionList).action_cursor_down()

    def action_command_up(self) -> None:
        """up: walk the completion highlight up."""
        panel = self._command_panel
        if panel is not None:
            panel.query_one(OptionList).action_cursor_up()

    def action_close_commands(self) -> None:
        """escape: take the completion panel down, changing nothing."""
        self.close_commands()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """The completion keys exist only while the panel is up; with it down
        the key travels on to the focused widget (the menu's own list, or the
        editor's own handling)."""
        if action in ("command_down", "command_up", "close_commands"):
            return self._command_panel is not None
        return True

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """The raw line crosses the bridge; the drive owns what it means --
        except ``/menu``, which opens the front's own panel, and an accept of
        the highlighted completion, which only fills the editor."""
        line = event.value
        if line.strip() == "/menu":
            event.input.value = ""
            self._remember(line)
            self.close_commands()
            self.toggle_menu()
            return
        if self._accept_command():
            return
        self._bridge.send(line)
        self._remember(line)
        # The prompt clears on submit, so the transcript would lose the
        # question; echoing it here is the front's own rendering. Slash
        # commands stay out -- the drive answers them with notices.
        if line and not line.startswith("/"):
            self.show_user(line)
        event.input.value = ""

    def _remember(self, line: str) -> None:
        """Ring the submitted lines: adjacent dupes collapse, the cursor resets."""
        if line and (not self._history or line != self._history[-1]):
            self._history.append(line)
        self._cursor = len(self._history)
        self._draft = ""

    def action_history_prev(self) -> None:
        """Step back through submitted lines; the bottom entry is saved as draft."""
        if self.focused is not self.query_one(Input):
            return
        if self._cursor == len(self._history):
            self._draft = self.query_one(Input).value
        if self._cursor > 0:
            self._cursor -= 1
            self.query_one(Input).value = self._history[self._cursor]

    def action_history_next(self) -> None:
        """Step forward; past the newest entry the saved draft comes back."""
        if self.focused is not self.query_one(Input):
            return
        if self._cursor < len(self._history):
            self._cursor += 1
            self.query_one(Input).value = (
                self._history[self._cursor] if self._cursor < len(self._history) else self._draft
            )

    def action_cancel_turn(self) -> None:
        self._bridge.cancel()

    async def action_quit(self) -> None:
        """ctrl+d: the polite exit -- close the bridge, then leave."""
        self._bridge.close()
        self.exit()

    def ask_approval(self, question: str) -> None:
        """Show the approval modal; its dismissal answers through the bridge."""
        self.approval_waiting()
        self.push_screen(ApprovalScreen(question), callback=self._answer)

    def _answer(self, ok: bool | None) -> None:
        self.approval_answered()
        self._bridge.answer(bool(ok))

    def show_user(self, text: str) -> None:
        self._append(UserBlock(text, accent=self._token("accent", "cyan")))

    def show_assistant(self, text: str) -> None:
        self._append(AgentBlock(text))

    def show_tool(self, detail: Mapping[str, str]) -> None:
        """One tool event: a start mounts a running block; a result updates the
        block its ``call`` id -- or, without one, the last running block of the
        same tool -- names, and lands a completed block when no start was seen.
        """
        tool = detail["tool"]
        call = detail.get("call")
        if "result" not in detail:
            self._append(self._tool_block(tool, detail.get("args", ""), call))
            return
        block = self._running_tool(call, tool)
        if block is None:
            block = self._tool_block(tool, detail.get("args", ""), call, detail["result"])
            self._append(block)
            self._remember_detail(block)
            return
        block.update_finished(detail["result"])
        self._remember_detail(block)
        self._transcript().scroll_end(animate=False)

    def _remember_detail(self, block: ToolBlock) -> None:
        """The latest completed call carrying a result becomes ctrl+t's target;
        the status block's fold hint follows it."""
        if block.result:
            self._last_detail = block
            self._paint_ribbon()

    def show_notice(self, text: str) -> None:
        self._append(NoticeBlock(text, warn=self._token("warning", "yellow")))

    def show_model(self, name: str | None) -> None:
        """The drive's /model choice; None clears the selection."""
        self._model = name
        self._paint_ribbon()

    def turn_started(self) -> None:
        """A turn opened: the ribbon starts thinking and the clock runs."""
        self._turn_started = time.monotonic()
        self._frame = 0
        self._state = "thinking"
        self._paint_ribbon()

    def tool_started(self, tool: str) -> None:
        """One call began: the ribbon names it; the clock keeps running."""
        self._state = "running"
        self._tool = tool
        self._paint_ribbon()

    def tool_finished(self) -> None:
        """A call settled: back to thinking until the turn ends."""
        self._state = "thinking"
        self._paint_ribbon()

    def turn_finished(self) -> None:
        """The turn ended: ready, and the clock stops."""
        self._turn_started = None
        self._state = "ready"
        self._paint_ribbon()

    def approval_waiting(self) -> None:
        """The approval modal holds the floor."""
        self._state = "waiting"
        self._paint_ribbon()

    def approval_answered(self) -> None:
        """The answer landed: the turn is thinking again."""
        self._state = "thinking"
        self._paint_ribbon()

    def action_toggle_detail(self) -> None:
        """ctrl+t: fold or unfold the latest completed tool result."""
        block = self._last_detail
        if block is not None:
            block.toggle()
            self._paint_ribbon()

    def _tick(self) -> None:
        """Advance the spinner -- ticks no-op unless a turn is running."""
        if self._turn_started is None:
            return
        self._frame = (self._frame + 1) % len(_SPINNER)
        self._paint_ribbon()

    def _paint_ribbon(self) -> None:
        """Repaint the status block under the editor, kimi-style: the slots
        line (model left, turn state right) and, only while one applies, a
        contextual hint line -- the fold hint appears when there is a result
        to fold, and retires with it."""
        right = Text("" if _is_narrow(self.size.width) else self._state_text())
        slots = _two_column(Text(self._model_label()), right)
        hint = self._fold_hint()
        content: Table | Group = slots if hint is None else Group(slots, Text(hint, style="dim"))
        self.query_one("#status", Static).update(content)

    def _fold_hint(self) -> str | None:
        """The ctrl+t hint, only while a completed result can be folded or
        unfolded; nothing else is ever hinted at."""
        block = self._last_detail
        if block is None or not block.result:
            return None
        return "ctrl+t collapse" if block.expanded else "ctrl+t expand"

    def on_resize(self, _event: object) -> None:
        """The ribbon's right side depends on the width; repaint when it changes."""
        self._paint_ribbon()

    def _model_label(self) -> str:
        """The left half: echo, or provider plus the selected config and its
        wire model; with no selection it says so. An unknown config name shows
        verbatim, without a wire model."""
        if self.provider is None:
            return "echo"
        name = self._model
        if name is None:
            return f"{self.provider}  (no model selected)"
        wire = next((model for config, model in self.entries if config == name), "")
        return f"{self.provider}  {name} ({wire})" if wire else f"{self.provider}  {name}"

    def _state_text(self) -> str:
        """The right half: the turn state, with elapsed seconds while it runs."""
        if self._state == "ready":
            return "ready"
        elapsed = self._elapsed()
        if self._state == "running":
            return f"▸ running {self._tool}  {elapsed}"
        if self._state == "waiting":
            return "⚠ waiting for approval"
        return f"{_SPINNER[self._frame]} thinking  {elapsed}"

    def _elapsed(self) -> str:
        """Seconds since TURN_STARTED as mm:ss; 0:00 before the first turn."""
        started = self._turn_started
        seconds = 0 if started is None else int(time.monotonic() - started)
        return f"{seconds // 60}:{seconds % 60:02d}"

    def _tool_block(
        self, tool: str, arguments: str, call: str | None, result: str | None = None
    ) -> ToolBlock:
        """One tool block painted with the app's state colours."""
        return ToolBlock(
            tool,
            arguments,
            call=call,
            result=result,
            accent=self._token("accent", "cyan"),
            ok=self._token("success", "green"),
            error=self._token("error", "red"),
            muted=self._token("text-muted", "dim"),
        )

    def _running_tool(self, call: str | None, tool: str) -> ToolBlock | None:
        """The block a result belongs to: its call id when the event carries
        one, else the last still-running block of the same tool."""
        for block in reversed(self._transcript().children):
            if not isinstance(block, ToolBlock):
                continue
            if call is not None:
                if block.call_id == call:
                    return block
            elif block.tool == tool and block.state == "running":
                return block
        return None

    #: Semantics under NO_COLOR: the glyph and weight carry the meaning that
    #: colour carries elsewhere.
    _NO_COLOR_STYLES: ClassVar[dict[str, str]] = {
        "accent": "bold",
        "success": "",
        "warning": "bold",
        "error": "bold",
        "text-muted": "dim",
    }

    def _token(self, name: str, fallback: str) -> str:
        """One theme colour as a Rich style; the fallback covers themes that
        do not define it, and NO_COLOR swaps every colour for weight."""
        if os.environ.get("NO_COLOR"):
            return self._NO_COLOR_STYLES.get(name, "")
        return self.theme_variables.get(name, fallback)

    def _append(self, block: Static) -> None:
        """Mount one block at the tail and follow it. The prompt's placeholder
        belongs to an empty session, so the first block retires it."""
        log = self._transcript()
        log.mount(block)
        log.scroll_end(animate=False)
        self.query_one(Input).placeholder = ""

    def _transcript(self) -> VerticalScroll:
        return self.query_one("#log", VerticalScroll)


@dataclass(frozen=True, slots=True)
class Front:
    """What the menu knows before the app starts: the active provider, its
    named configs, the switch targets, and every configured provider's names."""

    provider: str | None
    entries: list[tuple[str, str]]
    configured: frozenset[str]
    names: Mapping[str, frozenset[str]]


class ChatUI(Plugin, Gate, Console):
    """The UI plugin: a textual chat front on a tty, line mode everywhere else.

    ``Gate`` and ``Console`` are implemented against whichever front won at
    setup. On a tty that front is a ``ChatApp`` on a daemon thread, joined at
    shutdown; the ``Bridge`` is the only object either side shares. Off a tty,
    ``Gate`` refuses everything -- line mode has no prompt surface, and the
    loop turns a refusal into the call's result text -- while ``Console``
    reads stdin lines in a worker thread (a blocking read must not park the
    loop), reports through ``typer.echo``, and owns the cancel wake the
    drive's watcher awaits.
    """

    provides = ((Gate, "ui"), (Console, "ui"))

    def __init__(self) -> None:
        self._wake = anyio.Event()
        self._bridge: Bridge | None = None
        self._app: ChatApp | None = None
        self._thread: threading.Thread | None = None

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Gate, "ui", self)
        ctx.provide(Console, "ui", self)
        if sys.stdin.isatty() and sys.stdout.isatty():
            await self._start_tui(ctx)
        else:
            self._warn_unconfigured(ctx)
        ctx.subscribe(
            self._render,
            kinds=(
                EventKind.TURN_STARTED,
                EventKind.TOOL_STARTED,
                EventKind.TOOL_FINISHED,
                EventKind.TURN_FINISHED,
            ),
            name="render",
        )

    def _warn_unconfigured(self, ctx: Context) -> None:
        """Line mode with nothing configured: say so on stderr. The echo model
        keeps scripts running, but it must not pass for a real model choice."""
        model = ctx.try_select(Model)
        plugin = cast(Plugin, model) if model is not None else None
        impl = str(plugin.provides[0][1]) if plugin is not None else ""
        front = self._front(impl, load().plugin_config)
        if front.provider is None:
            known = ", ".join(sorted(front.configured))
            if known:
                typer.echo(
                    f"coco: echo model in use; configured providers: {known} —"
                    f" run `coco chat -p {min(front.configured)}` to use one",
                    err=True,
                )
            else:
                typer.echo(
                    "coco: no model provider configured; using the echo model —"
                    " add one with `coco chat` in a terminal",
                    err=True,
                )

    async def _start_tui(self, ctx: Context) -> None:
        """The tty branch: build the bridge, start the app on its own thread."""
        bridge = Bridge()
        await bridge.start()
        model = ctx.try_select(Model)
        plugin = cast(Plugin, model) if model is not None else None
        impl = str(plugin.provides[0][1]) if plugin is not None else ""
        front = self._front(impl, load().plugin_config)
        has_key = {key: ctx.secret(PROVIDERS[key][2]) is not None for key in PROVIDERS}
        app = ChatApp(
            bridge,
            provider=front.provider,
            entries=front.entries,
            configured=front.configured,
            names=front.names,
            presets=self._presets(),
            has_key=has_key,
            open_menu=front.provider is None and not front.configured,
            commands=self._commands(ctx),
        )
        bridge.ask_ui = lambda question: app.call_from_thread(app.ask_approval, question)
        self._bridge = bridge
        self._app = app
        self._thread = threading.Thread(
            target=self._run_app, args=(app, bridge), daemon=True, name="coco-tui"
        )
        self._thread.start()
        ctx.on_shutdown(self._join)

    @staticmethod
    def _commands(ctx: Context) -> list[tuple[str, str]]:
        """The completion catalogue: the front's built-in ``/menu``, the drive's
        built-ins, then every plugin command whose name they do not already
        own -- built-ins win, so a plugin can never shadow them."""
        commands = [
            ("menu", "open the menu"),
            ("model", "switch the model config"),
            ("quit", "leave the session"),
        ]
        caller = getattr(ctx.hook, "commands", None)
        if caller is not None:
            seen = {name for name, _ in commands}
            for batch in caller() or ():
                for command in batch:
                    if command.name not in seen:
                        seen.add(command.name)
                        commands.append((command.name, command.summary))
        return commands

    @staticmethod
    def _front(impl: str, plugin_config: Mapping[str, Any]) -> Front:
        """What the menu needs from the session and the config, before the app
        starts: the provider key, the active provider's named configs, the
        switch targets, and each configured provider's existing config names.

        The provider key is read off the assembled ``Model`` implementation's
        ``provides`` declaration -- the Context contract exposes no profile
        name to a plugin, and that declaration IS the profile's selection
        (``echo``/empty maps to the echo front's ``None``). The pools come
        from each provider's section, parsed by the same ``model_pool`` the
        providers themselves use; a section that is missing or does not
        parse leaves that provider out of ``configured`` -- the menu offers
        it as an add-model row instead of a switch that would fail the next
        assembly. A broken active section lists no model rows rather than
        killing the front.
        """
        provider = None if impl in ("", "echo") else impl
        configured: set[str] = set()
        pools: dict[str, dict[str, Any]] = {}
        for key, (section_name, _, _) in PROVIDERS.items():
            section = plugin_config.get(section_name, {})
            if not isinstance(section, Mapping):
                continue
            try:
                pools[key] = model_pool(section, provider=key)
            except ProviderError:
                continue
            configured.add(key)
        pool = pools.get(provider or "", {})
        entries = [(name, str(entry.get("model", ""))) for name, entry in pool.items()]
        names = {key: frozenset(pool) for key, pool in pools.items()}
        return Front(
            provider=provider,
            entries=entries,
            configured=frozenset(configured),
            names=names,
        )

    @staticmethod
    def _presets() -> list[tuple[str, str, str]]:
        """The providers' static catalogues, read off the discovered plugin
        classes -- discovery imports them without any setup, so a provider that
        is installed but not assembled still lists its models. A catalogue is
        only offered for providers this front knows how to configure
        (``PROVIDERS``); a broken discovery lists none rather than killing the
        front.
        """
        try:
            found = discovery.plugins()
        except CocoError:
            return []
        grouped: dict[str, list[tuple[str, str, str]]] = {}
        for item in found.values():
            cls = item.cls
            if not issubclass(cls, FacadePlugin) or not cls.provides:
                continue
            key = str(cls.provides[0][1])
            if key not in PROVIDERS:
                continue
            grouped.setdefault(key, []).extend(
                (key, preset.model, preset.note) for preset in cls.presets
            )
        return [row for key in sorted(grouped) for row in grouped[key]]

    @staticmethod
    def _run_app(app: ChatApp, bridge: Bridge) -> None:
        """The TUI thread body: textual's own event loop, nothing of ours.

        The Linux driver installs its signal handlers (resize, suspend) from
        wherever ``run`` executes, but ``signal.signal`` only works on the
        main thread -- and the trio session owns it. The shim forwards those
        installs onto the trio loop, so the unmodified driver keeps full
        resize and ctrl+z behaviour; every other caller of ``signal.signal``
        is unaffected (a main-thread call passes straight through).
        """
        real = signal.signal

        def threaded(sig: signal.Signals, handler: Any) -> Any:
            if threading.current_thread() is threading.main_thread():
                return real(sig, handler)
            bridge.run_on_loop(partial(real, sig, handler))
            return None

        signal.signal = threaded
        try:
            app.run()
        finally:
            signal.signal = real

    def _join(self) -> None:
        """End the front: close the bridge, ask the app to leave, wait briefly.

        The polite exit already ran when the user pressed ctrl+d; this is the
        path for every other way the session can end.
        """
        if self._bridge is not None:
            self._bridge.close()
        if self._app is not None:
            with contextlib.suppress(RuntimeError):  # already running down, or gone
                self._app.call_from_thread(self._app.exit)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(2.0)
            if thread.is_alive():
                print("coco: the TUI thread did not stop within 2s")

    def _to_app(self, method: Callable[..., None], *args: object) -> None:
        """Run one app method on the TUI thread; late renders are dropped."""
        app, bridge = self._app, self._bridge
        if app is None or (bridge is not None and bridge.closed()):
            return
        with contextlib.suppress(RuntimeError):  # the app is leaving; drop it
            app.call_from_thread(method, *args)

    async def _render(self, event: Event) -> None:
        """Deliver the turn's flow to whichever front is attached: each tool's
        start and result, then the reply -- the drive's old reply echo lives
        here now. The TUI also gets the ribbon's state per event (thinking,
        running, ready); line mode keeps its plain echo, no state."""
        detail = event.detail or {}
        tool_line = event.kind in (EventKind.TOOL_STARTED, EventKind.TOOL_FINISHED)
        if self._app is not None:
            if event.kind is EventKind.TURN_STARTED:
                self._to_app(self._app.turn_started)
            elif tool_line:
                self._to_app(self._app.show_tool, detail)
                if event.kind is EventKind.TOOL_STARTED:
                    self._to_app(self._app.tool_started, detail["tool"])
                else:
                    self._to_app(self._app.tool_finished)
            else:
                self._to_app(self._app.show_assistant, detail["reply"])
                self._to_app(self._app.turn_finished)
            return
        if tool_line:
            if event.kind is EventKind.TOOL_STARTED:
                typer.echo(f"● {detail['tool']} {detail['args']}")
            else:
                typer.echo(f"  └ {detail['result']}")
        elif event.kind is EventKind.TURN_FINISHED:
            typer.echo(detail["reply"])

    @property
    def restart_profile(self) -> str | None:
        """The profile the cli restart loop should come back with: the bridge's
        value, read after the session has unwound; ``None`` in line mode, where
        no restart channel exists."""
        bridge = self._bridge
        return bridge.restart_profile if bridge is not None else None

    @property
    def restart_model(self) -> str | None:
        """The model config the restart selected, if any; ``None`` in line mode
        or when the request named none."""
        bridge = self._bridge
        return bridge.restart_model if bridge is not None else None

    async def receive(self) -> str | None:
        """The next line, or ``None`` at EOF / a closed front.

        Line mode's read blocks, so it runs in a worker thread: the loop stays
        free for the bus dispatcher and the turn while the user thinks.
        """
        if self._bridge is not None:
            return await self._bridge.receive()
        line = await anyio.to_thread.run_sync(sys.stdin.readline)
        return line or None

    def request_cancel(self) -> None:
        """Flag the cancel and wake the watcher; harmless when no turn runs."""
        if self._bridge is not None:
            self._bridge.cancel()
        else:
            self._wake.set()

    async def wait_cancel(self) -> None:
        """Block until :meth:`request_cancel` fires, then re-arm so the next
        turn gets a fresh wake. In line mode Ctrl-C never travels this channel:
        it arrives as the process's SIGINT inside the nursery, and the cli
        unwraps it there.
        """
        if self._bridge is not None:
            await self._bridge.wait_cancel()
            return
        await self._wake.wait()
        self._wake = anyio.Event()

    def report(self, text: str) -> None:
        """One out-of-band line; rendering is the frontend's, not the drive's."""
        if self._app is not None:
            self._to_app(self._app.show_notice, text)
        else:
            typer.echo(text)

    def set_model(self, name: str | None) -> None:
        """The drive's active named config; None clears the selection."""
        if self._app is not None:
            self._to_app(self._app.show_model, name)
        else:
            typer.echo(f"model -> {name or '(no model selected)'}")

    def open_menu(self) -> None:
        """Open the front's menu; line mode has no panel to open, so it says
        the menu is a terminal feature instead."""
        if self._app is not None:
            self._to_app(self._app.toggle_menu)
        else:
            typer.echo(
                "coco: the menu needs the terminal front; edit config or run"
                " `coco chat` in a terminal"
            )

    async def ask(self, tool: str, preview: str) -> bool:
        """One approval. The tty front asks its modal; line mode has no prompt
        surface, so nothing can be approved interactively -- the loop turns
        the refusal into the call's result text."""
        if self._bridge is not None:
            return await self._bridge.ask(preview)
        return False
