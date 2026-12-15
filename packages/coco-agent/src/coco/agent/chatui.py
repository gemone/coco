"""The chat front plugin: the UI contract and its two entries.

``ChatUI`` is the plugin the drive injects as ``Gate`` and ``Console``: a
textual chat front on a tty (``AgentUI``) and stdin/stdout line mode
everywhere else (``LineUI``). The textual application itself lives in
:mod:`coco.agent.tui`; this module imports it lazily, on the first ``AgentUI``
start, so ``coco chat`` and every command that never opens the TUI pay none of
textual's import cost.
"""

from __future__ import annotations

import contextlib
import json
import signal
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import anyio
import typer
from coco.agent import state
lazy from coco.agent import keymap, statusbar
from coco.agent.bridge import Bridge, Intent
from coco.agent.capabilities import Console, Gate
from coco.agent.catalogue import CatalogueError, choices
from coco.agent.panels import APPROVAL, MODEL, _turn_count
from coco.api import (
    Panel,
    PanelSpec,
    PanelView,
    PromptHistory,
    SessionInfo,
    ToolView,
    UiSpec,
)
from coco.api.context import Context
from coco.api.errors import CocoError
from coco.api.models import Event, EventKind, Message
from coco.api.plugin import Plugin
from coco.core.config import load

if TYPE_CHECKING:
    from coco.agent.tui import ChatApp
    from textual.binding import BindingType

# PEP 810: the textual app is loaded the first time an AgentUI starts one;
# the module (not the class) is bound, so a patched ``tui.ChatApp`` is still seen.
lazy import coco.agent.tui as _tui

#: The front contract: the automatic tty probe, the TUI-only entry, and the
#: print entry.
FrontMode = Literal["auto", "tui", "line"]

#: The refusal ``coco agent`` prints without a terminal. The CLI's pre-check
#: and the plugin's tty gate share it so both paths say the same thing.
NEEDS_TERMINAL = "coco agent needs a terminal; use `coco chat` for line mode"


def _labels() -> dict[str, str]:
    """The catalogue's ribbon labels by selection id, read from configuration
    now: the panel reads the catalogue itself, so the front only keeps what
    the ribbon names."""
    config = load()
    return {choice.selection: choice.label for choice in choices(config.plugin_config)}


def session_list(infos: Sequence[SessionInfo]) -> str:
    """The line-mode session list: one numbered row per saved session, with
    the ids the ``/sessions <id>`` switch needs to name."""
    if not infos:
        return "no saved sessions"
    return "\n".join(
        f"{n}. {info.id}  {info.title} ({_turn_count(info.turns)})" for n, info in enumerate(infos, 1)
    )


def _view_arguments(args: str) -> dict[str, Any]:
    """The call's arguments as the view hook receives them: the parsed
    mapping, empty when the clipped JSON does not parse or is not an object."""
    try:
        parsed = json.loads(args)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


@dataclass(frozen=True, slots=True)
class Front:
    """What the front knows before the app starts: every selectable model's
    ribbon label by selection id, the remembered selection, and the panel
    that takes the first surface when nothing is selected.

    ``error`` carries a catalogue that failed to parse: the front still starts
    -- with no labels -- and reports why instead of dying at setup. ``notice``
    carries a remembered selection that no longer resolves, so it is shown at
    mount instead of racing the app loop.
    """

    labels: Mapping[str, str]
    selection: str | None
    open_panel: str | None
    error: str | None = None
    notice: str | None = None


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

    ``front`` names the entry's contract: ``"tui"`` requires a terminal and
    refuses to start without one, ``"line"`` never starts the TUI, and
    ``"auto"`` keeps the tty probe. The ``coco agent`` and ``coco chat``
    commands inject the two fixed-front subclasses; ``ChatUI`` itself stays
    automatic for direct use and tests.
    """

    provides = ((Gate, "ui"), (Console, "ui"))

    #: ``"auto"``, ``"tui"`` or ``"line"``; see the class docstring.
    front: ClassVar[FrontMode] = "auto"

    #: Whether stdout carries only each turn's authoritative reply (the print
    #: front's ``--final-only``); :class:`LineUI`'s constructor sets it, every
    #: other front keeps it off.
    final_only: bool = False

    def __init__(self) -> None:
        self._wake = anyio.Event()
        self._bridge: Bridge | None = None
        self._app: ChatApp | None = None
        self._thread: threading.Thread | None = None
        #: Set on the app thread once mounted; front calls that arrive while
        #: the app is still starting (a resumed session's replay) queue here
        #: and flush on mount instead of being dropped by a suppressed
        #: ``call_from_thread``.
        self._ready = threading.Event()
        self._pending: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        #: Whether the current model call has streamed in line mode.
        self._streamed = False
        #: The TUI's binding list; ``setup`` replaces it with ``keymap.yaml``'s
        #: overrides. Line mode never uses it.
        self._bindings: list[BindingType] = []
        #: Tools the operator allowed for the rest of the run ("always"), so
        #: the gate stops asking about them.
        self._always: set[str] = set()
        #: The bar's segment layout; ``setup`` replaces it with ``status.yaml``'s
        #: sides. Line mode never uses it.
        self._status: tuple[tuple[str, ...], tuple[str, ...]] = statusbar.DEFAULTS
        #: The ``tool_view`` relay, captured at setup once the spec is declared;
        #: None when the front never got a context that carries hooks.
        self._tool_view: Callable[..., Sequence[ToolView | None]] | None = None
        #: The setup context the panel server and the gate's ask read the
        #: panel registry through; loop-bound, touched on the trio thread only.
        self._ctx: Context | None = None
        #: The panel names a clash was already reported under.
        self._clashes: set[str] = set()
        #: The failure signatures already reported for the view relay, so a
        #: broken contributor reports once -- not once per tool event.
        self._view_failures: set[str] = set()

    async def setup(self, ctx: Context) -> None:
        # The specs come first, so the extension points exist before any event
        # flows -- with or without a contributor -- and the relay captured
        # here already sees every implementation registered later. The panel
        # registry is read per request instead, never captured.
        ctx.register_hookspecs(UiSpec)
        ctx.register_hookspecs(PanelSpec)
        self._ctx = ctx
        self._tool_view = getattr(ctx.hook, "tool_view", None)
        ctx.provide(Gate, "ui", self)
        ctx.provide(Console, "ui", self)
        front = self._front()
        if self._use_tui():
            await self._start_tui(ctx, front)
        else:
            self._line_notice(front)
        ctx.subscribe(
            self._render,
            kinds=(
                EventKind.TURN_STARTED,
                EventKind.ASSISTANT_REASONING,
                EventKind.ASSISTANT_DELTA,
                EventKind.ASSISTANT_FINISHED,
                EventKind.TOOL_STARTED,
                EventKind.TOOL_FINISHED,
                EventKind.REVIEW,
                EventKind.TURN_FINISHED,
            ),
            # Streaming multiplies the per-turn event count; the mailbox bound
            # leaves room for a burst without ever filling.
            capacity=1024,
            name="render",
        )

    def _use_tui(self) -> bool:
        """Whether this plugin starts the TUI.

        ``coco agent`` declares ``front = "tui"``: without a terminal it fails
        loud, pointing at the print entry, instead of silently degrading into
        a mode the user did not ask for. ``coco chat`` declares ``"line"`` and
        never probes the terminal. The automatic default keeps the historical
        behavior for direct use.
        """
        if self.front == "line":
            return False
        tty = sys.stdin.isatty() and sys.stdout.isatty()
        if self.front == "tui" and not tty:
            raise CocoError(NEEDS_TERMINAL)
        return tty

    @staticmethod
    def _line_notice(front: Front) -> None:
        """Line mode has no menu: name the selection command, or why the
        catalogue could not be read. The menu itself stays terminal-only."""
        if front.notice is not None:
            typer.echo(f"coco: {front.notice}", err=True)
        elif front.error is not None:
            typer.echo(f"coco: {front.error}", err=True)
        elif front.selection is None:
            typer.echo(
                "coco: no model selected; use `/model <provider>/<model>` (the menu needs a terminal)",
                err=True,
            )

    async def _start_tui(self, ctx: Context, front: Front) -> None:
        """The tty branch: build the bridge, start the app on its own thread
        and the panel server on the loop's."""
        # The TUI's own configuration: reading it here keeps textual (the
        # keymap's Binding) out of line mode's import graph.
        self._bindings, problems = keymap.read()
        for problem in problems:
            typer.echo(f"coco: {problem}", err=True)
        left, right, problems = statusbar.read()
        for problem in problems:
            typer.echo(f"coco: {problem}", err=True)
        self._status = (left, right)
        bridge = Bridge()
        await bridge.start()
        plugin = ctx.try_select(PromptHistory)
        app = _tui.ChatApp.configured(self._bindings)(
            bridge,
            labels=front.labels,
            selection=front.selection,
            open_panel=front.open_panel,
            commands=self._commands(ctx),
            notice=front.notice or front.error,
            history_of=plugin.current if plugin is not None else None,
            on_history=plugin.append if plugin is not None else None,
            status=self._status,
            on_ready=self._on_app_ready,
        )
        bridge.ask_ui = self._ask_ui
        self._bridge = bridge
        self._app = app
        ctx.task(self._serve(ctx, bridge, app))
        self._thread = threading.Thread(
            target=self._run_app, args=(app, bridge), daemon=True, name="coco-tui"
        )
        self._thread.start()
        ctx.on_shutdown(self._join)

    def _ask_ui(self, question: str) -> None:
        """The gate's question, posted from the loop's thread: the approval
        panel's view for it, shown on the app thread.

        With no view -- the profile contributes no approval panel, or its
        ``open`` failed, which is reported -- the ask resolves as refused
        here and now. A missing panel must not park the gate on a bar that
        never came: the call is denied, the turn goes on, and the notice
        says why.
        """
        view = self._open_panel(APPROVAL, question)
        app = self._app
        if view is None:
            self.report(f"(no {APPROVAL!r} panel in this profile: refusing)")
            if self._bridge is not None:
                self._bridge.answer(False)
            return
        if app is not None:
            self._to_app(app.show_panel, APPROVAL, view)

    def _panel(self, name: str) -> Panel | None:
        """The panel a contributor addressed ``name``, or None.

        The registry is read fresh on every call -- the hook answers with
        what is registered now, so setup order is nobody's problem -- and the
        first panel under the name wins; a second is a clash, reported once
        per name. A contributor whose ``panels`` raises is reported and goes
        without: a broken plugin never costs the front its other panels.
        """
        ctx = self._ctx
        if ctx is None:
            return None
        caller = getattr(ctx.hook, "panels", None)
        if caller is None:
            return None
        try:
            found = [panel for batch in caller() or () for panel in batch]
            matching = [panel for panel in found if panel.name == name]
        except Exception as exc:  # panels are display only; they fail open
            self.report(f"(panels failed: {exc})")
            return None
        if not matching:
            return None
        if len(matching) > 1 and name not in self._clashes:
            self._clashes.add(name)
            self.report(f"(two panels named {name!r}: the first delivered wins)")
        return matching[0]

    def _open_panel(self, name: str, payload: str | None = None) -> PanelView | None:
        """A panel's first view, or None when the front goes without one: no
        plugin contributes a panel under the name, or the panel's ``open``
        raised -- reported, as a broken view is, so a broken panel never
        stops the front."""
        panel = self._panel(name)
        ctx = self._ctx
        if panel is None or ctx is None:
            return None
        try:
            return panel.open(ctx, payload)
        except Exception as exc:
            self.report(f"(panel {name!r} failed to open: {exc})")
            return None

    async def _serve(self, ctx: Context, bridge: Bridge, app: ChatApp) -> None:
        """The panel server, on the loop's thread: every intent the front
        queued -- an open, a submission -- is answered here, where the
        context is live and a panel's ``submit`` may await, and the outcome
        crosses back to the app as a view, a close or a notice. ``None`` from
        the bridge ends the loop: the front closed. A failure inside one
        intent closes the panel, is reported, and the server goes on -- an
        unhandled one would reach the driver's task group, so nothing here
        may raise."""
        while True:
            intent = await bridge.next_intent()
            if intent is None:
                return
            try:
                await self._handle(intent, ctx, bridge, app)
            except Exception as exc:  # a panel is display only; it must not stop the front
                self._to_app(app.close_panel)
                self.report(f"(panel {intent.name!r} failed: {exc})")

    async def _handle(self, intent: Intent, ctx: Context, bridge: Bridge, app: ChatApp) -> None:
        """One intent. An open shows the panel's first view -- with the
        opener's payload, a string when it carried one -- or says the profile
        has none. A submission hands the value to the panel with the bridge as
        its host, and the panel's answer decides what follows: a string
        closes the panel and reports, a view re-renders the panel in place,
        ``None`` closes it silently."""
        name = intent.name
        if intent.action == "open":
            payload = intent.value if isinstance(intent.value, str) else None
            view = self._open_panel(name, payload)
            if view is None:
                self.report(f"(no panel {name!r} in this profile)")
            else:
                self._to_app(app.show_panel, name, view)
            return
        panel = self._panel(name)
        value = intent.value
        if panel is None:
            self._to_app(app.close_panel)
            self.report(f"(no panel {name!r} in this profile)")
        elif not isinstance(value, (str, Mapping)):
            self._to_app(app.close_panel)
            self.report(f"(panel {name!r}: a submission is a string or a form, not {type(value).__name__})")
        elif isinstance(result := await panel.submit(ctx, value, bridge), str):
            self._to_app(app.close_panel)
            self.report(result)
        elif isinstance(result, PanelView):
            self._to_app(app.show_panel, name, result)
        else:
            self._to_app(app.close_panel)

    @staticmethod
    def _commands(ctx: Context) -> list[tuple[str, str]]:
        """The completion catalogue: the front's bare ``/model`` entry, the
        drive's built-ins, then every plugin command whose name they do not
        already own -- built-ins win, so a plugin can never shadow them."""
        commands = [
            ("model", "switch the model, or pick one"),
            ("profile", "switch the active profile (restarts the session)"),
            ("changes", "review the files changed this turn"),
            ("reload", "reload config and credentials"),
            ("new", "start a fresh session"),
            ("sessions", "list, switch or start saved sessions"),
            ("compact", "fold old turns into a summary"),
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
    def _front() -> Front:
        """What the front needs before the app starts: the catalogue's labels
        read from configuration, and the remembered selection when the
        catalogue still resolves it.

        A catalogue that does not parse leaves the labels empty and carries
        its error instead of killing setup. A stale remembered selection is
        dropped and carried as a notice; a missing or malformed state file is
        simply no selection. No selection opens the model panel as the
        session's first surface -- its add form is the way out of an empty or
        a broken configuration.
        """
        error = None
        try:
            labels = _labels()
        except CatalogueError as exc:
            error = f"cannot read the model catalogue: {exc}"
            labels = {}
        selection = state.read_selection()
        notice = None
        if error is not None:
            # The catalogue is unreadable: show the error and the add path,
            # and leave the remembered selection for the drive to keep.
            selection = None
        elif selection is not None and selection not in labels:
            notice = f"last model {selection!r} is not configured; run /model <provider>/<model>"
            selection = None
        return Front(
            labels=labels,
            selection=selection,
            open_panel=None if selection is not None else MODEL,
            error=error,
            notice=notice,
        )

    def _on_app_ready(self) -> None:
        """The app thread's mount hook: open the gate and flush what queued
        while the loop was starting. Runs on the TUI thread."""
        self._ready.set()
        pending, self._pending = self._pending, []
        for method, args in pending:
            method(*args)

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

        The quit action already closed the bridge and left; this is the path
        for every other way the session can end.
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
        """Run one app method on the TUI thread.

        Calls that arrive before the app mounts (a resumed session's replay,
        a startup notice) queue and flush on mount; calls that arrive after
        the app is leaving are dropped.
        """
        app, bridge = self._app, self._bridge
        if app is None or (bridge is not None and bridge.closed()):
            return
        if not self._ready.is_set():
            self._pending.append((method, args))
            return
        with contextlib.suppress(RuntimeError):  # the app is leaving; drop it
            app.call_from_thread(method, *args)

    async def _render(self, event: Event) -> None:
        """Deliver the turn's flow to whichever front is attached: streamed
        reasoning and body fragments, each model call's finish and its token
        accounting, tool starts and results, and the turn boundaries. The reply arrives as deltas and
        is pinned by ``ASSISTANT_FINISHED``; ``TURN_FINISHED`` only stops the
        ribbon. The TUI takes the ribbon's state per event (thinking, running,
        ready) and shows reasoning as a dim thinking block; line mode streams
        only the body deltas to stdout and closes the line once per call.
        With ``final_only`` line mode holds stdout to one block per turn --
        exactly ``TURN_FINISHED``'s reply -- and reasoning, deltas and the
        per-call finish are suppressed; diagnostics keep to stderr."""
        detail = event.detail or {}
        tool_line = event.kind in (EventKind.TOOL_STARTED, EventKind.TOOL_FINISHED)
        if self._app is not None:
            if event.kind is EventKind.TURN_STARTED:
                self._to_app(self._app.turn_started)
            elif event.kind is EventKind.ASSISTANT_REASONING:
                self._to_app(self._app.show_reasoning, detail["text"])
            elif event.kind is EventKind.ASSISTANT_DELTA:
                self._to_app(self._app.show_delta, detail["text"])
            elif event.kind is EventKind.ASSISTANT_FINISHED:
                self._to_app(self._app.finish_assistant, detail["reply"])
                self._to_app(self._app.show_usage, detail)
            elif event.kind is EventKind.REVIEW:
                self._to_app(self._app.show_review, detail["text"])
            elif tool_line:
                self._to_app(self._app.show_tool, detail, self._tool_view_of(detail))
                if event.kind is EventKind.TOOL_STARTED:
                    self._to_app(self._app.tool_started, detail["tool"])
                else:
                    self._to_app(self._app.tool_finished)
            else:
                self._to_app(self._app.turn_finished)
            return
        if event.kind is EventKind.TURN_STARTED:
            self._streamed = False
        elif event.kind is EventKind.ASSISTANT_DELTA:
            if not self.final_only:
                typer.echo(detail["text"], nl=False)
                self._streamed = True
        elif event.kind is EventKind.ASSISTANT_FINISHED:
            if not self.final_only:
                if self._streamed:
                    typer.echo()
                elif detail["reply"]:
                    typer.echo(detail["reply"])
                self._streamed = False
        elif tool_line:
            if event.kind is EventKind.TOOL_STARTED:
                typer.echo(f"● {detail['tool']} {detail['args']}", err=True)
            else:
                typer.echo(f"  └ {detail['result']}", err=True)
        elif event.kind is EventKind.REVIEW:
            typer.echo(detail["text"], err=True)
        elif event.kind is EventKind.TURN_FINISHED and self.final_only and detail.get("reply"):
            # ``--final-only``: stdout carries exactly this -- the turn's
            # authoritative reply -- and nothing streamed before it; an empty
            # reply (a failed or cancelled turn) prints nothing.
            typer.echo(detail["reply"])
        # The default keeps ``TURN_FINISHED`` silent -- the reply already
        # streamed or landed -- and reasoning has no line-mode branch:
        # thinking stays off stdout in either mode.

    def _tool_view_of(self, detail: Mapping[str, str]) -> ToolView | None:
        """The view the contributors give this tool event, or None for the
        generic rail.

        The relay is first non-``None`` wins over what pluggy delivers. It
        runs here, on the loop's thread, and the frozen view crosses to the
        app thread beside the event. A contributor that raises is reported
        once per failure signature -- ``tool: message`` -- and thereafter the
        call renders generic silently: the display layer fails open, so a
        broken view never costs the rail its line. A duration that does not
        parse is simply absent.
        """
        caller = self._tool_view
        if caller is None:
            return None
        tool = detail.get("tool", "")
        try:
            duration = float(detail["duration"])
        except (KeyError, ValueError):
            duration = None
        try:
            relay = caller(
                tool=tool,
                arguments=_view_arguments(detail.get("args", "")),
                result=detail.get("result"),
                duration=duration,
            )
        except Exception as exc:  # a view is display only; it must not stop the front
            signature = f"{tool}: {exc}"
            if signature not in self._view_failures:
                self._view_failures.add(signature)
                self.report(f"(tool view for {tool} failed: {exc})")
            return None
        for view in relay:
            if view is not None:
                return view
        return None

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
            # Line mode keeps stdout for the reply: out-of-band reports ride
            # stderr so `coco chat > out` stays pipe-clean.
            typer.echo(text, err=True)

    def set_model(self, selection: str | None) -> None:
        """The drive's active ``provider/model`` selection; None clears it."""
        if self._app is not None:
            self._to_app(self._app.show_model, selection)
        elif selection is None:
            typer.echo("(no model selected)", err=True)
        else:
            typer.echo(f"model -> {selection}", err=True)

    def set_review(self, enabled: bool) -> None:
        """The drive's review guard state: the tty front badges it in the
        status row. Line mode has no status row and does nothing."""
        if self._app is not None:
            self._to_app(self._app.set_review, enabled)

    def refresh_models(self) -> None:
        """The drive's configuration changed: re-read the catalogue's labels
        here and hand them to the app, which repaints the ribbon; the menu
        reads the catalogue itself when it next opens. A catalogue that no
        longer parses is reported and the old labels stay. Line mode has no
        ribbon and does nothing."""
        if self._app is None:
            return
        try:
            labels = _labels()
        except (CatalogueError, CocoError) as exc:
            self.report(f"cannot reload models: {exc}")
            return
        self._to_app(self._app.set_model_labels, labels)

    def load_history(self, messages: Sequence[Message]) -> None:
        """Replay a loaded session onto the front; line mode has no transcript
        to clear, so it does nothing there."""
        if self._app is not None:
            self._to_app(self._app.load_history, list(messages))

    def open_panel(self, name: str) -> bool:
        """Open a contributed panel by name -- the drive's entry, called on
        the loop's thread: a bare ``/sessions`` asks for the sessions panel.

        The panel's first view resolves here, where the context is live and
        the store the panel lists is touched on its own thread, and crosses
        straight to the app: no bridge hop, the hop the app's own requests
        take through the panel server. No panel under the name is a notice
        and nothing mounted. The answer is whether this front has a panel
        surface at all: line mode has none, and the drive falls back to its
        numbered list.
        """
        app = self._app
        if app is None:
            return False
        view = self._open_panel(name)
        if view is None:
            self.report(f"(no panel {name!r} in this profile)")
        else:
            self._to_app(app.show_panel, name, view)
        return True

    async def ask(self, tool: str, preview: str) -> bool:
        """One approval. The tty front asks its approval panel; line mode has
        no prompt surface, so nothing can be approved interactively -- the
        loop turns the refusal into the call's result text. An ``always``
        answer remembers the tool and approves it silently for the rest of the
        run."""
        if tool in self._always:
            return True
        if self._bridge is not None:
            if not await self._bridge.ask(preview):
                return False
            if self._bridge.take_always():
                self._always.add(tool)
            return True
        return False


class AgentUI(ChatUI):
    """The ``coco agent`` front: the TUI, and only the TUI."""

    front: ClassVar[FrontMode] = "tui"


class LineUI(ChatUI):
    """The ``coco chat`` front: stdin lines and plain output, never the TUI.

    With ``final_only`` stdout carries only the authoritative per-turn reply,
    written exactly once at each ``TURN_FINISHED``; reasoning and deltas are
    suppressed and status, tool and review lines keep to stderr -- the mode a
    machine driver reads.
    """

    front: ClassVar[FrontMode] = "line"

    def __init__(self, *, final_only: bool = False) -> None:
        super().__init__()
        self.final_only = final_only
