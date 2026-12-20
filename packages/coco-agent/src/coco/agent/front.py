"""The front kernel shared by the TUI, line mode and the Flet GUI.

A front is the interactive (or line-mode) side of the agent: it provides
``Gate`` and ``Console``, renders the drive's display events, hosts the
contributed panels and routes the operator's answers back over the bridge.
Everything that does not need a particular widget toolkit lives here: the
startup snapshot, the command catalogue, the tool-view relay, the panel
registry and server, the approval seat and its ``always`` memory, the
event-to-view dispatch, and the thread handoff. A front subclass supplies
the toolkit's host object and how calls cross onto its thread.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import anyio
import typer
from coco.agent import state
from coco.agent.bridge import Bridge, Intent
from coco.agent.catalogue import CatalogueError, choices
from coco.agent.panels import APPROVAL, MODEL, _turn_count
from coco.api import (
    Console,
    Gate,
    Panel,
    PanelSpec,
    PanelView,
    SessionInfo,
    ToolView,
    UiSpec,
)
from coco.api.context import Context
from coco.api.errors import CocoError
from coco.api.models import Event, EventKind, Message
from coco.api.plugin import Plugin
from coco.core.config import load

#: The front contract: the automatic tty probe, the TUI-only entry, the GUI
#: entry and the print entry.
FrontMode = Literal["auto", "tui", "gui", "line"]


def _catalogue(ctx: Context | None = None) -> tuple[Any, ...]:
    """The configured model choices, read from the assembly's config root."""
    root = None
    if ctx is not None and getattr(ctx, "project", None) is not None:
        root = getattr(ctx, "root", None)
    config = load() if root is None else load(root)
    return tuple(choices(config.plugin_config))


def _labels(ctx: Context | None = None) -> dict[str, str]:
    """The catalogue's ribbon labels by selection id, read from configuration
    now: the panel reads the catalogue itself, so the front only keeps what
    the ribbon names.

    With an assembly context naming a project, the project layer is read from
    that project's root rather than the process cwd."""
    return {choice.selection: choice.label for choice in _catalogue(ctx)}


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
    context_window: int | None = None


def event_actions(
    event: Event, resolve_view: Callable[[Mapping[str, str]], ToolView | None]
) -> list[tuple[str, tuple[Any, ...]]]:
    """The view calls one drive event turns into, in order.

    The TUI and GUI share this mapping: the same event produces the same
    sequence of semantic calls on the host object. Line mode keeps its own
    stdout translation because it prints rather than draws.
    """
    detail = event.detail or {}
    tool_line = event.kind in (EventKind.TOOL_STARTED, EventKind.TOOL_FINISHED)
    if event.kind is EventKind.TURN_STARTED:
        return [("turn_started", ())]
    if event.kind is EventKind.ASSISTANT_REASONING:
        return [("show_reasoning", (detail["text"],))]
    if event.kind is EventKind.ASSISTANT_DELTA:
        return [("show_delta", (detail["text"],))]
    if event.kind is EventKind.ASSISTANT_FINISHED:
        return [
            ("finish_assistant", (detail["reply"],)),
            ("show_usage", (detail,)),
        ]
    if event.kind is EventKind.REVIEW:
        return [("show_review", (detail["text"],))]
    if tool_line:
        calls: list[tuple[str, tuple[Any, ...]]] = [
            ("show_tool", (detail, resolve_view(detail))),
        ]
        if event.kind is EventKind.TOOL_STARTED:
            calls.append(("tool_started", (detail["tool"],)))
        else:
            calls.append(("tool_finished", ()))
        return calls
    return [("turn_finished", ())]


class FrontHost(Plugin):
    """The toolkit-neutral front: provides ``Gate``/``Console`` and the
    panel server, dispatches events to a host object, and crosses calls onto
    the host's thread. Widgets and event loops belong to subclasses."""

    provides = ((Gate, "ui"), (Console, "ui"))

    #: Whether the front keeps a live session (TUI, GUI) or is line mode.
    interactive: bool = True

    #: The front identifier used by configuration and capabilities.
    front: ClassVar[FrontMode] = "auto"

    def __init__(self) -> None:
        self._wake = anyio.Event()
        self._bridge: Bridge | None = None
        self._app: Any = None
        self._thread: threading.Thread | None = None
        #: Set on the app thread once mounted; front calls that arrive while
        #: the app is still starting (a resumed session's replay) queue here
        #: and flush on mount instead of being dropped.
        self._ready = threading.Event()
        self._pending: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        #: Tools the operator allowed for the rest of the session ("always"),
        #: keyed by ``(session, tool)`` so a switch to another conversation
        #: asks again instead of inheriting the previous session's grant.
        self._always: set[tuple[str, str]] = set()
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
        await self._start(ctx)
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

    # -- subclass seams -----------------------------------------------------

    async def _start(self, ctx: Context) -> None:
        raise NotImplementedError

    async def _on_event(self, event: Event) -> None:
        raise NotImplementedError

    async def _render(self, event: Event) -> None:
        await self._on_event(event)

    def _post_to_app(self, method: Callable[..., None], *args: object) -> None:
        """Deliver one call onto the host's thread. Subclasses override."""
        raise NotImplementedError

    async def _read_stdin_line(self) -> str | None:
        """Read one line in line mode; only reached when no bridge exists."""
        line = await anyio.to_thread.run_sync(sys.stdin.readline)
        return line or None

    # -- host-thread handoff ------------------------------------------------

    def _on_app_ready(self) -> None:
        """The app thread's mount hook: open the gate and flush what queued
        while the loop was starting. Runs on the app thread."""
        self._ready.set()
        pending, self._pending = self._pending, []
        for method, args in pending:
            method(*args)

    def _to_app(self, method: Callable[..., None], *args: object) -> None:
        """Run one app method on the app thread.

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
        self._post_to_app(method, *args)

    # -- panels -------------------------------------------------------------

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

    async def _serve(self, ctx: Context, bridge: Bridge, app: Any = None) -> None:
        """The panel server, on the loop's thread: every intent the front
        queued -- an open, a submission -- is answered here, where the
        context is live and a panel's ``submit`` may await, and the outcome
        crosses back to the app as a view, a close or a notice. ``None`` from
        the bridge ends the loop: the front closed. A failure inside one
        intent closes the panel, is reported, and the server goes on -- an
        unhandled one would reach the driver's task group, so nothing here
        may raise."""
        target = app if app is not None else self._app
        while True:
            intent = await bridge.next_intent()
            if intent is None:
                return
            try:
                await self._handle(intent, ctx, bridge, target)
            except Exception as exc:  # a panel is display only; it must not stop the front
                if target is not None:
                    self._to_app(target.close_panel)
                self.report(f"(panel {intent.name!r} failed: {exc})")

    async def _handle(
        self, intent: Intent, ctx: Context, bridge: Bridge, app: Any = None
    ) -> None:
        """One intent. An open shows the panel's first view -- with the
        opener's payload, a string when it carried one -- or says the profile
        has none. A submission hands the value to the panel with the bridge as
        its host, and the panel's answer decides what follows: a string
        closes the panel and reports, a view re-renders the panel in place,
        ``None`` closes it silently."""
        target = app if app is not None else self._app
        name = intent.name
        if intent.action == "open":
            payload = intent.value if isinstance(intent.value, str) else None
            view = self._open_panel(name, payload)
            if view is None:
                self.report(f"(no panel {name!r} in this profile)")
            elif target is not None:
                self._to_app(target.show_panel, name, view)
            return
        panel = self._panel(name)
        value = intent.value
        if panel is None:
            if target is not None:
                self._to_app(target.close_panel)
            self.report(f"(no panel {name!r} in this profile)")
        elif not isinstance(value, (str, Mapping)):
            if target is not None:
                self._to_app(target.close_panel)
            self.report(
                f"(panel {name!r}: a submission is a string or a form, not {type(value).__name__})"
            )
        elif isinstance(result := await panel.submit(ctx, value, bridge), str):
            if target is not None:
                self._to_app(target.close_panel)
            self.report(result)
        elif isinstance(result, PanelView):
            if target is not None:
                self._to_app(target.show_panel, name, result)
        elif target is not None:
            self._to_app(target.close_panel)

    # -- startup snapshot and commands -------------------------------------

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
    def _front(ctx: Context | None = None) -> Front:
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
        found: tuple[Any, ...] = ()
        try:
            found = _catalogue(ctx)
            labels = {choice.selection: choice.label for choice in found}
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
        context_window: int | None = None
        if selection is not None:
            for choice in found:
                if choice.selection != selection:
                    continue
                window = choice.meta.get("context_window")
                if (
                    isinstance(window, int)
                    and not isinstance(window, bool)
                    and window > 0
                ):
                    context_window = window
                break
        return Front(
            labels=labels,
            selection=selection,
            open_panel=None if selection is not None else MODEL,
            error=error,
            notice=notice,
            context_window=context_window,
        )

    # -- tool-view relay ----------------------------------------------------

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

    # -- Console / Gate -----------------------------------------------------

    async def receive(self) -> str | None:
        """The next line, or ``None`` at EOF / a closed front.

        Line mode's read blocks, so it runs in a worker thread: the loop stays
        free for the bus dispatcher and the turn while the user thinks.
        """
        if self._bridge is not None:
            return await self._bridge.receive()
        return await self._read_stdin_line()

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
            labels = _labels(self._ctx)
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

    def _always_session(self) -> str:
        """Session scope for ``always`` grants; single-session fronts use ""."""
        return ""

    async def ask(self, tool: str, preview: str) -> bool:
        """One approval. The tty front asks its approval panel; line mode has
        no prompt surface, so nothing can be approved interactively -- the
        loop turns the refusal into the call's result text. An ``always``
        answer remembers the tool for this session and approves it silently
        for the rest of that session."""
        scope = (self._always_session(), tool)
        if scope in self._always:
            return True
        if self._bridge is not None:
            if not await self._bridge.ask(preview):
                return False
            if self._bridge.take_always():
                self._always.add(scope)
            return True
        return False
