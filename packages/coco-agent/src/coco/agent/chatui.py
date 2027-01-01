"""The chat front plugin: the resource front and its two entries.

``ChatUI`` is the plugin the drive injects: a textual chat front on a tty
(``AgentUI``) and stdin/stdout line mode everywhere else (``LineUI``). It
provides the resource front marker, and line mode provides the internal
approval seat that refuses prompts without a surface. The textual application
itself lives in :mod:`coco.agent.tui`; this module imports it lazily, on the
first ``AgentUI`` start, so ``coco chat`` and every command that never opens
the TUI pay none of textual's import cost.
"""

from __future__ import annotations

import contextlib
import signal
import sys
import threading
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import typer
lazy from coco.agent import keymap, statusbar
from coco.agent.bridge import Bridge
from coco.agent.capabilities import ApprovalSeat, ResourceFront
from coco.agent.front import (
    Front,
    FrontHost,
    FrontMode,
    _labels,
    event_actions,
    session_list,
)
from coco.api import PromptHistory
from coco.api.context import Context
from coco.api.errors import CocoError, ResourceCursorExpired
from coco.api.front import ApprovalReply
from coco.api.models import Event, EventKind
from coco.api.resources import ResourceEvent

if TYPE_CHECKING:
    from coco.agent.tui import ChatApp
    from textual.binding import BindingType

# PEP 810: the textual app is loaded the first time an AgentUI starts one;
# the module (not the class) is bound, so a patched ``tui.ChatApp`` is still seen.
lazy import coco.agent.tui as _tui

__all__ = [
    "NEEDS_TERMINAL",
    "AgentUI",
    "ChatUI",
    "Front",
    "FrontMode",
    "LineUI",
    "_labels",
    "event_actions",
    "session_list",
]

#: The refusal ``coco agent`` prints without a terminal. The CLI's pre-check
#: and the plugin's tty gate share it so both paths say the same thing.
NEEDS_TERMINAL = "coco agent needs a terminal; use `coco chat` for line mode"


class ChatUI(FrontHost):
    """The UI plugin: a textual chat front on a tty, line mode everywhere else.

    On a tty the front is a ``ChatApp`` on a daemon thread, joined at
    shutdown; the ``Bridge`` is the only object either side shares. Off a tty,
    the internal approval seat refuses everything -- line mode has no prompt
    surface, and the loop turns a refusal into the call's result text -- while
    the driver channel reads stdin lines in a worker thread (a blocking read
    must not park the loop), reports through ``typer.echo``, and owns the
    cancel wake the drive's watcher awaits.

    ``front`` names the entry's contract: ``"tui"`` requires a terminal and
    refuses to start without one, ``"line"`` never starts the TUI, and
    ``"auto"`` keeps the tty probe. The ``coco agent`` and ``coco chat``
    commands inject the two fixed-front subclasses; ``ChatUI`` itself stays
    automatic for direct use and tests.
    """

    provides = ((ApprovalSeat, "ui"), (ResourceFront, "ui"))

    #: ``"auto"``, ``"tui"`` or ``"line"``; see the class docstring.
    front: ClassVar[FrontMode] = "auto"

    #: Whether stdout carries only each turn's authoritative reply (the print
    #: front's ``--final-only``); :class:`LineUI`'s constructor sets it, every
    #: other front keeps it off.
    final_only: bool = False

    def __init__(self, *, theme: str | None = None) -> None:
        super().__init__()
        #: The TUI's binding list; ``setup`` replaces it with ``keymap.yaml``'s
        #: overrides. Line mode never uses it.
        self._bindings: list[BindingType] = []
        #: The bar's segment layout; ``setup`` replaces it with ``status.yaml``'s
        #: sides. Line mode never uses it.
        self._status: tuple[tuple[str, ...], tuple[str, ...]] = statusbar.DEFAULTS
        #: The theme name for this run only (``coco agent --theme``); ``None``
        #: uses the remembered theme in ``state.yaml``. Never persisted.
        self._theme: str | None = theme

    async def _start(self, ctx: Context) -> None:
        front = self._front(ctx)
        if self._use_tui():
            await self._start_tui(ctx, front)
        else:
            self.interactive = False
            ctx.provide(ApprovalSeat, "ui", self)
            self._line_notice(front)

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
        and the resource intent server on the loop's."""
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
        definitions = ctx.resource_definitions()
        resources, version = ctx.list_resources()
        app = _tui.ChatApp.configured(self._bindings)(
            bridge,
            commands=self._commands(ctx),
            notice=front.notice or front.error,
            history_of=plugin.current if plugin is not None else None,
            on_history=plugin.append if plugin is not None else None,
            status=self._status,
            action_keys=_action_keys(self._bindings),
            on_ready=self._on_app_ready,
            definitions=definitions,
            resources=resources,
            resource_version=version,
            theme=self._selection_theme(),
        )
        self._bridge = bridge
        self._app = app
        while True:
            try:
                ctx.watch_resources(self._on_resource_event, since=version)
                break
            except ResourceCursorExpired:
                resources, version = ctx.list_resources()
                app.load_resources(resources, version)
        ctx.task(self._serve(ctx, bridge, app))
        self._thread = threading.Thread(
            target=self._run_app, args=(app, bridge), daemon=True, name="coco-tui"
        )
        self._thread.start()
        ctx.on_shutdown(self._join)

    def _selection_theme(self) -> str:
        """The theme for this run: the flag when given, else the remembered one."""
        if self._theme is not None:
            return self._theme
        from coco.agent import state

        return state.read_theme() or "system"

    def _on_resource_event(self, event: ResourceEvent) -> None:
        """Forward one committed resource delta to the TUI thread."""
        if self._app is not None:
            self._to_app(self._app.on_resource_event, event)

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

    def _post_to_app(self, method: Callable[..., None], *args: object) -> None:
        with contextlib.suppress(RuntimeError):  # the app is leaving; drop it
            self._app.call_from_thread(method, *args)

    async def ask(self, tool: str, preview: str) -> ApprovalReply:
        """Line mode has no approval surface: an ask-policy call refuses."""
        del tool, preview
        return ApprovalReply("deny")

    async def _on_event(self, event: Event) -> None:
        """Deliver the turn's flow to whichever front is attached: streamed
        reasoning and body fragments, each model call's finish and its token
        accounting, tool starts and results, and the turn boundaries. The reply
        arrives as deltas and is pinned by ``ASSISTANT_FINISHED``; ``TURN_FINISHED``
        only stops the ribbon. The TUI takes the ribbon's state per event
        (thinking, running, ready) and shows reasoning as a dim thinking block;
        line mode ignores streamed deltas and writes only the authoritative
        reply at each model call's finish, so a discarded attempt never
        reaches stdout and each committed call closes its line once. An empty
        finish closes a discarded call and prints nothing. With ``final_only``
        line mode holds stdout to one block per turn -- exactly
        ``TURN_FINISHED``'s reply -- and reasoning, deltas and the per-call
        finish are suppressed; diagnostics keep to stderr."""
        detail = event.detail or {}
        tool_line = event.kind in (EventKind.TOOL_STARTED, EventKind.TOOL_FINISHED)
        if self._app is not None:
            for name, args in event_actions(event):
                self._to_app(getattr(self._app, name), *args)
            return

        if event.kind is EventKind.ASSISTANT_FINISHED:
            if not self.final_only and detail["reply"]:
                # The committed call's authoritative reply, always -- never
                # the streamed deltas: a retry the loop discards can stream
                # text and still leave the earlier reply to commit (a strict
                # final pass whose corrective is unusable keeps the verbose
                # reply). An empty finish closes a discarded call (a marker or
                # rollback), so it prints nothing.
                typer.echo(detail["reply"])
        elif tool_line:
            if event.kind is EventKind.TOOL_STARTED:
                typer.echo(f"● {detail['tool']} {detail['args']}", err=True)
            else:
                typer.echo(f"  └ {detail['result']}", err=True)
        elif event.kind is EventKind.REVIEW:
            typer.echo(detail["text"], err=True)
        elif event.kind is EventKind.NOTICE:
            # A user-visible notice from the loop (an automatic fold): stderr
            # in line mode, so stdout stays the replies alone.
            typer.echo(detail["text"], err=True)
        elif event.kind is EventKind.TURN_FINISHED and self.final_only and detail.get("reply"):
            # ``--final-only``: stdout carries exactly this -- the turn's
            # authoritative reply -- and nothing streamed before it; an empty
            # reply (a failed or cancelled turn) prints nothing.
            typer.echo(detail["reply"])
        # The default keeps ``TURN_FINISHED`` silent -- the reply already
        # printed at its call's finish -- and reasoning has no line-mode branch:
        # thinking stays off stdout in either mode.


def _action_keys(bindings: list[BindingType]) -> dict[str, str]:
    """The first configured chord for each action, for bar-button hints."""
    keys: dict[str, str] = {}
    for binding in bindings:
        action = getattr(binding, "action", None)
        key = getattr(binding, "key", None)
        if isinstance(action, str) and isinstance(key, str):
            keys.setdefault(action, key)
    return keys


class AgentUI(ChatUI):
    """The ``coco agent`` front: the TUI, and only the TUI."""

    front: ClassVar[FrontMode] = "tui"
    interactive: bool = True


class LineUI(ChatUI):
    """The ``coco chat`` front: stdin lines and plain output, never the TUI.

    With ``final_only`` stdout carries only the authoritative per-turn reply,
    written exactly once at each ``TURN_FINISHED``; reasoning and deltas are
    suppressed and status, tool and review lines keep to stderr -- the mode a
    machine driver reads.
    """

    front: ClassVar[FrontMode] = "line"
    interactive: bool = False

    def __init__(self, *, final_only: bool = False) -> None:
        super().__init__()
        self.final_only = final_only
