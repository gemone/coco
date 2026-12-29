"""The front kernel shared by the TUI and line mode.

A front is the consumer side of the resource layer: it receives a runtime's
resource definitions, lists and watches resources, projects views with
:func:`coco.api.resources.project`, and sends intents back. This module holds
the toolkit-neutral plumbing: the startup snapshot, the command catalogue,
conversation-event dispatch, the approval seat's ``always`` memory, the
resource intent server, and the thread handoff. Widgets belong to the TUI.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import anyio
import typer
from coco.agent import state
from coco.agent.bridge import Bridge, ResourceCall
from coco.agent.presentation import result_message
from coco.agent.capabilities import ResourceFront
from coco.agent.catalogue import CatalogueError, choices
from coco.api.context import Context
from coco.api.errors import CocoError
from coco.api.models import Event, EventKind, Message
from coco.api.plugin import Plugin
from coco.api.resources import IntentReply, Resource, ResourceDefinition, ResourceIntent
from coco.core.config import load

#: The front contract: the automatic tty probe, the TUI-only entry and the
#: print entry.
FrontMode = Literal["auto", "tui", "line"]

# The bus event kinds a resource controller emits for the driver to enact.
_RESOURCE_ACTION_KINDS = (
    "sessions.open",
    "sessions.new",
    "sessions.renamed",
    "sessions.deleted",
    "agent.model.selected",
    "agent.profile.selected",
    "agent.command.invoke",
    "agent.turn.cancel",
)


def _catalogue(ctx: Context | None = None) -> tuple[Any, ...]:
    """The configured model choices: the assembly's merged plugin tables when a
    context is given, the process configuration otherwise."""
    tables = ctx.plugin_tables() if ctx is not None else load().plugin_config
    return tuple(choices(tables))


def _labels(ctx: Context | None = None) -> dict[str, str]:
    """The catalogue's ribbon labels by selection id, read from the assembly's
    merged tables now."""
    return {choice.selection: choice.label for choice in _catalogue(ctx)}


def session_list(infos: Sequence[Any]) -> str:
    """The line-mode session list: one numbered row per saved session."""
    if not infos:
        return "no saved sessions"
    return "\n".join(
        f"{n}. {info.id}  {info.title} ({'1 turn' if info.turns == 1 else f'{info.turns} turns'})"
        for n, info in enumerate(infos, 1)
    )


def _view_arguments(args: str) -> dict[str, Any]:
    """The call's arguments as the view hook receives them."""
    import json

    try:
        parsed = json.loads(args)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


@dataclass(frozen=True, slots=True)
class Front:
    """What the front knows before the app starts.

    ``error`` carries a catalogue that failed to parse: the front still starts
    -- with no labels -- and reports why. ``notice`` carries a remembered
    selection that no longer resolves.
    """

    labels: Mapping[str, str]
    selection: str | None
    error: str | None = None
    notice: str | None = None
    context_window: int | None = None


def event_actions(
    event: Event,
    resolve_view: Callable[[Mapping[str, str]], Any] | None = None,
) -> list[tuple[str, tuple[Any, ...]]]:
    """The view calls one drive event turns into, in order.

    Conversation events keep their existing channel; tool rows are driven by
    projected ``ToolCall`` resources, so the tool events only notify the
    transcript rail. ``resolve_view`` is accepted for compatibility and is no
    longer consulted.
    """
    del resolve_view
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
    if event.kind is EventKind.RETRY:
        # An attempt boundary: the next call replaces whatever the live
        # block still holds. ``RETRY`` also marks rate-limit waits and
        # call-timeout retries, where the live state is empty or partial and
        # resetting it is the safe boundary.
        return [("restart_assistant", ())]
    if event.kind is EventKind.REVIEW:
        return [("show_review", (detail["text"],))]
    if event.kind is EventKind.NOTICE:
        return [("show_notice", (detail["text"],))]
    if tool_line:
        calls: list[tuple[str, tuple[Any, ...]]] = [("show_tool", (detail,))]
        if event.kind is EventKind.TOOL_STARTED:
            calls.append(("tool_started", (detail["tool"],)))
        else:
            calls.append(("tool_finished", ()))
        return calls
    return [("turn_finished", ())]


class FrontHost(Plugin):
    """The toolkit-neutral front: provides the resource front marker,
    dispatches conversation events to a host object, serves resource intents
    and crosses calls onto the host's thread."""

    provides = ((ResourceFront, "ui"),)

    #: Whether the front keeps a live session (TUI) or is line mode.
    interactive: bool = True

    #: The front identifier used by configuration and capabilities.
    front: ClassVar[FrontMode] = "auto"

    def __init__(self) -> None:
        self._wake = anyio.Event()
        self._bridge: Bridge | None = None
        self._app: Any = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._pending: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        self._ctx: Context | None = None
        #: The active resource definitions advertised to interactive fronts.
        self._definitions: tuple[ResourceDefinition, ...] = ()

    async def setup(self, ctx: Context) -> None:
        self._ctx = ctx
        self._definitions = ctx.resource_definitions()
        ctx.provide(ResourceFront, "ui", self)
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
                EventKind.RETRY,
                EventKind.NOTICE,
                EventKind.TURN_FINISHED,
            ),
            capacity=1024,
            name="render",
        )
        ctx.subscribe(
            self._on_action_event,
            kinds=_RESOURCE_ACTION_KINDS,
            name="resource-actions",
        )
        # The session store's lifecycle is how the front learns which
        # session is active before its first turn: ``sessions.loaded``
        # covers ``/sessions <id>``, ``sessions.begun`` covers ``/new`` and
        # the picker's open action.
        ctx.subscribe(
            self._on_session_event,
            kinds=("sessions.begun", "sessions.loaded"),
            name="front-session",
        )

    # -- subclass seams -----------------------------------------------------

    async def _start(self, ctx: Context) -> None:
        raise NotImplementedError

    async def _on_event(self, event: Event) -> None:
        raise NotImplementedError

    async def _render(self, event: Event) -> None:
        await self._on_event(event)

    async def _on_session_event(self, event: Event) -> None:
        """Forward the session store's lifecycle to the attached front, so
        the kernel's active session follows every session switch. Fronts
        without a ``show_session`` surface (line mode, runtime views) simply
        drop the event."""
        detail = event.detail or {}
        session = detail.get("id") if isinstance(detail, dict) else None
        show: Callable[[str], None] | None = getattr(self._app, "show_session", None)
        if session and callable(show):
            self._to_app(show, str(session))

    def _post_to_app(self, method: Callable[..., None], *args: object) -> None:
        """Deliver one call onto the host's thread. Subclasses override."""
        raise NotImplementedError

    async def _read_stdin_line(self) -> str | None:
        line = await anyio.to_thread.run_sync(sys.stdin.readline)
        return line or None

    # -- host-thread handoff ------------------------------------------------

    def _on_app_ready(self) -> None:
        self._ready.set()
        pending, self._pending = self._pending, []
        for method, args in pending:
            method(*args)

    def _to_app(self, method: Callable[..., None], *args: object) -> None:
        app, bridge = self._app, self._bridge
        if app is None or (bridge is not None and bridge.closed()):
            return
        if not self._ready.is_set():
            self._pending.append((method, args))
            return
        self._post_to_app(method, *args)

    # -- resource actions ---------------------------------------------------

    async def _on_action_event(self, event: Event) -> None:
        """Turn a controller's action event into the driver call it names.

        Resource intents arrive at controllers; the resulting domain effect is
        enacted through the same front-to-driver channel as typed input, so the
        driver stays mode-agnostic.
        """
        detail = event.detail or {}
        kind = event.kind
        line = ""
        if kind in ("sessions.open", "sessions.new"):
            session_id = str(detail.get("id", ""))
            if session_id:
                line = f"/sessions {session_id}"
        elif kind == "agent.model.selected":
            selection = str(detail.get("selection", ""))
            if selection:
                line = f"/model {selection}"
        elif kind == "agent.profile.selected":
            profile = str(detail.get("profile", ""))
            if profile:
                line = f"/profile {profile}"
        elif kind == "agent.command.invoke":
            name = str(detail.get("name", ""))
            arguments = str(detail.get("arguments", ""))
            if name:
                line = f"/{name} {arguments}".strip()
        elif kind == "agent.turn.cancel":
            self.request_cancel()
            return
        if line and self._bridge is not None:
            self._bridge.send(line)

    # -- resource intent server ---------------------------------------------

    async def _serve(
        self, ctx: Context, bridge: Bridge, app: Any = None
    ) -> None:
        """Serve resource intents queued by the front's thread.

        Every intent goes through the core's validation and routing; the reply
        crosses back to the app so a rejected form re-renders in place and a
        domain result is presented by the UI. A failure inside one intent is
        reported and the server goes on.
        """
        target = app if app is not None else self._app
        while True:
            request = await bridge.next_request()
            if request is None:
                return
            try:
                if isinstance(request, ResourceCall):
                    request.reply = await ctx.apply_resource_intent(request.intent)
                else:
                    reply = await ctx.apply_resource_intent(request)
                    self._deliver_reply(request, reply, target)
            except Exception as exc:
                if isinstance(request, ResourceCall):
                    request.reply = IntentReply(
                        request_id=request.intent.request_id,
                        ok=False,
                        error=str(exc),
                        error_code="internal",
                    )
                self.report(f"(resource intent failed: {exc})")
                if target is not None and hasattr(target, "close_surface"):
                    self._deliver(target, target.close_surface)
            finally:
                if isinstance(request, ResourceCall):
                    if request.reply is None:
                        request.reply = IntentReply(
                            request_id=request.intent.request_id,
                            ok=False,
                            error="the resource intent was cancelled",
                            error_code="cancelled",
                        )
                    request.done.set()

    def _deliver_reply(
        self, intent: ResourceIntent, reply: IntentReply, target: Any
    ) -> None:
        if target is None:
            return
        if hasattr(target, "show_intent_reply"):
            self._deliver(
                target, target.show_intent_reply, intent.request_id, reply, intent
            )
        elif not reply.ok:
            self.report(f"({reply.error})")
        else:
            message = result_message(reply.result)
            if message:
                self.report(message)

    def _deliver(self, target: Any, method: Callable[..., None], *args: object) -> None:
        if target is self._app and target is not None:
            self._to_app(method, *args)
            return
        if target is None:
            return
        if not self._ready.is_set() and target is self._app:
            self._pending.append((method, args))
            return
        self._post_to_app(method, *args)

    # -- startup snapshot and commands --------------------------------------

    @staticmethod
    def _commands(ctx: Context) -> list[tuple[str, str]]:
        """The completion catalogue: runtime built-ins, then every plugin
        command whose name they do not already own."""
        from coco.agent.commands import RUNTIME_COMMANDS

        commands = list(RUNTIME_COMMANDS)
        caller = getattr(ctx.hook, "commands", None)
        if caller is not None:
            seen = {name for name, _ in commands}
            try:
                for batch in caller() or ():
                    for command in batch:
                        if command.name not in seen:
                            seen.add(command.name)
                            commands.append((command.name, command.summary))
            except Exception:
                pass
        return commands

    @staticmethod
    def _front(ctx: Context | None = None) -> Front:
        """What the front needs before the app starts: the catalogue labels
        and remembered selection."""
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
            error=error,
            notice=notice,
            context_window=context_window,
        )

    # -- driver channel ------------------------------------------------------

    async def receive(self) -> str | None:
        if self._bridge is not None:
            return await self._bridge.receive()
        return await self._read_stdin_line()

    def request_cancel(self) -> None:
        if self._bridge is not None:
            self._bridge.cancel()
        else:
            self._wake.set()

    async def wait_cancel(self) -> None:
        if self._bridge is not None:
            await self._bridge.wait_cancel()
            return
        await self._wake.wait()
        self._wake = anyio.Event()

    def report(self, text: str) -> None:
        if self._app is not None:
            self._to_app(self._app.show_notice, text)
        else:
            typer.echo(text, err=True)

    def set_model(self, selection: str | None) -> None:
        if self._app is not None:
            self._to_app(self._app.show_model, selection)
        elif selection is None:
            typer.echo("(no model selected)", err=True)
        else:
            typer.echo(f"model -> {selection}", err=True)

    def set_review(self, enabled: bool) -> None:
        if self._app is not None:
            self._to_app(self._app.set_review, enabled)

    def refresh_models(self) -> None:
        if self._app is None:
            return
        try:
            labels = _labels(self._ctx)
        except (CatalogueError, CocoError) as exc:
            self.report(f"cannot reload models: {exc}")
            return
        self._to_app(self._app.set_model_labels, labels)

    def load_history(self, messages: Sequence[Message]) -> None:
        if self._app is not None:
            self._to_app(self._app.load_history, list(messages))

