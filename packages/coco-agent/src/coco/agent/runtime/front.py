"""A toolkit-neutral runtime-side front over the shared :class:`FrontHost`.

The GUI and the process worker both need the same drive-facing plumbing:
``Console`` and ``Gate`` are provided by ``FrontHost``, events are mapped by
``event_actions``, and a view object receives semantic calls.  A local Flet
controller implements that view and marshals to the UI thread itself; the
process worker implements the same methods by writing wire frames.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar, Protocol

from coco.agent.bridge import Bridge
from coco.agent.front import FrontHost, FrontMode, event_actions
from coco.agent.uiconfig import status_layout
from coco.api.context import Context
from coco.api.front import APPROVAL_RESOLVED_EVENT, FrontEvent, FrontSnapshot, RuntimeRef
from coco.api.models import Event, Message
from coco.api.tasks import TASK_EVENT_KINDS, BackgroundTasks
from coco.api.ui import UiCapabilities


class RuntimeView(Protocol):
    """The semantic calls a runtime makes on its front view.

    Implementations own their thread handoff.  ``configure`` receives the
    startup snapshot; the remaining methods match ``event_actions`` plus the
    panel/console calls made by ``FrontHost``.
    """

    def configure(self, snapshot: FrontSnapshot) -> None: ...

    def show_panel(self, name: str, view: object) -> None: ...

    def close_panel(self) -> None: ...

    def show_notice(self, text: str) -> None: ...

    def show_user(self, text: str, images: Sequence[object] = ()) -> None: ...

    def show_reasoning(self, text: str) -> None: ...

    def show_delta(self, text: str) -> None: ...

    def finish_assistant(self, reply: str) -> None: ...

    def show_usage(self, detail: Mapping[str, object]) -> None: ...

    def show_review(self, text: str) -> None: ...

    def show_tool(self, detail: Mapping[str, str], view: object = None) -> None: ...

    def tool_started(self, tool: str) -> None: ...

    def tool_finished(self) -> None: ...

    def turn_started(self) -> None: ...

    def turn_finished(self) -> None: ...

    def show_model(self, selection: str | None) -> None: ...

    def set_review(self, enabled: bool) -> None: ...

    def set_model_labels(self, labels: Mapping[str, str]) -> None: ...

    def load_history(self, messages: Sequence[Message]) -> None: ...

    def close(self) -> None: ...


class RuntimeFrontHost(FrontHost):
    """Per-runtime front plug-in used by runtime hosts.

    The view is the only toolkit seam.  ``emit_event`` (optional) receives each
    agent event tagged with this runtime's identity so a controller can build
    attention state and forward events to other consumers.
    """

    front: ClassVar[FrontMode] = "gui"
    interactive = True

    def __init__(
        self,
        ref: RuntimeRef,
        view: RuntimeView,
        bridge: Bridge,
        *,
        emit_event: Callable[[FrontEvent], None] | None = None,
        on_snapshot: Callable[[FrontSnapshot], None] | None = None,
        front: str = "gui",
        capabilities: UiCapabilities | None = None,
    ) -> None:
        super().__init__()
        self._ref = ref
        self._view = view
        self._bridge = bridge
        self._emit_event = emit_event
        self._on_snapshot = on_snapshot
        self._front_id = front
        self._capabilities = capabilities
        self._session_id = ref.session
        self.snapshot: FrontSnapshot | None = None
        self._app = view

    def _snapshot(self, ctx: Context) -> FrontSnapshot:
        front = self._front(ctx)
        commands = tuple(self._commands(ctx))
        try:
            left, right, _ = status_layout()
        except Exception:
            left, right = ("model", "review"), ("ctx", "tok", "state")
        tasks: tuple[object, ...] = ()
        service = ctx.try_select(BackgroundTasks)
        if service is not None:
            try:
                tasks = tuple(service.list())
            except Exception:
                tasks = ()
        return FrontSnapshot(
            ref=self._ref,
            front=self._front_id,
            capabilities=self._capabilities,
            labels=front.labels,
            selection=front.selection,
            open_panel=front.open_panel,
            error=front.error,
            notice=front.notice,
            commands=commands,
            status_left=tuple(left),
            status_right=tuple(right),
            tasks=tasks,
            context_window=front.context_window,
        )

    async def _start(self, ctx: Context) -> None:
        snapshot = self._snapshot(ctx)
        self.snapshot = snapshot
        if self._on_snapshot is not None:
            self._on_snapshot(snapshot)
        bridge = self._bridge
        if bridge is None:
            raise RuntimeError("runtime front has no bridge")
        # The bridge is created by the host before the plugin is built; bind
        # it on the loop and hand it to the panel server / approval seat.
        await bridge.start()
        bridge.ask_ui = self._ask_ui
        self._view.configure(snapshot)
        ctx.task(self._serve(ctx, bridge, self._view))
        ctx.subscribe(self._on_task_event, kinds=TASK_EVENT_KINDS, name="tasks")
        ctx.on_shutdown(self._stop)
        self._on_app_ready()

    def _emit_front(self, event: Event) -> None:
        if self._emit_event is not None:
            with contextlib.suppress(Exception):
                self._emit_event(
                    FrontEvent(
                        runtime=self._ref.runtime,
                        event=event,
                        session=self._session_id,
                    )
                )

    async def _on_task_event(self, event: Event) -> None:
        detail = event.detail or {}
        task = detail.get("task")
        if (
            isinstance(task, dict)
            and isinstance(task.get("session"), str)
            and task["session"]
        ):
            self._session_id = task["session"]
        self._emit_front(event)

    def stop_task(self, task_id: str) -> bool:
        """Stop one background task through the assembly's task service."""
        ctx = self._ctx
        if ctx is None:
            return False
        service = ctx.try_select(BackgroundTasks)
        if service is None:
            return False
        try:
            return bool(service.stop(task_id))
        except Exception:
            return False

    def _always_session(self) -> str:
        return self._session_id or ""

    async def ask(self, tool: str, preview: str) -> bool:
        allowed = await super().ask(tool, preview)
        self._emit_front(
            Event(
                kind=APPROVAL_RESOLVED_EVENT,
                detail={
                    "tool": tool,
                    "allowed": allowed,
                    "session": self._session_id or "",
                },
            )
        )
        return allowed

    async def _on_event(self, event: Event) -> None:
        detail = event.detail or {}
        candidate = detail.get("session")
        if isinstance(candidate, str) and candidate:
            self._session_id = candidate
        self._emit_front(event)
        for name, args in event_actions(event, self._tool_view_of):
            method = getattr(self._view, name, None)
            if method is not None:
                method(*args)

    def _post_to_app(self, method: Callable[..., None], *args: object) -> None:
        getattr(self._view, method.__name__)(*args)

    def _stop(self) -> None:
        bridge = self._bridge
        if bridge is not None and not bridge.closed():
            bridge.close()
        close = getattr(self._view, "close", None)
        if close is not None:
            close()


__all__ = ["RuntimeFrontHost", "RuntimeView"]
