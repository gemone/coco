"""The multi-runtime front controller behind the Flet session workbench.

The controller owns the runtime host (local or stdio-daemon), the per-runtime
ports and :class:`FletRuntimeView` objects, the project registry, the visible
tab and inbox state.  UI modules read
this state and call its methods; runtime events arrive on runtime threads and
are marshalled through the shared :class:`Dispatcher`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, cast
import uuid

from coco.agent.runtime.front import RuntimeView
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.front import (
    APPROVAL_RESOLVED_EVENT,
    FrontEvent,
    PanelRequest,
    RuntimeRef,
)
from coco.api.models import EventKind
from coco.api.tasks import TASK_EVENT_KINDS, TaskInfo
from coco.flet import keys as gui_keys
from coco.flet.config import GuiConfig
from coco.flet.i18n import t
from coco.flet.projects import ProjectEntry, ProjectRegistry, entry_for
from coco.flet.render import GUI_CAPABILITIES
from coco.flet.view import ApprovalNotice, Dispatcher, FletRuntimeView
from coco.flet.workspace import Workspace

# Streaming text events are rendered by the runtime view's coalesced outbox;
# the controller only logs them and never dirties the app for a token.
_STREAMING_EVENT_KINDS = frozenset(
    {EventKind.ASSISTANT_DELTA, EventKind.ASSISTANT_REASONING}
)


@dataclass(frozen=True, slots=True)
class LaunchOptions:
    """The initial runtime request derived from ``coco gui`` flags."""

    project: ProjectRef
    profile: str = "agent"
    new: bool = False
    resume: str | None = None
    model: str | None = None
    runtime: str = "local"
    resume_latest: bool = False
    ephemeral: bool = False


@dataclass
class AttentionItem:
    """One inbox entry: a pending approval, a failed session or a task result."""

    id: str
    kind: str  # approval | failed | task
    category: str  # decision | done | failed
    runtime: str
    title: str
    summary: str
    session: str | None = None
    project: str = ""
    cwd: str = ""
    tool: str = ""
    preview: str = ""
    status: str = "pending"  # pending | submitted | done
    created_at: float = field(default_factory=time.time)
    submitted: str | None = None


@dataclass
class RuntimeSummary:
    """Workspace/tab view of one live runtime."""

    runtime: str
    project_key: str
    project_name: str
    project_root: str
    title: str
    state: str
    session: str | None
    model: str
    active: bool
    hidden: bool
    approval: ApprovalNotice | None
    tasks: tuple[TaskInfo, ...]
    elapsed: str
    change_count: int
    usage_total: int
    connected: bool = False


def create_host(mode: str, view_factory: Callable[[RuntimeRef, Any], RuntimeView]) -> Any:
    """Create the local or process runtime host for the chosen mode."""
    if mode == "process":
        from coco.agent.runtime.process import ProcessRuntimeHost

        return ProcessRuntimeHost(view_factory, front="gui", capabilities=GUI_CAPABILITIES)
    from coco.agent.runtime.local import LocalRuntimeHost

    return LocalRuntimeHost(view_factory, front="gui", capabilities=GUI_CAPABILITIES)


class FrontController:
    """Owns runtimes, views, projects, tabs and inbox state."""

    def __init__(
        self,
        *,
        config: GuiConfig | None = None,
        chords: Mapping[str, Sequence[str]] | None = None,
        registry: ProjectRegistry | None = None,
        launch: LaunchOptions | None = None,
        host: Any = None,
        host_factory: Callable[[str, Callable[[RuntimeRef, Any], RuntimeView]], Any] | None = None,
        dispatcher: Dispatcher | None = None,
    ) -> None:
        self.config = config or GuiConfig()
        self._chords = {
            name: tuple(values)
            for name, values in (chords or gui_keys.GUI_DEFAULTS).items()
        }
        self.registry = registry or ProjectRegistry.load()
        self.launch = launch
        self.dispatcher = dispatcher or Dispatcher()
        self._host = host
        self._host_factory = host_factory or create_host
        self.ports: dict[str, Any] = {}
        self.views: dict[str, FletRuntimeView] = {}
        self.runtime_order: list[str] = []
        self.hidden_runtimes: set[str] = set()
        self._runtime_projects: dict[str, ProjectEntry] = {}
        self._unsubscribers: dict[str, Callable[[], None]] = {}
        self._event_items: dict[str, AttentionItem] = {}
        self._events_log: list[FrontEvent] = []
        self._events_lock = threading.Lock()
        self._started = False
        self._live_started: set[str] = set()
        self._closing = False
        self.closed = False
        self._counter = 0
        self.error: str | None = None
        self._approval_serial = 0
        self.viewport_width = self.config.width

        self.active_runtime: str | None = None
        self.workspace = Workspace()
        self.active_project_key: str | None = (
            launch.project.key if launch is not None else self.registry.first().key
        )
        self.filter = "all"
        self.inbox_open = False
        self.inbox_filter = "all"
        self.inbox_detail: str | None = None
        self.inspector_tabs: dict[str, str] = {}
        self.focused_panel: str = "center"
        self.collapsed_projects: set[str] = set()
        self._listeners: list[Callable[[], None]] = []
        self._spawn: Callable[[Any], None] | None = None
        self.on_all_closed: Callable[[], None] | None = None

    @property
    def active_file(self) -> str | None:
        """File selected in the code pane (kept while chat has focus)."""
        return self.workspace.active_file()

    @active_file.setter
    def active_file(self, value: str | None) -> None:
        if value is None:
            pane = self.workspace.code_pane()
            if pane is not None:
                pane.active_tab_id = None
        elif not self.workspace.activate_file(value):
            self.workspace.open_file(value)

    @property
    def open_files(self) -> list[str]:
        return self.workspace.open_files()

    @open_files.setter
    def open_files(self, value: Sequence[str]) -> None:
        self.workspace.set_open_files(list(value))

    def _sync_workspace_sessions(self) -> None:
        visible = self.visible_runtimes()
        titles: dict[str, str] = {}
        for runtime in visible:
            if runtime in self.views:
                titles[runtime] = self.summary(runtime).title
        self.workspace.sync_sessions(visible, self.active_runtime, titles)

    def workspace_changed(self) -> None:
        """Flush focus/active-runtime changes made by workspace drag and drop."""
        focused = self.workspace.focused_pane()
        if focused is not None:
            tab = focused.active()
            if tab is not None and tab.kind == "session" and tab.ref in self.views:
                self.active_runtime = tab.ref
                self.hidden_runtimes.discard(tab.ref)
        self._sync_workspace_sessions()
        self.notify()

    # -- listeners / scheduling --------------------------------------------

    @property
    def chords(self) -> dict[str, tuple[str, ...]]:
        return self._chords

    @property
    def action_keys(self) -> dict[str, str]:
        return gui_keys.key_hints(self._chords)

    @property
    def runtime_mode(self) -> str:
        if self.launch is not None:
            return self.launch.runtime
        return self.config.runtime

    @property
    def host(self) -> Any:
        return self._host

    def add_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._listeners.append(callback)

        def remove() -> None:
            if callback in self._listeners:
                self._listeners.remove(callback)

        return remove

    def notify(self) -> None:
        for callback in list(self._listeners):
            with contextlib.suppress(Exception):
                callback()

    def bind_loop(self, loop: Any) -> None:
        self.dispatcher.bind(loop)

    def set_spawn(self, spawn: Callable[[Any], None] | None) -> None:
        self._spawn = spawn

    def spawn(self, awaitable: Any) -> None:
        if self._spawn is not None:
            self._spawn(awaitable)
            return
        import asyncio

        with contextlib.suppress(RuntimeError):
            task = asyncio.get_running_loop().create_task(awaitable)
            task.add_done_callback(_consume_task_error)

    def view_factory(self, ref: RuntimeRef, port: Any) -> RuntimeView:
        view = FletRuntimeView(ref, port, self, dispatcher=self.dispatcher)
        self.views[ref.runtime] = view
        return view

    def transcript_width(self) -> int:
        """Effective transcript/dock column width for the current window."""
        width = max(320, int(self.viewport_width or self.config.width))
        if width >= 1280:
            sidebar, context = 248, 340
        elif width >= 1000:
            sidebar, context = 224, 0
        else:
            sidebar, context = 0, 0
        available = max(320, width - sidebar - context - 40)
        return max(320, min(self.config.transcript_max_width, available))

    # -- projects / summaries ----------------------------------------------

    def project_for(self, runtime: str) -> ProjectEntry | None:
        if runtime in self._runtime_projects:
            return self._runtime_projects[runtime]
        view = self.views.get(runtime)
        if view is not None and view.state.ref.project is not None:
            ref = view.state.ref.project
            entry = self.registry.get(str(ref.root))
            if entry is not None:
                return entry
            return entry_for(ref.root, name=ref.name, profile=ref.profile)
        port = self.ports.get(runtime)
        if port is not None and port.ref.project is not None:
            project = port.ref.project
            entry = self.registry.get(str(project.root))
            if entry is not None:
                return entry
            return entry_for(project.root, name=project.name, profile=project.profile)
        return None

    def runtime_state(self, runtime: str) -> str:
        view = self.views.get(runtime)
        port = self.ports.get(runtime)
        if view is None:
            return "failed"
        state = view.state
        if state.approval is not None:
            return "waiting"
        if state.closed:
            return "exited"
        port_state = getattr(port, "state", "idle") if port is not None else "idle"
        if port_state == "failed" or state.error:
            return "failed"
        if port_state in ("stopped", "exited"):
            return "exited"
        if state.turn_active or state.state in ("running", "thinking") or port_state == "running":
            return "running"
        return "idle"

    def summary(self, runtime: str) -> RuntimeSummary:
        view = self.views[runtime]
        state = view.state
        entry = self.project_for(runtime)
        session = state.session or view.state.ref.session
        return RuntimeSummary(
            runtime=runtime,
            project_key=(entry.key if entry is not None else ""),
            project_name=(entry.name if entry is not None else "project"),
            project_root=(str(entry.root) if entry is not None else ""),
            title=state.title or (session or "当前会话"),
            state=self.runtime_state(runtime),
            session=session,
            model=state.model_label(),
            active=runtime == self.active_runtime,
            hidden=runtime in self.hidden_runtimes,
            approval=state.approval,
            tasks=tuple(state.tasks.values()),
            elapsed=state.elapsed(),
            change_count=len(state.changes),
            usage_total=state.usage_total(),
            connected=state.connected,
        )

    def summaries(self) -> list[RuntimeSummary]:
        return [self.summary(runtime) for runtime in self.runtime_order if runtime in self.views]

    def summaries_for_project(self, project_key: str) -> list[RuntimeSummary]:
        return [item for item in self.summaries() if item.project_key == project_key]

    def visible_runtimes(self) -> list[str]:
        return [runtime for runtime in self.runtime_order if runtime not in self.hidden_runtimes]

    def active_summary(self) -> RuntimeSummary | None:
        if self.active_runtime is not None and self.active_runtime in self.views:
            return self.summary(self.active_runtime)
        return None

    def active_conversation(self) -> str | None:
        """The runtime of the conversation on screen, if one is open."""
        runtime = self.active_runtime
        return runtime if runtime is not None and runtime in self.views else None

    # -- startup / runtime lifecycle ---------------------------------------

    async def start(self) -> Any:
        """Create the host and the initial runtime from the launch options."""
        if self._started:
            return self.active_runtime
        self._started = True
        self._ensure_host()
        if self.launch is None:
            self.notify()
            return None
        project = self._project_entry(self.launch.project)
        return await self.create_runtime(
            project,
            profile=self.launch.profile,
            new=self.launch.new,
            resume=self.launch.resume,
            resume_latest=self.launch.resume_latest,
            model=self.launch.model,
            ephemeral=self.launch.ephemeral,
            open_workbench=True,
        )

    def _ensure_host(self) -> Any:
        if self._host is None:
            self._host = self._host_factory(self.runtime_mode, self.view_factory)
        return self._host

    def _project_entry(self, project: ProjectEntry | ProjectRef | Path | str) -> ProjectEntry:
        if isinstance(project, ProjectEntry):
            entry = project
        elif isinstance(project, ProjectRef):
            existing = self.registry.get(str(project.root))
            entry = existing or entry_for(project.root, name=project.name, profile=project.profile)
        else:
            existing = self.registry.get(str(Path(project).expanduser().resolve()))
            entry = existing or entry_for(project, profile=(self.launch.profile if self.launch else ""))
        # Keep the registry aware of projects that are opened directly.
        if self.registry.get(str(entry.root)) is None:
            with contextlib.suppress(OSError, ValueError):
                entry = self.registry.add(entry.root, name=entry.name, profile=entry.profile, save=False)
        return entry

    def _next_runtime_id(self) -> str:
        while True:
            self._counter += 1
            candidate = f"runtime-{self._counter}"
            if candidate not in self.ports:
                return candidate

    async def create_runtime(
        self,
        project: ProjectEntry | ProjectRef | Path | str | None = None,
        *,
        profile: str | None = None,
        new: bool = False,
        resume: str | None = None,
        resume_latest: bool = False,
        model: str | None = None,
        ephemeral: bool = False,
        runtime_id: str | None = None,
        open_workbench: bool = False,
    ) -> Any:
        # Returns the runtime port created by the host.
        """Create, subscribe, start and register one runtime."""
        self._ensure_host()
        if project is None:
            entry = self.project_for(self.active_runtime or "") or self.registry.first()
        else:
            entry = self._project_entry(project)
        chosen_profile = profile or (self.launch.profile if self.launch is not None else "") or entry.profile
        chosen_profile = chosen_profile or "agent"
        rid = runtime_id or self._next_runtime_id()
        project_ref = entry.to_ref(profile=chosen_profile)
        request = AssemblyRequest(
            profile=chosen_profile,
            project=project_ref,
            runtime_id=rid,
        )
        create_kwargs: dict[str, Any] = {
            "new": new,
            "resume": resume,
            "resume_latest": resume_latest,
        }
        if model is not None:
            create_kwargs["model"] = model
        if ephemeral:
            create_kwargs["ephemeral"] = True
        port = await self.host.create(request, **create_kwargs)
        actual_id = getattr(getattr(port, "ref", None), "runtime", rid) or rid
        if actual_id not in self.views:
            self.view_factory(
                RuntimeRef(
                    runtime=actual_id,
                    project=project_ref,
                    profile=chosen_profile,
                    session=resume,
                ),
                port,
            )
        if actual_id not in self.runtime_order:
            self.runtime_order.append(actual_id)
        self.ports[actual_id] = port
        self._runtime_projects[actual_id] = entry
        try:
            subscribe = getattr(port, "subscribe", None)
            if callable(subscribe):
                self._unsubscribers[actual_id] = cast(
                    Callable[[], None],
                    subscribe(lambda update, rid=actual_id: self._on_front_event(rid, update)),
                )
            await port.start()
        except Exception as exc:
            view = self.views.get(actual_id)
            if view is not None:
                view.state.error = str(exc)
                view.state.add_notice(f"runtime failed: {exc}")
            self.error = str(exc)
            self.notify()
            raise
        self._live_started.add(actual_id)
        if self.active_runtime is None:
            self.active_runtime = actual_id
        self.active_project_key = entry.key
        if open_workbench:
            self.inbox_open = False
            self.inbox_detail = None
            self.active_runtime = actual_id
        self._sync_workspace_sessions()
        if open_workbench:
            found = self.workspace.find("session", actual_id)
            if found is not None:
                pane, tab = found
                pane.activate(tab.id)
                self.workspace.focus(pane.id)
            else:
                session_pane = self.workspace.session_pane()
                if session_pane is not None:
                    self.workspace.focus(session_pane.id)
        self.notify()
        return port

    def _log_event(self, update: FrontEvent) -> None:
        with self._events_lock:
            self._events_log.append(update)
            if len(self._events_log) > 200:
                del self._events_log[:-200]

    def _on_front_event(self, runtime: str, update: FrontEvent) -> None:
        if update.event.kind in _STREAMING_EVENT_KINDS:
            self._log_event(update)
            return
        self.dispatcher.schedule(lambda: self._handle_front_event(runtime, update))

    def _handle_front_event(self, runtime: str, update: FrontEvent) -> None:
        view = self.views.get(runtime)
        if view is None:
            return
        self._log_event(update)
        state = view.state
        if update.session:
            state.session = update.session
        event = update.event
        detail = event.detail or {}
        kind = event.kind
        if kind in TASK_EVENT_KINDS:
            task = _task_from_detail(detail.get("task"))
            if task is not None:
                state.tasks[task.id] = task
                if kind == TASK_EVENT_KINDS[2] or task.state != "running":
                    self._record_task_item(runtime, task)
        if kind == APPROVAL_RESOLVED_EVENT:
            if state.approval is not None:
                state.approval = None
                if state.bar is not None and state.bar[0] == "approval":
                    state.bar = None
                if state.turn_active and state.state == "waiting":
                    state.state = "thinking"
            self.notify()
            return
        if kind == EventKind.TURN_FINISHED and detail.get("error"):
            project = self.project_for(runtime)
            self._event_items[f"{runtime}:turn:{time.monotonic_ns()}"] = AttentionItem(
                id=f"{runtime}:turn:{time.monotonic_ns()}",
                kind="failed",
                category="failed",
                runtime=runtime,
                title=t("会话失败"),
                summary=str(detail.get("error")),
                session=state.session,
                project=(project.name if project is not None else ""),
                cwd=(str(project.root) if project is not None else ""),
                status="done",
            )
        self.notify()

    def _record_task_item(self, runtime: str, task: TaskInfo) -> None:
        entry = self.project_for(runtime)
        failed = task.state in ("failed", "stopped")
        self._event_items[f"task:{runtime}:{task.id}"] = AttentionItem(
            id=f"task:{runtime}:{task.id}",
            kind="task",
            category="failed" if failed else "done",
            runtime=runtime,
            title=t("任务失败") if failed else t("任务完成"),
            summary=(
                f"{task.command} · exit {task.exit_code}"
                if task.exit_code is not None
                else task.command
            ),
            session=task.session or self.views[runtime].state.session,
            project=(entry.name if entry is not None else ""),
            cwd=task.cwd or (str(entry.root) if entry is not None else ""),
            status="done",
        )

    # -- runtime actions ----------------------------------------------------

    async def send_line(self, runtime: str, line: str) -> bool:
        port = self.ports.get(runtime)
        if port is None:
            return False
        try:
            await port.send(line)
        except Exception as exc:
            view = self.views.get(runtime)
            if view is not None:
                view.state.add_notice(f"(send failed: {exc})")
            self.notify()
            return False
        return True

    async def submit_prompt(self, runtime: str, text: str, images: Sequence[Any] = ()) -> bool:
        view = self.views.get(runtime)
        if view is not None:
            view.show_user_now(text, images)
        return await self.send_line(runtime, text)

    def cancel(self, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if rid is None:
            return
        port = self.ports.get(rid)
        if port is not None:
            with contextlib.suppress(Exception):
                port.cancel()

    async def open_panel(self, runtime: str, name: str, payload: str | None = None) -> bool:
        port = self.ports.get(runtime)
        if port is None:
            return False
        request = PanelRequest(
            id=f"{runtime}:{name}:open:{uuid.uuid4().hex[:8]}",
            runtime=runtime,
            action="open",
            name=name,
            session=(self.views[runtime].state.session if runtime in self.views else None),
            value=payload,
        )
        try:
            await port.panel(request)
        except Exception as exc:
            view = self.views.get(runtime)
            if view is not None:
                view.state.add_notice(f"(panel {name!r} failed to open: {exc})")
            self.notify()
            return False
        return True

    async def submit_panel(self, runtime: str, name: str, value: object) -> bool:
        port = self.ports.get(runtime)
        if port is None:
            return False
        view = self.views.get(runtime)
        if name == "sessions" and isinstance(value, str):
            # A session picker row opens that conversation in its own tab:
            # the current conversation keeps running instead of being replaced.
            if view is not None:
                view.state.panel = None
                if view.state.bar is not None and view.state.bar[0] != "approval":
                    view.state.bar = None
            if value == "new":
                await self.new_session(runtime)
            else:
                await self.open_session(runtime, value)
            self.notify()
            return True
        if view is not None and not isinstance(value, Mapping):
            view.state.panel = None
        request = PanelRequest(
            id=f"{runtime}:{name}:submit:{uuid.uuid4().hex[:8]}",
            runtime=runtime,
            action="submit",
            name=name,
            session=(view.state.session if view is not None else None),
            value=value,
        )
        try:
            await port.panel(request)
        except Exception as exc:
            if view is not None:
                view.state.add_notice(f"(panel {name!r} failed: {exc})")
            self.notify()
            return False
        self.notify()
        return True

    async def answer_approval(
        self,
        runtime: str,
        decision: str,
        request_id: str | None = None,
    ) -> bool:
        """Route one approval verdict to the runtime port by runtime id."""
        port = self.ports.get(runtime)
        view = self.views.get(runtime)
        notice = view.state.approval if view is not None else None
        rid = request_id or (notice.id if notice is not None else f"{runtime}:approval")
        if decision not in ("allow", "deny", "always"):
            decision = "deny"
        if notice is not None and view is not None:
            notice.submitted = decision
            view.state.state = "waiting"
            view.state.thinking_hide()
        self.notify()
        if port is None:
            if notice is not None:
                notice.submitted = None
            return False
        try:
            await port.answer(rid, cast(Any, decision))
        except Exception as exc:
            if notice is not None:
                notice.submitted = None
            if view is not None:
                view.state.add_notice(f"(approval failed: {exc})")
            self.notify()
            return False
        return True

    async def stop_task(self, runtime: str, task_id: str) -> bool:
        port = self.ports.get(runtime)
        view = self.views.get(runtime)
        if view is not None and task_id in view.state.tasks:
            task = view.state.tasks[task_id]
            if task.state == "running":
                self.notify()
        if port is None:
            return False
        try:
            await port.stop_task(task_id)
        except Exception as exc:
            if view is not None:
                view.state.add_notice(f"(task stop failed: {exc})")
            self.notify()
            return False
        return True

    async def shutdown_runtime(self, runtime: str) -> bool:
        port = self.ports.get(runtime)
        if port is None:
            return False
        try:
            await port.close()
        except Exception as exc:
            self.error = str(exc)
            return False
        finally:
            view = self.views.get(runtime)
            if view is not None:
                view.state.closed = True
            self.notify()
        return True

    def on_view_closed(self, runtime: str) -> None:
        if self._closing or self.closed:
            return
        view = self.views.get(runtime)
        if view is not None:
            view.state.closed = True
        self.notify()
        if (
            self.runtime_order
            and all(
                rid in self.views and self.views[rid].state.closed
                for rid in self.runtime_order
            )
            and any(rid in self._live_started for rid in self.runtime_order)
            and self.on_all_closed is not None
        ):
            self.on_all_closed()

    async def close(self) -> None:
        """Close the host, every port and pending daemon child; idempotent."""
        if self.closed:
            return
        self._closing = True
        for unsubscribe in list(self._unsubscribers.values()):
            with contextlib.suppress(Exception):
                unsubscribe()
        self._unsubscribers.clear()
        host = self._host
        try:
            if host is not None:
                await host.close()
            else:
                for port in list(self.ports.values()):
                    await port.close()
        except Exception as exc:
            self.error = self.error or str(exc)
        finally:
            self.closed = True
            self._closing = False
            self.dispatcher.close()
            for view in self.views.values():
                view.state.closed = True
            self.notify()

    # -- navigation / UI state ---------------------------------------------

    def open_inbox(self) -> None:
        self.inbox_open = True
        self.inbox_detail = None
        self.inbox_filter = "all"
        self.focused_panel = "inbox"
        self.notify()

    def close_inbox(self) -> None:
        self.inbox_open = False
        self.inbox_detail = None
        self.focused_panel = "center"
        self.notify()

    def toggle_project(self, project_key: str) -> None:
        if project_key in self.collapsed_projects:
            self.collapsed_projects.remove(project_key)
        else:
            self.collapsed_projects.add(project_key)
        self.notify()

    def open_workbench(self, runtime: str) -> bool:
        if runtime not in self.views:
            return False
        self.hidden_runtimes.discard(runtime)
        self.inbox_open = False
        self.inbox_detail = None
        if self.focused_panel == "inbox":
            self.focused_panel = "center"
        self.active_runtime = runtime
        self._sync_workspace_sessions()
        found = self.workspace.find("session", runtime)
        if found is not None:
            pane, tab = found
            pane.activate(tab.id)
            self.workspace.focus(pane.id)
        else:
            session_pane = self.workspace.session_pane()
            if session_pane is not None:
                self.workspace.focus(session_pane.id)
        self.notify()
        return True

    def active_project_entry(self) -> ProjectEntry | None:
        """Project that owns the current workspace (active runtime or last project)."""
        if self.active_runtime is not None:
            entry = self.project_for(self.active_runtime)
            if entry is not None:
                return entry
        if self.active_project_key:
            entry = self.registry.get(self.active_project_key)
            if entry is not None:
                return entry
        return self.registry.first()

    def open_file(self, path: str) -> None:
        self.workspace.open_file(path)
        self.inbox_open = False
        self.notify()

    def activate_file(self, path: str) -> None:
        if self.workspace.activate_file(path):
            self.inbox_open = False
            self.notify()

    def close_file(self, path: str) -> None:
        if self.workspace.close_file(path):
            self.notify()

    def open_project(self, project_key: str) -> bool:
        entry = self.registry.get(project_key)
        if entry is None:
            return False
        self.active_project_key = project_key
        for runtime in self.runtime_order:
            current = self.project_for(runtime)
            if current is not None and current.key == project_key:
                return self.open_workbench(runtime)
        self.notify()
        return False

    def close_tab(self, runtime: str) -> None:
        self.hidden_runtimes.add(runtime)
        if self.active_runtime == runtime:
            visible = self.visible_runtimes()
            self.active_runtime = visible[0] if visible else None
        self._sync_workspace_sessions()
        self.notify()

    def set_filter(self, name: str) -> None:
        self.filter = name
        self.notify()

    def set_inbox_filter(self, name: str) -> None:
        self.inbox_filter = name
        self.inbox_detail = None
        self.notify()

    def open_inbox_detail(self, item_id: str) -> None:
        self.inbox_open = True
        self.inbox_detail = item_id
        self.focused_panel = "inbox"
        self.notify()

    def close_inbox_detail(self) -> None:
        self.inbox_detail = None
        self.notify()

    def inspector_tab(self, runtime: str | None = None) -> str:
        rid = runtime or self.active_runtime
        return self.inspector_tabs.get(rid or "", "changes")

    def set_inspector_tab(self, runtime: str | None, tab: str) -> None:
        rid = runtime or self.active_runtime
        if rid is None:
            return
        self.inspector_tabs[rid] = tab
        self.notify()

    def select_change(self, runtime: str, index: int) -> None:
        view = self.views.get(runtime)
        if view is None:
            return
        count = len(view.state.changes)
        view.state.selected_change = max(0, min(index, count - 1)) if count else 0
        self.inspector_tabs[runtime] = "changes"
        self.notify()

    def focus_change(self, runtime: str, index: int) -> None:
        if runtime not in self.views:
            return
        self.open_workbench(runtime)
        self.select_change(runtime, index)

    def focus_changes(self, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if rid is None:
            return
        self.inspector_tabs[rid] = "changes"
        self.notify()

    def set_focused_panel(self, name: str) -> None:
        self.focused_panel = name
        self.notify()

    def pending_approvals(self) -> list[tuple[ApprovalNotice, str]]:
        items: list[tuple[ApprovalNotice, str]] = []
        for runtime in self.runtime_order:
            view = self.views.get(runtime)
            if view is not None and view.state.approval is not None:
                items.append((view.state.approval, runtime))
        return items

    def next_decision(self) -> str | None:
        approvals = self.pending_approvals()
        if not approvals:
            return None
        ids = [notice.id for notice, _ in approvals]
        current = self.inbox_detail
        index = (ids.index(current) + 1) % len(ids) if current in ids else 0
        target = ids[index]
        self.inbox_open = True
        self.inbox_detail = target
        self.focused_panel = "inbox"
        self.notify()
        return target

    # -- attention inbox ----------------------------------------------------

    def inbox_items(self, filter_name: str | None = None) -> list[AttentionItem]:
        items: list[AttentionItem] = []
        for runtime in self.runtime_order:
            view = self.views.get(runtime)
            if view is None:
                continue
            entry = self.project_for(runtime)
            state = view.state
            notice = state.approval
            if notice is not None:
                session = notice.session or state.session
                items.append(
                    AttentionItem(
                        id=notice.id,
                        kind="approval",
                        category="decision",
                        runtime=runtime,
                        title=_approval_title(action_session=session or "session", notice=notice),
                        summary=notice.preview,
                        session=session,
                        project=(entry.name if entry is not None else ""),
                        cwd=(str(entry.root) if entry is not None else ""),
                        tool=notice.tool,
                        preview=notice.preview,
                        status="pending" if notice.submitted is None else "submitted",
                        created_at=notice.created_at,
                        submitted=notice.submitted,
                    )
                )
            if self.runtime_state(runtime) == "failed":
                detail = state.error or "runtime failed"
                items.append(
                    AttentionItem(
                        id=f"{runtime}:error",
                        kind="failed",
                        category="failed",
                        runtime=runtime,
                        title=t("会话失败"),
                        summary=detail,
                        session=state.session,
                        project=(entry.name if entry is not None else ""),
                        cwd=(str(entry.root) if entry is not None else ""),
                        status="done",
                    )
                )
        items.extend(self._event_items.values())
        for item in items:
            if item.runtime in self._runtime_projects:
                entry = self.project_for(item.runtime)
                if entry is not None:
                    if not item.project:
                        item.project = entry.name
                    if not item.cwd:
                        item.cwd = str(entry.root)
        chosen = filter_name if filter_name is not None else self.inbox_filter
        if chosen == "decision":
            return [item for item in items if item.category == "decision"]
        if chosen == "done":
            return [item for item in items if item.category == "done"]
        if chosen == "failed":
            return [item for item in items if item.category == "failed"]
        return items

    def inbox_counts(self) -> dict[str, int]:
        counts = {"decision": 0, "done": 0, "failed": 0}
        for item in self.inbox_items("all"):
            counts[item.category] = counts.get(item.category, 0) + 1
        return counts

    def inbox_item(self, item_id: str | None) -> AttentionItem | None:
        for item in self.inbox_items("all"):
            if item.id == item_id:
                return item
        return None

    def find_approval(self, item_id: str) -> tuple[ApprovalNotice, str] | None:
        for notice, runtime in self.pending_approvals():
            if notice.id == item_id:
                return notice, runtime
        return None

    # -- project/session entry points --------------------------------------

    def add_project(self, path: Path | str, *, name: str = "") -> ProjectEntry:
        entry = self.registry.add(
            path,
            name=name,
            profile=(self.launch.profile if self.launch is not None else ""),
            save=True,
        )
        self.notify()
        return entry

    async def new_session(self, runtime: str | None = None) -> str | None:
        """Open a fresh conversation in a new runtime tab.

        Existing conversations stay alive; the new runtime gets its own
        assembly, session and tab so several sessions can run side by side.
        """
        entry = self.project_for(runtime) if runtime is not None else None
        if entry is None and self.active_runtime is not None:
            entry = self.project_for(self.active_runtime)
        if entry is None and self.active_project_key:
            entry = self.registry.get(self.active_project_key)
        if entry is None:
            entry = self.registry.first()
        port = await self.create_runtime(entry, new=True, open_workbench=True)
        actual = getattr(getattr(port, "ref", None), "runtime", None)
        if actual is None and self.runtime_order:
            actual = self.runtime_order[-1]
        return actual

    async def new_session_for_project(self, project_key: str) -> str | None:
        entry = self.registry.get(project_key)
        if entry is None:
            return None
        port = await self.create_runtime(entry, new=True, open_workbench=True)
        actual = getattr(getattr(port, "ref", None), "runtime", None)
        if actual is not None:
            return actual
        return self.runtime_order[-1] if self.runtime_order else None

    async def open_session(self, runtime: str | None, session_id: str) -> str | None:
        """Open a stored conversation in its own tab, or focus its existing tab."""
        for rid in self.runtime_order:
            view = self.views.get(rid)
            if view is not None and view.state.session == session_id:
                self.open_workbench(rid)
                return rid
        entry = self.project_for(runtime) if runtime is not None else None
        if entry is None:
            entry = self.registry.get(self.active_project_key or "") or self.registry.first()
        port = await self.create_runtime(
            entry,
            resume=session_id,
            open_workbench=True,
        )
        actual = getattr(getattr(port, "ref", None), "runtime", None)
        if actual is not None:
            return actual
        return self.runtime_order[-1] if self.runtime_order else None

    async def open_project_workbench(self, project_key: str) -> str | None:
        entry = self.registry.get(project_key)
        if entry is None:
            return None
        for runtime in self.runtime_order:
            current = self.project_for(runtime)
            if current is not None and current.key == project_key:
                self.open_workbench(runtime)
                return runtime
        port = await self.create_runtime(entry, new=True, open_workbench=True)
        return getattr(getattr(port, "ref", None), "runtime", None)

    # -- command palette / misc helpers ------------------------------------

    def command_catalog(self) -> list[tuple[str, str]]:
        seen: set[str] = set()
        commands: list[tuple[str, str]] = []
        if self.active_runtime is not None:
            view = self.views.get(self.active_runtime)
            if view is not None:
                for name, summary in view.state.commands:
                    if name not in seen:
                        seen.add(name)
                        commands.append((name, summary))
        defaults = [
            ("model", "switch the model, or pick one"),
            ("profile", "switch the active profile"),
            ("changes", "review the files changed this turn"),
            ("new", "start a fresh session"),
            ("sessions", "list, switch or start saved sessions"),
            ("export", "write the transcript to a Markdown file"),
        ]
        for name, summary in defaults:
            if name not in seen:
                seen.add(name)
                commands.append((name, summary))
        return commands

    async def run_command(self, name: str, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if name == "new":
            await self.new_session(rid)
            return
        if name == "model":
            target = runtime or self.active_conversation()
            if target is None:
                notice_runtime = self.active_runtime or (
                    self.runtime_order[0] if self.runtime_order else None
                )
                notice_view = self.views.get(notice_runtime) if notice_runtime else None
                if notice_view is not None:
                    notice_view.state.add_notice("(open a conversation before choosing its model)")
                    self.notify()
                return
            view = self.views.get(target)
            payload = view.state.selection if view is not None else None
            await self.open_panel(target, "model", payload)
            return
        if name in ("profile", "sessions"):
            if rid is not None:
                await self.open_panel(rid, name)
            return
        if name == "changes":
            if rid is not None:
                self.open_workbench(rid)
                self.focus_changes(rid)
            return
        if rid is not None:
            await self.send_line(rid, f"/{name}")

    def flush(self) -> bool:
        moved = False
        for view in self.views.values():
            if view.state.flush():
                moved = True
        return moved


def _approval_title(*, action_session: str, notice: ApprovalNotice) -> str:
    return f"{notice.tool or 'approval'} · {action_session}"


def _task_from_detail(raw: object) -> TaskInfo | None:
    if isinstance(raw, TaskInfo):
        return raw
    if isinstance(raw, Mapping):
        try:
            return TaskInfo(**dict(raw))
        except (TypeError, ValueError):
            return None
    return None


def _consume_task_error(task: Any) -> None:
    with contextlib.suppress(Exception):
        task.exception()


__all__ = [
    "AttentionItem",
    "FrontController",
    "LaunchOptions",
    "RuntimeSummary",
    "create_host",
]
