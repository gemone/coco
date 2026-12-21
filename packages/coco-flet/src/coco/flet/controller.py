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

from coco.agent.front_kernel import FrontKernel, KernelView
from coco.agent.runtime.front import RuntimeView
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.front import (
    FrontEvent,
    FrontSnapshot,
    ResourceSnapshotFrame,
    RuntimeRef,
    ViewRefFrame,
)
from coco.api.models import EventKind
from coco.api.resources import (
    IntentReply,
    Resource,
    ResourceEvent,
    ResourceIntent,
    ViewRef,
)
from coco.flet import keys as gui_keys
from coco.flet.config import GuiConfig
from coco.flet.projects import ProjectEntry, ProjectRegistry, entry_for
from coco.flet.render import GUI_CAPABILITIES
from coco.flet.view import Dispatcher, FletRuntimeView
from coco.flet.workspace import Workspace

# Streaming text events are rendered by the runtime view's coalesced outbox;
# the controller only logs them and never dirties the app for a token.
_STREAMING_EVENT_KINDS = frozenset(
    {EventKind.ASSISTANT_DELTA, EventKind.ASSISTANT_REASONING}
)

#: Front-local slash shortcuts that open a projected overlay by kind hint.
_COMMAND_KINDS: dict[str, str] = {
    "model": "Model",
    "profile": "Profile",
    "sessions": "Session",
    "commands": "Command",
}

_FRONT_COMMANDS: tuple[tuple[str, str], ...] = (
    ("export", "write the transcript to a Markdown file"),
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
class RuntimeSummary:
    """Workspace/tab view of one live runtime derived from its resources."""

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
    elapsed: str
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
        self.kernel = FrontKernel(GUI_CAPABILITIES)
        self.runtime_order: list[str] = []
        self.hidden_runtimes: set[str] = set()
        self._runtime_projects: dict[str, ProjectEntry] = {}
        self._unsubscribers: dict[str, Callable[[], None]] = {}
        self._events_log: list[FrontEvent] = []
        self._events_lock = threading.Lock()
        self._started = False
        self._live_started: set[str] = set()
        self._closing = False
        self.closed = False
        self._counter = 0
        self.error: str | None = None
        self.on_toast: Callable[[str], None] | None = None
        self.toasts: list[str] = []
        self._seen_toasts: set[str] = set()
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
        if state.closed:
            return "exited"
        port_state = getattr(port, "state", "idle") if port is not None else "idle"
        if port_state == "failed" or state.error:
            return "failed"
        if port_state in ("stopped", "exited"):
            return "exited"
        if self.bar_views(runtime):
            return "waiting"
        if state.turn_active or state.state in ("running", "thinking") or port_state == "running":
            return "running"
        return "idle"

    def summary(self, runtime: str) -> RuntimeSummary:
        view = self.views[runtime]
        state = view.state
        entry = self.project_for(runtime)
        session = state.session or view.state.ref.session
        title = self.session_title(runtime, session) or state.title or (session or "当前会话")
        return RuntimeSummary(
            runtime=runtime,
            project_key=(entry.key if entry is not None else ""),
            project_name=(entry.name if entry is not None else "project"),
            project_root=(str(entry.root) if entry is not None else ""),
            title=title,
            state=self.runtime_state(runtime),
            session=session,
            model=self.model_label(runtime),
            active=runtime == self.active_runtime,
            hidden=runtime in self.hidden_runtimes,
            elapsed=state.elapsed(),
            connected=state.connected,
        )

    # -- resource projections -------------------------------------------------

    def kernel_views(
        self,
        *,
        runtime: str | None = None,
        surface: str | None = None,
        kind: str | None = None,
        namespace: str | None = None,
    ) -> tuple[KernelView, ...]:
        return self.kernel.views(
            runtime=runtime, surface=surface, kind=kind, namespace=namespace
        )

    def definitions(self, runtime: str) -> tuple[Any, ...]:
        return self.kernel.definitions(runtime)

    def bar_views(self, runtime: str) -> tuple[KernelView, ...]:
        return self.kernel.views(runtime=runtime, surface="bar")

    def status_views(self, runtime: str) -> tuple[KernelView, ...]:
        """Project status surface views, keeping one view per label.

        Per-resource status views (for example every projected model's label)
        may share a label; the runtime's projection context picks the current
        one when its resource name is the active model or profile.
        """
        raw = self.kernel.views(runtime=runtime, surface="status")
        context = self.kernel.context(runtime)
        preferred = {
            name for name in (context.model, context.profile) if name
        }
        groups: dict[tuple[str, str], list[KernelView]] = {}
        order: list[tuple[str, str]] = []
        for item in raw:
            label = str(item.view.data.get("label", "") or "")
            key = (item.kind, label)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(item)
        selected: list[KernelView] = []
        for key in order:
            group = groups[key]
            if len(group) == 1:
                selected.append(group[0])
                continue
            matched = [item for item in group if item.view.name in preferred]
            selected.append(matched[0] if matched else group[-1])
        return tuple(selected)

    @staticmethod
    def _view_placement(view: Any) -> str:
        for key in ("spec", "status"):
            mapping = view.data.get(key)
            if isinstance(mapping, Mapping):
                placement = mapping.get("placement")
                if placement in ("inline", "toast"):
                    return str(placement)
        return ""

    @staticmethod
    def _view_dismissed(view: Any) -> bool:
        status = view.data.get("status")
        return bool(isinstance(status, Mapping) and status.get("dismissed"))

    def inline_views(self, runtime: str) -> tuple[KernelView, ...]:
        return tuple(
            item
            for item in self.kernel.views(runtime=runtime, surface="inline")
            if self._view_placement(item.view) != "toast"
            and not self._view_dismissed(item.view)
        )

    def consume_toasts(self) -> tuple[str, ...]:
        """New toast-surface views as transient messages, once per revision."""
        from coco.flet.resource_views import status_text

        messages: list[str] = []
        for item in self.kernel.aggregate("toast"):
            view = item.view
            if self._view_placement(view) == "inline":
                continue
            if self._view_dismissed(view):
                continue
            version = view.data.get("resource_version", 0)
            identity = f"{item.runtime}:{view.kind}/{view.namespace}/{view.name}/{version}"
            if identity in self._seen_toasts:
                continue
            self._seen_toasts.add(identity)
            message = (
                str(view.data.get("headline", "") or "")
                or str(view.data.get("text", "") or "")
                or str(view.data.get("summary", "") or "")
                or status_text(view)
                or view.title
            )
            if message:
                messages.append(message)
        return tuple(messages)

    def usage_lines(self, runtime: str) -> list[str]:
        from coco.flet.resource_views import status_text

        return [
            status_text(item.view)
            for item in self.status_views(runtime)
            if status_text(item.view)
        ]

    def usage_ratio(self, runtime: str) -> float | None:
        """The context-usage fraction parsed from the projected ctx view."""
        for item in self.status_views(runtime):
            label = str(item.view.data.get("label", "") or "")
            if label != "ctx":
                continue
            value = str(item.view.data.get("value", "") or "")
            if "/" not in value:
                continue
            head, _, tail = value.partition("/")
            try:
                used = float(head.strip())
                window = float(tail.strip())
            except ValueError:
                continue
            if window > 0:
                return max(0.0, min(1.0, used / window))
        return None

    def model_label(self, runtime: str) -> str:
        """The current model's projected label, read from resources."""
        from coco.flet.resource_views import format_field

        context = self.kernel.context(runtime)
        if not context.model:
            return "no model selected"
        for item in self.kernel.views(runtime=runtime, surface="overlay"):
            view = item.view
            if view.component != "list":
                continue
            for row in view.data.get("rows", ()):
                if str(row.get("name", "")) == context.model or str(
                    row.get("uid", "")
                ) == context.model:
                    cells = tuple(row.get("cells", ()))
                    if cells:
                        shown = format_field(cells[0])
                        if shown:
                            return shown
        return context.model

    def session_title(self, runtime: str, session: str | None) -> str:
        if not session:
            return ""
        for resource in self.kernel.resources(runtime):
            definition = self.kernel.definition(runtime, resource.kind)
            if definition is None or definition.kind != "Session":
                continue
            if resource.metadata.name != session:
                continue
            title = resource.status.get("title") or resource.spec.get("title")
            if isinstance(title, str) and title:
                return title
        return ""

    def project_of_runtime(self, runtime: str) -> str:
        entry = self.project_for(runtime)
        return entry.name if entry is not None else ""

    def _inbox_identity(self, item: KernelView) -> str:
        view = item.view
        return f"{item.runtime}:{view.kind}/{view.namespace}/{view.name}/{view.view}"

    def inbox_views(
        self, filter_name: str | None = None, *, runtime: str | None = None
    ) -> tuple[KernelView, ...]:
        views = tuple(
            item
            for item in self.kernel.aggregate("inbox", runtime=runtime)
            if not self._view_dismissed(item.view)
        )
        chosen = filter_name if filter_name is not None else self.inbox_filter
        if chosen in ("decision", "done", "failed"):
            return tuple(
                item
                for item in views
                if str(item.view.data.get("category", "") or "") == chosen
            )
        return views

    def inbox_counts(self) -> dict[str, int]:
        counts = {"decision": 0, "done": 0, "failed": 0}
        for item in self.inbox_views("all"):
            category = str(item.view.data.get("category", "") or "decision")
            counts[category] = counts.get(category, 0) + 1
        return counts

    def inbox_view(self, item_id: str | None) -> KernelView | None:
        if item_id is None:
            return None
        for item in self.inbox_views("all"):
            if self._inbox_identity(item) == item_id:
                return item
        return None

    def inbox_item_id(self, item: KernelView) -> str:
        return self._inbox_identity(item)

    # -- overlay and intent handling ----------------------------------------

    def open_kind_surface(
        self, runtime: str, kind_hint: str, *, view: str | None = None
    ) -> KernelView | None:
        """Open the first overlay view of the named functional kind."""
        candidates = [
            item
            for item in self.kernel.views(runtime=runtime, surface="overlay")
            if _kind_matches(item.view.kind, kind_hint)
        ]
        if not candidates:
            self.toast(f"(no {kind_hint} view in this definition set)")
            return None
        chosen = candidates[0]
        if view is not None:
            for item in candidates:
                if item.view.view == view:
                    chosen = item
                    break
        self.open_overlay(runtime, chosen)
        return chosen

    def open_overlay(self, runtime: str, kernel_view: KernelView) -> None:
        view = self.views.get(runtime)
        if view is None:
            return
        state = view.state
        state.overlay = kernel_view
        state.overlay_search = ""
        state.overlay_selected = 0
        state.form_values = {}
        state.form_error = ""
        self.notify()

    def close_overlay(self, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if rid is None:
            return
        view = self.views.get(rid)
        if view is None:
            return
        state = view.state
        state.overlay = None
        state.overlay_search = ""
        state.overlay_selected = 0
        state.form_values = {}
        state.form_error = ""
        self.notify()

    def set_overlay_search(self, runtime: str, text: str) -> None:
        view = self.views.get(runtime)
        if view is None:
            return
        view.state.overlay_search = text
        view.state.overlay_selected = 0
        self.notify()

    def open_view_ref(self, runtime: str, ref: ViewRef) -> KernelView | None:
        found = self.kernel.resolve_view_ref(ViewRefFrame(runtime=runtime, view=ref))
        if found is None:
            self.toast(f"(no view {ref.kind}/{ref.view})")
            return None
        self.open_overlay(runtime, found)
        return found

    def toast(self, text: str) -> None:
        if not text:
            return
        self.toasts.append(text)
        if self.on_toast is not None:
            with contextlib.suppress(Exception):
                self.on_toast(text)

    def trigger_action(
        self,
        runtime: str,
        kernel_view: KernelView,
        action: Mapping[str, Any],
        *,
        namespace: str | None = None,
        name: str | None = None,
        kind_level: bool = False,
    ) -> None:
        """Open an action's input form or send its intent straight away."""
        kind = kernel_view.view.kind
        action_name = str(action.get("name", "") or "")
        if not action_name:
            return
        if kind_level or action.get("kind_level"):
            target_namespace = ""
            target_name = ""
        else:
            target_namespace = (
                kernel_view.view.namespace if namespace is None else namespace
            )
            target_name = kernel_view.view.name if name is None else name
        spec = self.kernel.action_spec(runtime, kind, action_name)
        if spec is not None and spec.get("input"):
            form = self.kernel.action_form(
                runtime,
                kind,
                action_name,
                namespace=target_namespace,
                name=target_name,
            )
            if form is not None:
                self.open_overlay(runtime, form)
                return
        self.spawn(
            self.submit_action(
                runtime,
                kind=kind,
                action=action_name,
                namespace=target_namespace,
                name=target_name,
            )
        )

    def submit_form(self, runtime: str, values: Mapping[str, str]) -> None:
        """Submit the open generic form with its draft values."""
        view = self.views.get(runtime)
        if view is None:
            return
        state = view.state
        overlay = state.overlay
        if overlay is None or overlay.view.component != "form":
            return
        state.form_values = {str(key): str(value) for key, value in values.items()}
        submit = overlay.view.data.get("submit_action")
        action_name = str(submit.get("name", "")) if isinstance(submit, Mapping) else ""
        if not action_name:
            return
        descriptors = {
            str(field.get("name", "")): field
            for field in overlay.view.data.get("fields", ())
            if isinstance(field, Mapping)
        }
        args = {
            str(key): _coerce_form_value(
                descriptors.get(str(key)), str(value)
            )
            for key, value in values.items()
        }
        intent = self.kernel.intent_for(
            runtime=runtime,
            kind=overlay.view.kind,
            action=action_name,
            namespace=overlay.view.namespace,
            name=overlay.view.name,
            args=args,
            request_id=uuid.uuid4().hex,
        )
        self.spawn(self.submit_intent(runtime, intent))

    async def submit_action(
        self,
        runtime: str,
        *,
        kind: str,
        action: str,
        namespace: str = "",
        name: str = "",
        args: Mapping[str, Any] | None = None,
        resource_version: int | None = None,
    ) -> IntentReply:
        intent = self.kernel.intent_for(
            runtime=runtime,
            kind=kind,
            action=action,
            namespace=namespace,
            name=name,
            args=args,
            resource_version=resource_version,
            request_id=uuid.uuid4().hex,
        )
        return await self.submit_intent(runtime, intent)

    async def submit_intent(self, runtime: str, intent: ResourceIntent) -> IntentReply:
        port = self.ports.get(runtime)
        if port is None:
            reply = IntentReply(
                request_id=intent.request_id,
                ok=False,
                error="this runtime is no longer open",
            )
        else:
            try:
                reply = await port.apply_resource_intent(intent)
            except Exception as exc:
                reply = IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=str(exc),
                )
        self._apply_intent_reply(runtime, intent, reply)
        return reply

    def _apply_intent_reply(
        self, runtime: str, intent: ResourceIntent, reply: IntentReply
    ) -> None:
        view = self.views.get(runtime)
        state = view.state if view is not None else None
        if not reply.ok:
            error = reply.error or "the action was refused"
            if (
                state is not None
                and state.overlay is not None
                and state.overlay.view.component == "form"
                and intent.op == "action"
            ):
                state.form_error = error
            else:
                self.toast(error)
            self.notify()
            return
        if state is not None:
            state.form_error = ""
            state.form_values = {}
        if reply.notice:
            self.toast(reply.notice)
        if reply.view is not None:
            self.open_view_ref(runtime, reply.view)
        elif state is not None and state.overlay is not None:
            state.overlay = None
            state.overlay_search = ""
            state.overlay_selected = 0
        self.notify()

    def submit_bar_key(self, runtime: str, key: str) -> bool:
        for item in self.bar_views(runtime):
            for action in item.view.data.get("actions", ()):
                if isinstance(action, Mapping) and action.get("key") == key:
                    self.trigger_action(runtime, item, action)
                    return True
        return False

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
            snapshot = await port.start()
            self._configure_resources(actual_id, snapshot)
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

    def _configure_resources(self, runtime: str, snapshot: FrontSnapshot | None) -> None:
        if snapshot is not None:
            self.kernel.configure(runtime, snapshot)
            ref = snapshot.ref
            if ref is not None and ref.session:
                self.kernel.set_session(runtime, ref.session)
        port = self.ports.get(runtime)
        rows: tuple[Resource, ...] = ()
        version = 0
        if port is not None:
            try:
                rows, version = port.list_resources()
            except Exception:
                rows, version = (), 0
        if rows or version:
            self.kernel.apply_snapshot(
                ResourceSnapshotFrame(
                    runtime=runtime,
                    resources=tuple(rows),
                    resource_version=int(version),
                )
            )

    def sync_resources(self) -> bool:
        """Reconcile each runtime's kernel state with its port's current list.

        In-process runtimes push deltas through the port's event channel; the
        periodic list check also folds in a process runtime's startup snapshot
        and any commits another process made through the shared store.
        """
        changed = False
        for runtime in self.runtime_order:
            port = self.ports.get(runtime)
            view = self.views.get(runtime)
            if port is None or view is None or view.state.closed:
                continue
            try:
                rows, version = port.list_resources()
            except Exception:
                continue
            seen: set[tuple[str, str, str]] = set()
            for resource in rows:
                key = (
                    resource.kind,
                    resource.metadata.namespace,
                    resource.metadata.name,
                )
                seen.add(key)
                existing = self.kernel.resource(runtime, *key)
                if (
                    existing is not None
                    and existing.metadata.resource_version
                    >= resource.metadata.resource_version
                ):
                    continue
                if existing == resource:
                    continue
                self.kernel.apply_resource_event(
                    runtime,
                    ResourceEvent(
                        op="added" if existing is None else "modified",
                        resource=resource,
                        resource_version=resource.metadata.resource_version,
                    ),
                )
                changed = True
            for resource in self.kernel.resources(runtime):
                key = (
                    resource.kind,
                    resource.metadata.namespace,
                    resource.metadata.name,
                )
                if key in seen:
                    continue
                self.kernel.apply_resource_event(
                    runtime,
                    ResourceEvent(
                        op="deleted",
                        resource=resource,
                        resource_version=max(
                            version, self.kernel.resource_version(runtime)
                        ),
                    ),
                )
                changed = True
        if changed:
            self.notify()
        return changed

    def _handle_front_event(self, runtime: str, update: FrontEvent) -> None:
        view = self.views.get(runtime)
        if view is None:
            return
        self._log_event(update)
        if update.resource is not None:
            self.kernel.apply_resource_event(runtime, update.resource)
            self.notify()
            return
        state = view.state
        if update.session:
            state.session = update.session
            self.kernel.set_session(runtime, update.session)
        self.notify()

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

    async def cancel_turn(self, runtime: str) -> bool:
        """Cancel through the active resource's ``cancel`` action, else input."""
        for resource in self.kernel.resources(runtime):
            definition = self.kernel.definition(runtime, resource.kind)
            if definition is None or definition.action("cancel") is None:
                continue
            state = str(resource.status.get("state", "") or "")
            if state in ("done", "error", "stopped"):
                continue
            reply = await self.submit_action(
                runtime,
                kind=resource.kind,
                action="cancel",
                namespace=resource.metadata.namespace,
                name=resource.metadata.name,
            )
            return reply.ok
        self.cancel(runtime)
        return False

    def cancel(self, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if rid is None:
            return
        port = self.ports.get(rid)
        if port is not None:
            with contextlib.suppress(Exception):
                port.cancel()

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

    def focus_change(self, runtime: str, index: int) -> None:
        del index
        if runtime in self.views:
            self.open_workbench(runtime)

    def focus_changes(self, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if rid is not None and rid in self.views:
            self.open_workbench(rid)

    def set_focused_panel(self, name: str) -> None:
        self.focused_panel = name
        self.notify()

    def next_decision(self) -> str | None:
        views = self.inbox_views("decision")
        if not views:
            return None
        ids = [self._inbox_identity(item) for item in views]
        current = self.inbox_detail
        index = (ids.index(current) + 1) % len(ids) if current in ids else 0
        target = ids[index]
        self.inbox_open = True
        self.inbox_detail = target
        self.focused_panel = "inbox"
        self.notify()
        return target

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

    def command_catalog(self, runtime: str | None = None) -> list[tuple[str, str]]:
        """Runtime and plugin commands projected as ``Command`` resources."""
        rid = runtime or self.active_runtime or self.active_conversation()
        seen: set[str] = set()
        commands: list[tuple[str, str]] = []
        if rid is not None:
            for item in self.kernel.views(runtime=rid, surface="overlay"):
                definition = self.kernel.definition(rid, item.view.kind)
                if definition is None or definition.kind != "Command":
                    continue
                for row in item.view.data.get("rows", ()):
                    spec = row.get("spec") or {}
                    name = str(spec.get("name") or row.get("name") or "")
                    summary = str(spec.get("summary") or "")
                    if name and name not in seen:
                        seen.add(name)
                        commands.append((name, summary))
        for name, summary in _FRONT_COMMANDS:
            if name not in seen:
                seen.add(name)
                commands.append((name, summary))
        return commands

    async def submit_command(
        self, runtime: str, name: str, arguments: str = ""
    ) -> bool:
        """Invoke a runtime or plugin command through its ``Command`` resource."""
        for item in self.kernel.views(runtime=runtime, surface="overlay"):
            definition = self.kernel.definition(runtime, item.view.kind)
            if definition is None or definition.kind != "Command":
                continue
            for row in item.view.data.get("rows", ()):
                if str(row.get("name")) != name:
                    continue
                await self.submit_action(
                    runtime,
                    kind=item.view.kind,
                    action="invoke",
                    namespace=str(row.get("namespace", "")),
                    name=name,
                    args={"arguments": arguments},
                )
                return True
        return False

    async def run_command(self, name: str, runtime: str | None = None) -> None:
        rid = runtime or self.active_runtime
        if name == "new":
            await self.new_session(rid)
            return
        if rid is None:
            return
        kind_hint = _COMMAND_KINDS.get(name)
        if kind_hint is not None:
            self.open_kind_surface(rid, kind_hint)
            return
        if name == "changes":
            self.open_workbench(rid)
            self.focus_changes(rid)
            return
        if await self.submit_command(rid, name):
            return
        await self.send_line(rid, f"/{name}")

    def flush(self) -> bool:
        moved = False
        for view in self.views.values():
            if view.state.flush():
                moved = True
        return moved


def _coerce_form_value(field: Mapping[str, Any] | None, raw: str) -> Any:
    """Turn a form's text draft into the field's declared input type.

    Values that do not parse are passed through unchanged so the core's
    schema validation answers with its readable field error.
    """
    if not isinstance(field, Mapping):
        return raw
    kind = str(field.get("type", "text") or "text")
    text = raw.strip()
    if kind == "int":
        try:
            return int(text)
        except ValueError:
            return raw
    if kind == "float":
        try:
            return float(text)
        except ValueError:
            return raw
    if kind == "bool":
        lowered = text.lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off", ""):
            return False
        return raw
    if kind == "list":
        return [item.strip() for item in raw.split(",") if item.strip()] if raw else []
    return raw


def _kind_matches(kind: str, hint: str) -> bool:
    local = kind.rsplit("/", 1)[-1].lower()
    return local == hint.lower()


def _consume_task_error(task: Any) -> None:
    with contextlib.suppress(Exception):
        task.exception()


__all__ = [
    "FrontController",
    "LaunchOptions",
    "RuntimeSummary",
    "create_host",
]
