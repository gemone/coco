"""Contracts between a front and one or more live agent runtimes.

A runtime is one assembly in a project.  A front may attach to one runtime
(TUI) or several (the Flet session workbench).  ``Console``, ``Gate`` and
``PanelFront`` remain the runtime-side adapter protocols; this module holds the
identity and routing data a controller needs when more than one runtime is
alive, plus the front-facing runtime port.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from coco.api.assembly import ProjectRef
from coco.api.models import Event
from coco.api.tasks import TaskInfo
from coco.api.ui import UiCapabilities

RuntimeId = str
FrontId = str
FrontMode = Literal["auto", "tui", "gui", "line"]
RuntimeState = Literal[
    "starting",
    "idle",
    "running",
    "waiting_approval",
    "exited",
    "failed",
    "stopped",
]
ApprovalDecision = Literal["allow", "deny", "always"]

#: Front event emitted by a runtime when a pending approval ask has resolved.
APPROVAL_RESOLVED_EVENT = "runtime.approval_resolved"


@dataclass(frozen=True, slots=True)
class RuntimeRef:
    """Identity of one live runtime."""

    runtime: RuntimeId
    project: ProjectRef | None = None
    profile: str = ""
    session: str | None = None


@dataclass(frozen=True, slots=True)
class FrontEvent:
    """One drive event, tagged with the runtime and session it belongs to."""

    runtime: RuntimeId
    event: Event
    session: str | None = None


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One pending approval, addressable across runtimes."""

    id: str
    runtime: RuntimeId
    tool: str
    preview: str
    session: str | None = None


@dataclass(frozen=True, slots=True)
class PanelRequest:
    """Open or submit a contributed panel on one runtime."""

    id: str
    runtime: RuntimeId
    action: Literal["open", "submit"]
    name: str
    session: str | None = None
    value: object = None


@dataclass(frozen=True, slots=True)
class FrontSnapshot:
    """What a front knows about a runtime as it becomes ready."""

    ref: RuntimeRef | None = None
    front: FrontId = ""
    capabilities: UiCapabilities | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    selection: str | None = None
    open_panel: str | None = None
    error: str | None = None
    notice: str | None = None
    commands: tuple[tuple[str, str], ...] = ()
    status_left: tuple[str, ...] = ("model", "review")
    status_right: tuple[str, ...] = ("ctx", "tok", "state")
    tasks: tuple[TaskInfo, ...] = ()
    #: The active model's context window in tokens, when its metadata declares
    #: one; the front uses it to draw the composer's context usage ring.
    context_window: int | None = None


@runtime_checkable
class RuntimePort(Protocol):
    """The front-facing handle to one runtime.

    The front controller subscribes before ``start`` and routes approvals and
    panel intents through this port with the request ids it receives.
    """

    @property
    def ref(self) -> RuntimeRef: ...

    @property
    def state(self) -> RuntimeState: ...

    @property
    def snapshot(self) -> FrontSnapshot | None: ...

    async def start(self) -> FrontSnapshot: ...

    async def send(self, line: str) -> None: ...

    def cancel(self) -> None: ...

    async def answer(self, request_id: str, decision: ApprovalDecision) -> None: ...

    async def panel(self, request: PanelRequest) -> None: ...

    async def stop_task(self, task_id: str) -> None: ...

    async def close(self) -> None: ...

    def subscribe(self, handler: Callable[[FrontEvent], None]) -> Callable[[], None]:
        """Register a synchronous event sink; return the unsubscribe callable."""
        ...


@runtime_checkable
class RuntimeHost(Protocol):
    """Creates and owns runtime ports (locally or over IPC)."""

    async def create(self, request: Any) -> RuntimePort: ...

    def list(self) -> tuple[RuntimeRef, ...]: ...

    async def close(self) -> None: ...


class FrontPort(Protocol):
    """Runtime-side view of a shared front controller.

    Local adapters call these methods directly; the process adapter serializes
    the same calls.  A front implementation may implement only the methods its
    surface needs.
    """

    def event(self, update: FrontEvent) -> None: ...

    async def ask(self, request: ApprovalRequest) -> ApprovalDecision: ...

    def panel(self, request: PanelRequest) -> None: ...

    def report(self, runtime: RuntimeId, text: str) -> None: ...

    def state(self, runtime: RuntimeId, state: RuntimeState) -> None: ...
