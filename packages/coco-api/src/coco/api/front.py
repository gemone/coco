"""Contracts between a UI and one or more live agent runtimes.

A runtime is one assembly in a project. A UI may attach to one runtime or
several across a project. The protocol is
serializable and toolkit-neutral: runtimes exchange resource definitions
(schema and actions), resource snapshots and deltas, intents, action results,
conversation events, approvals and runtime identity. Layout, formatting,
labels, key bindings and navigation live in the UI process.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from coco.api.assembly import ProjectRef
from coco.api.models import Event
from coco.api.resources import (
    IntentReply,
    Resource,
    ResourceApi,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    ResourceWatch,
)
from coco.api.tasks import TaskInfo

RuntimeId = str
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
class ApprovalReply:
    """One resolved approval: the decision and the operator's optional note.

    The note is free text the operator attaches to a denial, empty when none
    was given. Decisions other than ``deny`` carry no note.
    """

    decision: ApprovalDecision
    note: str = ""


@dataclass(frozen=True, slots=True)
class RuntimeRef:
    """Identity of one live runtime."""

    runtime: RuntimeId
    project: ProjectRef | None = None
    profile: str = ""
    session: str | None = None


@dataclass(frozen=True, slots=True)
class FrontEvent:
    """One drive event, tagged with the runtime and session it belongs to.

    A resource delta may ride the same envelope beside the drive event: a
    runtime that watches resources forwards each committed
    :class:`ResourceEvent` with ``resource`` set.
    """

    runtime: RuntimeId
    event: Event
    session: str | None = None
    resource: ResourceEvent | None = None


@dataclass(frozen=True, slots=True)
class DefinitionFrame:
    """The resource definitions one runtime advertises to a UI.

    Definitions are field-only data: the UI maps resource kinds, fields and
    action input schemas to its own presentation. ``resource_version`` is the
    runtime's current list-watch cursor when the frame was produced.
    """

    runtime: RuntimeId
    definitions: tuple[ResourceDefinition, ...] = ()
    resource_version: int = 0


@dataclass(frozen=True, slots=True)
class ResourceSnapshotFrame:
    """One list response on a runtime's resource channel."""

    runtime: RuntimeId
    resources: tuple[Resource, ...] = ()
    resource_version: int = 0
    kind: str | None = None
    namespace: str = ""
    since: int | None = None


@dataclass(frozen=True, slots=True)
class ResourceEventFrame:
    """One committed resource delta on a runtime's watch channel."""

    runtime: RuntimeId
    event: ResourceEvent


@dataclass(frozen=True, slots=True)
class IntentFrame:
    """A UI's :class:`ResourceIntent` addressed to one runtime."""

    runtime: RuntimeId
    intent: ResourceIntent


@dataclass(frozen=True, slots=True)
class IntentReplyFrame:
    """The answer to an :class:`IntentFrame`."""

    runtime: RuntimeId
    reply: IntentReply


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """One pending approval, addressable across runtimes."""

    id: str
    runtime: RuntimeId
    tool: str
    preview: str
    session: str | None = None


@dataclass(frozen=True, slots=True)
class FrontSnapshot:
    """What a UI knows about a runtime as it becomes ready."""

    ref: RuntimeRef | None = None
    error: str | None = None
    notice: str | None = None
    tasks: tuple[TaskInfo, ...] = ()
    #: The active model's context window in tokens, when its metadata declares
    #: one; a UI uses it to draw usage chrome.
    context_window: int | None = None
    #: The runtime's resource definitions (field schemas and actions only).
    definitions: tuple[ResourceDefinition, ...] = ()


@runtime_checkable
class RuntimePort(Protocol):
    """The front-facing handle to one runtime.

    The UI subscribes before ``start`` and routes approvals and resource
    intents through this port with the request ids it receives.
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

    async def answer(
        self, request_id: str, decision: ApprovalDecision, note: str = ""
    ) -> None: ...

    async def stop_task(self, task_id: str) -> None: ...

    async def close(self) -> None: ...

    def subscribe(self, handler: Callable[[FrontEvent], None]) -> Callable[[], None]:
        """Register a synchronous event sink; return the unsubscribe callable."""
        ...

    @property
    def resources(self) -> ResourceApi | None:
        """The runtime's resource channel, or ``None`` when it exposes none."""
        return None

    def resource_definitions(self) -> tuple[ResourceDefinition, ...]:
        """The definitions currently advertised by this runtime."""
        api = self.resources
        return () if api is None else api.definitions()

    def list_resources(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]:
        """List resource instances through the runtime's resource channel."""
        api = self.resources
        if api is None:
            return (), 0
        return api.list(kind, namespace, since)

    def watch_resources(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch | None:
        """Subscribe to resource deltas; ``None`` when no channel exists.

        Raises ``ResourceCursorExpired`` when ``since`` predates the retained
        history; re-list the snapshot and resume from its version.
        """
        api = self.resources
        if api is None:
            return None
        return api.watch(handler, since=since, kind=kind, namespace=namespace)

    async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
        """Route one intent through the runtime's resource channel."""
        api = self.resources
        if api is None:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error="this runtime exposes no resource channel",
                error_code="no_resource_channel",
            )
        return await api.apply(intent)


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

    async def ask(self, request: ApprovalRequest) -> ApprovalReply: ...

    def report(self, runtime: RuntimeId, text: str) -> None: ...

    def state(self, runtime: RuntimeId, state: RuntimeState) -> None: ...
