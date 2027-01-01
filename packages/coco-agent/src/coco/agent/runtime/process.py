"""Process-backed runtime host: the same RuntimePort over a stdio daemon.

The daemon owns the runtime threads; this client owns the persistent
subprocess, writes command frames, and feeds incoming view frames into the
host's local :class:`RuntimeView`.  The front controller sees the same
interface as :class:`LocalRuntimeHost`.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
import msgspec
from coco.agent.runtime import wire
from coco.agent.runtime.local import LocalRuntimePort
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.config import AppConfig
from coco.api.errors import CocoError, ResourceCursorExpired
from coco.api.front import (
    ApprovalDecision,
    FrontEvent,
    FrontSnapshot,
    RuntimeRef,
    RuntimeState,
)
from coco.api.models import Event, EventKind
from coco.api.resources import (
    IntentReply,
    Resource,
    ResourceApi,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    ResourceWatch,
)
from coco.agent.runtime.front import RuntimeView
from coco.core.constants import RESOURCE_HISTORY_LIMIT


class ProcessRuntimePort:
    """Client-side handle for one runtime living in the daemon process."""

    def __init__(
        self,
        host: ProcessRuntimeHost,
        ref: RuntimeRef,
        view: RuntimeView | None = None,
        *,
        profile: str | None,
        project: ProjectRef | None,
        config: AppConfig | None,
        new: bool,
        resume: str | None,
        resume_latest: bool,
        model: str | None = None,
        ephemeral: bool = False,
    ) -> None:
        self._host = host
        self._ref = ref
        self._view: RuntimeView | None = view
        self._profile = profile
        self._project = project
        self._config = config
        self._new = new
        self._resume = resume
        self._resume_latest = resume_latest
        self._model = model
        self._ephemeral = ephemeral
        self._snapshot: FrontSnapshot | None = None
        self._state: RuntimeState = "starting"
        self._error: str | None = None
        self._started = threading.Event()
        self._closed = threading.Event()
        self._subscribers: list[Callable[[FrontEvent], None]] = []
        self._lock = threading.Lock()
        self._definitions: tuple[ResourceDefinition, ...] = ()
        self._resources: dict[tuple[str, str, str], Resource] = {}
        self._resource_version = 0
        self._resource_events: list[ResourceEvent] = []
        self._resource_floor = 0
        self._resource_handlers: list[Callable[[ResourceEvent], None]] = []
        self._intent_waiters: dict[str, _RemoteCall] = {}

    @property
    def ref(self) -> RuntimeRef:
        return self._ref

    @property
    def state(self) -> RuntimeState:
        return self._state

    @property
    def snapshot(self) -> FrontSnapshot | None:
        return self._snapshot

    @property
    def resources(self) -> ResourceApi | None:
        return _ProcessResources(self)

    async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
        api = self.resources
        if api is None:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error="this runtime exposes no resource channel",
            )
        return await api.apply(intent)

    def resource_definitions(self) -> tuple[ResourceDefinition, ...]:
        return self._definitions

    def definitions(self) -> tuple[ResourceDefinition, ...]:
        return self._definitions

    def list_resources(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]:
        # The reader thread mutates _resources while we list it; snapshot
        # under the lock so callers always see a complete, stable state.
        with self._lock:
            resources = list(self._resources.values())
            version = self._resource_version
        rows = [
            resource
            for resource in resources
            if (kind is None or resource.kind == kind)
            and (not namespace or resource.metadata.namespace == namespace)
            and (
                since is None
                or resource.metadata.resource_version > since
            )
        ]
        rows.sort(key=lambda item: (item.kind, item.metadata.namespace, item.metadata.name))
        return tuple(rows), version

    def _begin_intent_call(self, intent: ResourceIntent) -> _RemoteCall:
        request_id = intent.request_id or uuid.uuid4().hex
        if not intent.request_id:
            intent = ResourceIntent(
                op=intent.op,
                kind=intent.kind,
                namespace=intent.namespace,
                name=intent.name,
                spec=intent.spec,
                action=intent.action,
                args=intent.args,
                resource_version=intent.resource_version,
                request_id=request_id,
            )
        call = _RemoteCall(request_id=request_id)
        with self._lock:
            self._intent_waiters[request_id] = call
        self._host._send_frame(
            "resource_intent",
            runtime=self._ref.runtime,
            request_id=request_id,
            intent=wire.encode_intent(intent),
        )
        return call

    async def start(self) -> FrontSnapshot:
        self._host._ensure()
        request: dict[str, Any] = {
            "profile": self._profile,
            "project": (
                None
                if self._project is None
                else {
                    "key": self._project.key,
                    "root": str(self._project.root),
                    "name": self._project.name,
                    "profile": self._project.profile,
                }
            ),
            "config": msgspec.to_builtins(self._config) if self._config is not None else None,
            "new": self._new,
            "resume": self._resume,
            "resume_latest": self._resume_latest,
            "model": self._model,
            "ephemeral": self._ephemeral,
        }
        self._host._send_frame("open", runtime=self._ref.runtime, request=request)
        await anyio.to_thread.run_sync(self._started.wait, 30.0)
        if self._snapshot is not None:
            return self._snapshot
        raise CocoError(self._error or "runtime did not become ready")

    async def send(self, line: str) -> None:
        self._host._send_frame("send", runtime=self._ref.runtime, line=line)

    def cancel(self) -> None:
        self._host._send_frame("cancel", runtime=self._ref.runtime)

    async def answer(
        self, request_id: str, decision: ApprovalDecision, note: str = ""
    ) -> None:
        self._host._send_frame(
            "answer",
            runtime=self._ref.runtime,
            request_id=request_id,
            decision=decision,
            note=note,
        )

    async def stop_task(self, task_id: str) -> None:
        self._host._send_frame(
            "stop_task", runtime=self._ref.runtime, task_id=task_id
        )

    async def close(self) -> None:
        if self._state in {"stopped", "exited", "failed"}:
            return
        self._host._send_frame("close", runtime=self._ref.runtime)
        await anyio.to_thread.run_sync(self._closed.wait, 3.0)
        self._closed.set()
        if self._state not in {"failed", "exited"}:
            self._state = "stopped"

    def subscribe(self, handler: Callable[[FrontEvent], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(handler)

        def unsubscribe() -> None:
            with self._lock:
                if handler in self._subscribers:
                    self._subscribers.remove(handler)

        return unsubscribe

    # -- incoming frames ----------------------------------------------------

    def _handle_view(self, method: str, raw_args: list[Any]) -> None:
        try:
            args = wire.decode_args(method, raw_args)
        except Exception as exc:
            self._error = f"bad view frame: {exc}"
            return
        if method == "configure":
            snapshot = args[0]
            self._snapshot = snapshot
            if isinstance(snapshot, FrontSnapshot) and snapshot.ref is not None:
                self._ref = snapshot.ref
            if isinstance(snapshot, FrontSnapshot) and snapshot.definitions:
                self._definitions = tuple(snapshot.definitions)
            self._state = "idle"
            self._started.set()
        target = getattr(self._view, method, None) if self._view is not None else None
        if target is not None:
            with contextlib.suppress(Exception):
                target(*args)

    def _emit(self, update: FrontEvent) -> None:
        kind = update.event.kind
        if kind == EventKind.TURN_STARTED:
            self._state = "running"
        elif kind == EventKind.TURN_FINISHED:
            self._state = "idle"
        with self._lock:
            handlers = list(self._subscribers)
        for handler in handlers:
            with contextlib.suppress(Exception):
                handler(update)

    def _apply_resource_event(self, event: ResourceEvent) -> None:
        resource = event.resource
        key = (resource.kind, resource.metadata.namespace, resource.metadata.name)
        with self._lock:
            if event.op == "deleted":
                self._resources.pop(key, None)
            else:
                self._resources[key] = resource
            self._resource_version = max(self._resource_version, event.resource_version)
            self._resource_events.append(event)
            # Mirror the server's retention: keep only the newest window so a
            # long-lived front cannot grow the client history without bound.
            overflow = len(self._resource_events) - RESOURCE_HISTORY_LIMIT
            if overflow > 0:
                dropped = self._resource_events[:overflow]
                del self._resource_events[:overflow]
                self._resource_floor = max(
                    self._resource_floor,
                    max(item.resource_version for item in dropped),
                )
            handlers = list(self._resource_handlers)
            subscribers = list(self._subscribers)
        for handler in handlers:
            with contextlib.suppress(Exception):
                handler(event)
        detail = {
            "kind": resource.kind,
            "namespace": resource.metadata.namespace,
            "name": resource.metadata.name,
            "resource_version": event.resource_version,
        }
        update = FrontEvent(
            runtime=self._ref.runtime,
            event=Event(kind=f"resource.{event.op}", detail=detail),
            resource=event,
        )
        for handler in subscribers:
            with contextlib.suppress(Exception):
                handler(update)
        callback = getattr(self._view, "on_resource_event", None)
        if callable(callback):
            with contextlib.suppress(Exception):
                callback(event)

    def _fail(self, text: str) -> None:
        self._error = text
        self._state = "failed"
        self._started.set()

    def _closed_frame(self) -> None:
        if self._state != "failed":
            self._state = "stopped"
        with self._lock:
            self._resource_events.clear()
            self._resource_floor = 0
        self._closed.set()


class ProcessRuntimeHost:
    """A stdio daemon client implementing the same surface as LocalRuntimeHost."""

    def __init__(
        self,
        view_factory: Callable[[RuntimeRef, ProcessRuntimePort], RuntimeView],
        *,
        python: str | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self._view_factory = view_factory
        self._python = python or sys.executable
        self._env = env
        self._ports: dict[str, ProcessRuntimePort] = {}
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._send_lock = threading.Lock()

    # -- daemon lifecycle ---------------------------------------------------

    def _ensure(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._proc = subprocess.Popen(
                [self._python, "-m", "coco.agent.runtime.daemon"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                env=self._env,
            )
            self._reader = threading.Thread(
                target=self._read_loop, daemon=True, name="coco-runtime-reader"
            )
            self._reader.start()

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            try:
                frame = wire.decode_frame(line)
            except Exception:
                continue
            self._dispatch(frame)

    def _dispatch(self, frame: dict[str, Any]) -> None:
        kind = frame.get("type")
        rid = frame.get("runtime")
        port = self._ports.get(str(rid)) if rid is not None else None
        if kind == "view":
            if port is not None:
                port._handle_view(str(frame.get("method", "")), list(frame.get("args") or []))
            return
        if kind == "event":
            if port is not None:
                try:
                    event = wire.decode_event(frame.get("event"))
                except Exception:
                    return
                port._emit(
                    FrontEvent(
                        runtime=port.ref.runtime,
                        event=event,
                        session=frame.get("session"),
                    )
                )
            return
        if kind == "error":
            if port is not None:
                port._fail(str(frame.get("text", "runtime error")))
            return
        if kind == "closed":
            if port is not None:
                port._closed_frame()
            return
        if kind == "definitions" and port is not None:
            port._definitions = tuple(
                wire.decode_definition(item) for item in frame.get("definitions", ())
            )
            with port._lock:
                port._resource_version = max(
                    port._resource_version, int(frame.get("resource_version", 0))
                )
            return
        if kind == "resource_snapshot" and port is not None:
            # Decode first, then swap the whole map under the lock so readers
            # never observe the transient empty/partial refill.
            decoded: dict[tuple[str, str, str], Resource] = {}
            for raw in frame.get("resources", ()):
                resource = wire.decode_resource(raw)
                decoded[
                    (resource.kind, resource.metadata.namespace, resource.metadata.name)
                ] = resource
            with port._lock:
                port._resources = decoded
                port._resource_version = max(
                    port._resource_version, int(frame.get("resource_version", 0))
                )
            return
        if kind == "resource_event" and port is not None:
            try:
                event = wire.decode_resource_event(frame.get("event"))
            except Exception:
                return
            port._apply_resource_event(event)
            return
        if kind == "intent_reply":
            request_id = str(frame.get("request_id", ""))
            port = self._ports.get(str(rid)) if rid is not None else None
            waiters = port._intent_waiters if port is not None else {}
            call = waiters.pop(request_id, None)
            if call is not None:
                try:
                    call.reply = wire.decode_intent_reply(frame.get("reply"))
                except Exception as exc:
                    call.reply = IntentReply(
                        request_id=request_id, ok=False, error=f"bad reply: {exc}"
                    )
                call.done.set()
            return

    def _send_frame(self, kind: str, **fields: Any) -> None:
        self._ensure()
        data = wire.encode_frame(kind, **fields)
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise CocoError("runtime daemon is not running")
        try:
            with self._send_lock:
                proc.stdin.write(data)
                proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise CocoError(f"runtime daemon closed: {exc}") from exc

    # -- RuntimeHost --------------------------------------------------------

    async def create(
        self,
        request: AssemblyRequest,
        *,
        new: bool = False,
        resume: str | None = None,
        resume_latest: bool = False,
        model: str | None = None,
        ephemeral: bool = False,
    ) -> ProcessRuntimePort:
        project = request.project
        profile = request.profile or ""
        runtime_id = request.runtime_id or f"runtime-{uuid.uuid4().hex[:8]}"
        ref = RuntimeRef(runtime=runtime_id, project=project, profile=profile, session=resume)
        port = ProcessRuntimePort(
            self,
            ref,
            profile=request.profile,
            project=project,
            config=request.config,
            new=new,
            resume=resume,
            resume_latest=resume_latest,
            model=model,
            ephemeral=ephemeral,
        )
        port._view = self._view_factory(ref, port)
        with self._lock:
            if runtime_id in self._ports:
                raise CocoError(f"runtime id already in use: {runtime_id}")
            self._ports[runtime_id] = port
        return port

    def list(self) -> tuple[RuntimeRef, ...]:
        with self._lock:
            return tuple(port.ref for port in self._ports.values())

    async def close(self) -> None:
        with self._lock:
            ports = list(self._ports.values())
            proc = self._proc
        for port in ports:
            with contextlib.suppress(Exception):
                await port.close()
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(Exception):
                self._send_frame("shutdown")
            await anyio.to_thread.run_sync(self._wait_proc, proc, 3.0)
        reader = self._reader
        if reader is not None and reader.is_alive():
            reader.join(1.0)
        self._proc = None
        self._reader = None

    @staticmethod
    def _wait_proc(proc: subprocess.Popen[bytes], timeout: float) -> None:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


__all__ = ["ProcessRuntimeHost", "ProcessRuntimePort"]


@dataclass(slots=True)
class _RemoteCall:
    request_id: str
    done: threading.Event = field(default_factory=threading.Event)
    reply: IntentReply | None = None


class _ProcessWatch:
    def __init__(self, port: ProcessRuntimePort) -> None:
        self._port = port
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class _ProcessResources(ResourceApi):
    def __init__(self, port: ProcessRuntimePort) -> None:
        self._port = port

    def definitions(self) -> tuple[ResourceDefinition, ...]:
        return self._port.definitions()

    def definition(self, kind: str) -> ResourceDefinition | None:
        for item in self._port.definitions():
            if item.type == kind:
                return item
        return None

    def get(self, kind: str, namespace: str, name: str) -> Resource | None:
        with self._port._lock:
            return self._port._resources.get((kind, namespace, name))

    def list(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]:
        return self._port.list_resources(kind, namespace, since)

    def watch(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch:
        watch = _ProcessWatch(self._port)

        def deliver(event: ResourceEvent) -> None:
            if watch.cancelled:
                return
            resource = event.resource
            if kind is not None and resource.kind != kind:
                return
            if namespace and resource.metadata.namespace != namespace:
                return
            handler(event)

        replayed = False
        with self._port._lock:
            if since > 0 and since < self._port._resource_floor:
                raise ResourceCursorExpired(
                    f"watch cursor {since} predates retained resource history "
                    f"(floor {self._port._resource_floor}); re-list the resource "
                    "snapshot and resume from its version"
                )
            events = list(self._port._resource_events)
        for event in events:
            if event.resource_version > since:
                deliver(event)
                replayed = True
        if since > 0 and not replayed:
            # Reconnect cursor: the event history may predate this port, but
            # the resource snapshot still answers with every instance newer
            # than the cursor as a delta.
            for resource in self._port.list_resources(kind, namespace, since)[0]:
                deliver(
                    ResourceEvent(
                        op="added",
                        resource=resource,
                        resource_version=resource.metadata.resource_version,
                    )
                )
        with self._port._lock:
            self._port._resource_handlers.append(deliver)
        original_cancel = watch.cancel

        def cancel() -> None:
            original_cancel()
            with self._port._lock, contextlib.suppress(ValueError):
                self._port._resource_handlers.remove(deliver)

        watch.cancel = cancel
        return watch

    async def apply(self, intent: ResourceIntent) -> IntentReply:
        port = self._port
        call = port._begin_intent_call(intent)
        await anyio.to_thread.run_sync(call.done.wait, 30.0)
        if call.reply is None:
            return IntentReply(
                request_id=call.request_id,
                ok=False,
                error="the runtime did not answer the resource intent",
            )
        return call.reply

    def request_reconcile(
        self, kind: str, namespace: str = "", name: str = ""
    ) -> None:
        self._port._host._send_frame(
            "resource_reconcile",
            runtime=self._port.ref.runtime,
            resource_kind=kind,
            namespace=namespace,
            name=name,
        )

    async def activate_session(self, namespace: str) -> None:
        self._port._host._send_frame(
            "resource_session",
            runtime=self._port.ref.runtime,
            action="activate",
            namespace=namespace,
        )

    async def leave_session(self, namespace: str) -> None:
        self._port._host._send_frame(
            "resource_session",
            runtime=self._port.ref.runtime,
            action="leave",
            namespace=namespace,
        )

    async def purge_namespace(self, namespace: str) -> None:
        self._port._host._send_frame(
            "resource_session",
            runtime=self._port.ref.runtime,
            action="purge",
            namespace=namespace,
        )
