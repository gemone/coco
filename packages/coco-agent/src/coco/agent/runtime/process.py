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
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import msgspec
from coco.agent.runtime import wire
from coco.agent.runtime.local import LocalRuntimePort
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.config import AppConfig
from coco.api.errors import CocoError
from coco.api.front import (
    ApprovalDecision,
    FrontEvent,
    FrontSnapshot,
    PanelRequest,
    RuntimeRef,
    RuntimeState,
)
from coco.api.models import EventKind
from coco.agent.runtime.front import RuntimeView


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

    @property
    def ref(self) -> RuntimeRef:
        return self._ref

    @property
    def state(self) -> RuntimeState:
        return self._state

    @property
    def snapshot(self) -> FrontSnapshot | None:
        return self._snapshot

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

    async def answer(self, request_id: str, decision: ApprovalDecision) -> None:
        self._host._send_frame(
            "answer",
            runtime=self._ref.runtime,
            request_id=request_id,
            decision=decision,
        )

    async def panel(self, request: PanelRequest) -> None:
        self._host._send_frame(
            "panel",
            runtime=self._ref.runtime,
            request=wire.encode_panel_request(request),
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

    def _fail(self, text: str) -> None:
        self._error = text
        self._state = "failed"
        self._started.set()

    def _closed_frame(self) -> None:
        if self._state != "failed":
            self._state = "stopped"
        self._closed.set()


class ProcessRuntimeHost:
    """A stdio daemon client implementing the same surface as LocalRuntimeHost."""

    def __init__(
        self,
        view_factory: Callable[[RuntimeRef, ProcessRuntimePort], RuntimeView],
        *,
        front: str = "gui",
        capabilities: Any | None = None,
        python: str | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self._view_factory = view_factory
        self._front = front
        self._capabilities = capabilities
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
                bufsize=0,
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
        runtime_id = request.runtime_id or f"runtime-{id(request):x}"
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
