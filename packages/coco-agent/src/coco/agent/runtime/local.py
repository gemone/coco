"""In-process runtime host: one assembly per runtime, each in its own thread.

A local runtime runs the same agent drive as ``coco agent`` but is driven
through a :class:`RuntimePort` instead of a single global session. The front
view is supplied by the host (a UI controller or a test stub); the
runtime-side plugin is :class:`RuntimeFrontHost`.
"""

from __future__ import annotations

import contextlib
import threading
import uuid
from collections.abc import Callable
from functools import partial
from typing import Any

import anyio
from coco.agent.bridge import Bridge
from coco.agent import catalogue as model_catalogue
from coco.agent.runtime.front import RuntimeFrontHost, RuntimeView
from coco.agent.cli import _drive, _provider_plugins
from coco.api.assembly import AssemblyRequest
from coco.api.errors import CocoError
from coco.api.front import (
    ApprovalDecision,
    FrontEvent,
    FrontSnapshot,
    RuntimeRef,
    RuntimeState,
)
from coco.api.models import EventKind
from coco.api.resources import (
    IntentReply,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    ResourceWatch,
)
from coco.api.assembly import PluginSource
from coco.core import registry
from coco.core.config import load, plugin_tables
from coco.runtime.app import run_session


class LocalRuntimePort:
    """Front-facing control handle for one in-process runtime."""

    def __init__(
        self,
        ref: RuntimeRef,
        bridge: Bridge,
    ) -> None:
        self._ref = ref
        self._bridge = bridge
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._closed = threading.Event()
        self._snapshot: FrontSnapshot | None = None
        self._state: RuntimeState = "starting"
        self._error: str | None = None
        self._subscribers: list[Callable[[FrontEvent], None]] = []
        self._lock = threading.Lock()
        self._plugin: RuntimeFrontHost | None = None
        self._request: AssemblyRequest | None = None
        self._drive: Callable[[Any], Any] | None = None

    # -- RuntimePort --------------------------------------------------------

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
    def resources(self) -> Any:
        plugin = self._plugin
        return None if plugin is None else plugin.resource_api

    def bind(
        self,
        *,
        plugin: RuntimeFrontHost,
        request: AssemblyRequest,
        drive: Callable[[Any], Any],
    ) -> None:
        self._plugin = plugin
        self._request = request
        self._drive = drive

    async def start(self) -> FrontSnapshot:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._thread_main, name=f"coco-runtime-{self._ref.runtime}", daemon=True
            )
            self._thread.start()
        await anyio.to_thread.run_sync(self._started.wait, 30.0)
        if self._snapshot is not None:
            return self._snapshot
        detail = self._error or "runtime did not become ready"
        raise CocoError(detail)

    async def send(self, line: str) -> None:
        self._bridge.send(line)

    def cancel(self) -> None:
        self._bridge.cancel()

    async def answer(
        self, request_id: str, decision: ApprovalDecision, note: str = ""
    ) -> None:
        del request_id  # one pending approval per runtime today
        if decision == "always":
            self._bridge.always()
        else:
            self._bridge.answer(decision == "allow", note if decision == "deny" else "")

    async def stop_task(self, task_id: str) -> None:
        plugin = self._plugin
        if plugin is not None:
            plugin.stop_task(task_id)

    def resource_definitions(self) -> tuple[ResourceDefinition, ...]:
        plugin = self._plugin
        return () if plugin is None else plugin.definitions()

    def list_resources(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]:
        plugin = self._plugin
        if plugin is None:
            return (), 0
        return plugin.list_resources(kind, namespace, since)

    def watch_resources(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch | None:
        plugin = self._plugin
        if plugin is None:
            return None
        return plugin.watch_resources(
            handler, since=since, kind=kind, namespace=namespace
        )

    async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
        resources = self.resources
        if resources is None:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error="this runtime exposes no resource channel",
            )
        return await resources.apply(intent)

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            # Stop an in-flight turn as well as the input wait: closing only
            # makes receive() return None after the current turn finishes.
            self._bridge.cancel()
            self._bridge.close()
        thread = self._thread
        if thread is not None and thread.is_alive():
            await anyio.to_thread.run_sync(thread.join, 5.0)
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

    # -- runtime internals ---------------------------------------------------

    def _set_snapshot(self, snapshot: FrontSnapshot) -> None:
        self._snapshot = snapshot
        if snapshot.ref is not None:
            self._ref = snapshot.ref
        if self._state == "starting":
            self._state = "idle"
        self._started.set()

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

    def _thread_main(self) -> None:
        try:
            anyio.run(self._main, backend="trio")
        except BaseExceptionGroup as group:
            matches, rest = group.split(CocoError)
            if matches is not None and rest is None:
                exc = matches.exceptions[0]
                while isinstance(exc, BaseExceptionGroup):
                    exc = exc.exceptions[0]
                self._error = str(exc)
            else:
                self._error = str(group)
            self._state = "failed"
        except CocoError as exc:
            self._error = str(exc)
            self._state = "failed"
        except BaseException as exc:
            self._error = str(exc)
            self._state = "failed"
        finally:
            self._closed.set()
            self._started.set()

    async def _main(self) -> None:
        request = self._request
        drive = self._drive
        if request is None or drive is None:
            raise CocoError("runtime was not bound to a request")
        await run_session(request=request, drive=drive)
        if self._state != "failed":
            self._state = "exited"


class LocalRuntimeHost:
    """Create in-process runtimes for a front view factory."""

    def __init__(
        self,
        view_factory: Callable[[RuntimeRef, LocalRuntimePort], RuntimeView],
    ) -> None:
        self._view_factory = view_factory
        self._ports: dict[str, LocalRuntimePort] = {}
        self._lock = threading.Lock()

    async def create(
        self,
        request: AssemblyRequest,
        *,
        new: bool = False,
        resume: str | None = None,
        resume_latest: bool = False,
        model: str | None = None,
        ephemeral: bool = False,
    ) -> LocalRuntimePort:
        project = request.project
        root = project.root if project is not None else None
        config = request.config if request.config is not None else load(root)
        profile = request.profile or config.core.profile
        runtime_id = request.runtime_id or f"runtime-{uuid.uuid4().hex[:8]}"
        choice_override = None
        if model:
            files = (
                registry.profile_files(config)
                if request.profile_files is None
                else request.profile_files
            )
            carried = registry.profile(profile, files).carried
            try:
                choice_override = model_catalogue.resolve(
                    plugin_tables(config, carried, profile), model
                )
            except (model_catalogue.SelectionError, model_catalogue.CatalogueError) as exc:
                raise CocoError(str(exc)) from exc
        ref = RuntimeRef(
            runtime=runtime_id,
            project=project,
            profile=profile,
            session=resume,
        )
        bridge = Bridge()
        port = LocalRuntimePort(ref, bridge)
        view = self._view_factory(ref, port)
        plugin = RuntimeFrontHost(
            ref,
            view,
            bridge,
            emit_event=port._emit,
            on_snapshot=port._set_snapshot,
        )
        extra = dict(request.extra)
        listed = set(extra)
        extra.update(
            {
                key: source
                for key, source in _provider_plugins(
                    config,
                    profile,
                    profile_files=request.profile_files,
                    sources=request.sources,
                ).items()
                if key not in listed
            }
        )
        extra["ui:runtime"] = PluginSource(
            key="ui:runtime",
            cls=RuntimeFrontHost,
            dist="coco-agent",
            factory=lambda: plugin,
        )
        assembled = AssemblyRequest(
            profile=profile,
            project=project,
            config=config,
            sources=request.sources,
            extra=extra,
            profile_files=request.profile_files,
            runtime_id=runtime_id,
        )
        drive = partial(
            _drive,
            new=new,
            resume=resume,
            resume_latest=resume_latest,
            choice_override=choice_override,
            ephemeral=ephemeral,
            final_only=False,
        )
        port.bind(plugin=plugin, request=assembled, drive=drive)
        with self._lock:
            self._ports[runtime_id] = port
        return port

    def list(self) -> tuple[RuntimeRef, ...]:
        with self._lock:
            return tuple(port.ref for port in self._ports.values())

    async def close(self) -> None:
        with self._lock:
            ports = list(self._ports.values())
        for port in ports:
            await port.close()


__all__ = ["LocalRuntimeHost", "LocalRuntimePort"]
