"""Process runtime daemon: multiplex local runtimes over stdio JSON lines.

Started as ``python -m coco.agent.runtime.daemon`` by ``ProcessRuntimeHost``.
It owns one :class:`LocalRuntimeHost` and forwards semantic view calls to the
client as ``view`` frames.  The wire carries serializable assembly parameters
(profile, project, optional config); host-supplied ``PluginSource`` factories
remain an in-process capability of ``LocalRuntimeHost``.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import msgspec
from coco.agent.runtime.front import RuntimeView
from coco.agent.runtime.local import LocalRuntimeHost, LocalRuntimePort
from coco.agent.runtime import wire
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.config import AppConfig
from coco.api.errors import CocoError, ResourceCursorExpired
from coco.api.front import RuntimeRef
from coco.api.resources import IntentReply

_WRITE_LOCK = threading.Lock()


def send_frame(kind: str, **fields: Any) -> None:
    """Write one frame from any runtime thread; broken pipes are harmless."""
    data = wire.encode_frame(kind, **fields)
    with _WRITE_LOCK, contextlib.suppress(OSError):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()


class WireView:
    """Runtime-side view that forwards every semantic call as a wire frame."""

    def __init__(self, runtime: str) -> None:
        self._runtime = runtime

    def _send(self, method: str, args: tuple[Any, ...]) -> None:
        send_frame(
            "view",
            runtime=self._runtime,
            method=method,
            args=wire.encode_args(args),
        )

    def configure(self, snapshot: Any) -> None:
        self._send("configure", (snapshot,))

    def close(self) -> None:
        self._send("close", ())

    def __getattr__(self, name: str) -> Callable[..., None]:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any) -> None:
            self._send(name, tuple(args))

        return call


def _project(raw: Any) -> ProjectRef | None:
    if not isinstance(raw, dict):
        return None
    return ProjectRef(
        key=str(raw.get("key", "")),
        root=Path(str(raw.get("root", ""))),
        name=str(raw.get("name", "")),
        profile=str(raw.get("profile", "")),
    )


async def _main() -> None:
    def view_factory(ref: RuntimeRef, port: LocalRuntimePort) -> RuntimeView:
        return cast(RuntimeView, WireView(ref.runtime))

    host = LocalRuntimeHost(view_factory)
    ports: dict[str, LocalRuntimePort] = {}
    tasks: set[asyncio.Task[Any]] = set()

    def track(coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def start_port(rid: str, port: LocalRuntimePort) -> None:
        try:
            await port.start()
        except Exception as exc:
            send_frame("error", runtime=rid, text=str(exc))
            return
        api = port.resources
        if api is None:
            return
        resources, version = api.list()
        send_frame(
            "definitions",
            runtime=rid,
            definitions=[wire.encode_definition(item) for item in api.definitions()],
            resource_version=version,
        )
        send_frame(
            "resource_snapshot",
            runtime=rid,
            resources=[wire.encode_resource(item) for item in resources],
            resource_version=version,
        )

        def forward_resource(event: Any, runtime_id: str = rid) -> None:
            send_frame(
                "resource_event",
                runtime=runtime_id,
                event=wire.encode_resource_event(event),
            )

        while True:
            try:
                api.watch(forward_resource, since=version)
                return
            except ResourceCursorExpired:
                # The cursor fell out of history before the watch attached;
                # resend the snapshot and resume from its version.
                resources, version = api.list()
                send_frame(
                    "resource_snapshot",
                    runtime=rid,
                    resources=[wire.encode_resource(item) for item in resources],
                    resource_version=version,
                )

    async def handle(frame: dict[str, Any]) -> bool:
        kind = frame.get("type")
        rid = frame.get("runtime")
        if kind == "open":
            request_raw = frame.get("request") or {}
            config = request_raw.get("config")
            request = AssemblyRequest(
                profile=request_raw.get("profile"),
                project=_project(request_raw.get("project")),
                config=msgspec.convert(config, AppConfig) if config is not None else None,
                runtime_id=str(rid) if rid is not None else None,
            )
            try:
                port = await host.create(
                    request,
                    new=bool(request_raw.get("new", False)),
                    resume=request_raw.get("resume"),
                    resume_latest=bool(request_raw.get("resume_latest", False)),
                    model=request_raw.get("model"),
                    ephemeral=bool(request_raw.get("ephemeral", False)),
                )
            except Exception as exc:
                send_frame("error", runtime=rid, text=str(exc))
                return True
            ports[port.ref.runtime] = port

            def forward(update: Any, runtime_id: str = port.ref.runtime) -> None:
                send_frame(
                    "event",
                    runtime=runtime_id,
                    event=wire.encode_event(update.event),
                    session=update.session,
                )

            port.subscribe(forward)
            track(start_port(port.ref.runtime, port))
            return True
        port = ports.get(str(rid)) if rid is not None else None
        if kind == "shutdown":
            return False
        if port is None:
            send_frame("error", runtime=rid, text="unknown runtime")
            return True
        if kind == "send":
            track(port.send(str(frame.get("line", ""))))
        elif kind == "cancel":
            port.cancel()
        elif kind == "answer":
            track(
                port.answer(
                    str(frame.get("request_id", "")),
                    frame.get("decision", "deny"),
                    str(frame.get("note", "") or ""),
                )
            )
        elif kind == "stop_task":
            track(port.stop_task(str(frame.get("task_id", ""))))
        elif kind == "resource_intent":
            intent_raw = frame.get("intent")
            request_id = str(frame.get("request_id", ""))

            async def answer_intent(
                runtime_id: str = str(rid),
                raw: Any = intent_raw,
                request_id: str = request_id,
            ) -> None:
                item = ports.get(runtime_id)
                try:
                    api = None if item is None else item.resources
                    if api is None:
                        raise CocoError("unknown runtime or no resource channel")
                    reply = await api.apply(wire.decode_intent(raw))
                except Exception as exc:
                    reply = IntentReply(request_id=request_id, ok=False, error=str(exc))
                send_frame(
                    "intent_reply",
                    runtime=runtime_id,
                    request_id=request_id,
                    reply=wire.encode_intent_reply(reply),
                )

            track(answer_intent())
        elif kind == "resource_reconcile":
            api = port.resources
            if api is not None:
                api.request_reconcile(
                    str(frame.get("resource_kind", "")),
                    str(frame.get("namespace", "")),
                    str(frame.get("name", "")),
                )
        elif kind == "resource_session":
            action = str(frame.get("action", ""))
            namespace = str(frame.get("namespace", ""))

            async def run_session_op(
                target: LocalRuntimePort = port, verb: str = action, ns: str = namespace
            ) -> None:
                api = target.resources
                if api is None:
                    return
                with contextlib.suppress(Exception):
                    if verb == "activate":
                        await api.activate_session(ns)
                    elif verb == "leave":
                        await api.leave_session(ns)
                    elif verb == "purge":
                        await api.purge_namespace(ns)

            track(run_session_op())
        elif kind == "close":
            async def close_one(target: str = str(rid), item: LocalRuntimePort = port) -> None:
                await item.close()
                send_frame("closed", runtime=target)

            track(close_one())
        return True

    try:
        while True:
            line = await asyncio.to_thread(sys.stdin.buffer.readline)
            if not line:
                break
            try:
                frame = wire.decode_frame(line)
            except Exception as exc:
                send_frame("error", runtime=None, text=f"bad frame: {exc}")
                continue
            if not await handle(frame):
                break
    finally:
        with contextlib.suppress(Exception):
            await host.close()
        send_frame("shutdown")


def main() -> None:
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_main())


if __name__ == "__main__":
    main()
