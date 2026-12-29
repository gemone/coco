"""Runtime hosts: local threads and the stdio daemon speak the same contract."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Any, cast

import anyio
import pytest
from coco.agent.runtime.front import RuntimeView
from coco.agent.runtime.local import LocalRuntimeHost
from coco.agent.runtime.process import ProcessRuntimeHost, ProcessRuntimePort
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.config import AppConfig
from coco.api.resources import ResourceIntent
from coco.core.paths import config_file
from coco.core.yaml import read_yaml, write_yaml

pytestmark = pytest.mark.anyio


class CapturingView:
    def __init__(self, ref: Any, port: Any) -> None:
        self.ref = ref
        self.port = port
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.configured: Any = None

    def configure(self, snapshot: Any) -> None:
        self.configured = snapshot
        self.calls.append(("configure", (snapshot.ref, len(snapshot.definitions))))

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any) -> None:
            self.calls.append((name, args))

        call.__name__ = name
        return call

    def close(self) -> None:
        self.calls.append(("close", ()))


def _config() -> AppConfig:
    return AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "echo-1"}},
                }
            }
        }
    )


def _request(tmp_path: Path, runtime_id: str) -> AssemblyRequest:
    return AssemblyRequest(
        profile="echo",
        project=ProjectRef(key="project", root=tmp_path, name="project"),
        config=_config(),
        runtime_id=runtime_id,
    )


async def _wait_for(view: CapturingView, name: str, timeout: float = 8.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for call_name, args in view.calls:
            if call_name == name:
                return args
        await anyio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {name!r}; calls={view.calls!r}")


async def test_local_runtime_host_starts_and_reports_a_snapshot(tmp_path, coco_home):
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    host = LocalRuntimeHost(factory)
    port = await host.create(_request(tmp_path, "local-1"))
    assert not hasattr(port, "panel")
    snapshot = await port.start()
    assert snapshot.ref is not None
    assert snapshot.ref.runtime == "local-1"
    assert snapshot.ref.project is not None
    assert snapshot.ref.project.root == tmp_path
    assert snapshot.definitions
    assert views and views[0].configured is snapshot
    await port.close()
    await host.close()


async def test_local_runtime_answers_through_the_bridge(tmp_path, coco_home):
    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    host = LocalRuntimeHost(factory)
    port = await host.create(_request(tmp_path, "local-2"))
    await port.start()
    await port.send("/model local/fast")
    await anyio.sleep(0.1)
    await port.send("hello runtime")
    args = await _wait_for(views[0], "finish_assistant")
    assert args and "echo: hello runtime" in str(args[0])
    await port.close()
    await host.close()


async def test_local_runtime_model_override_stays_session_scoped(tmp_path, coco_home):
    from coco.agent import state

    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    host = LocalRuntimeHost(factory)
    port = await host.create(_request(tmp_path, "local-model"), model="local/fast")
    try:
        await port.start()
        await port.send("hello model")
        args = await _wait_for(views[0], "finish_assistant")
        assert args and "echo: hello model" in str(args[0])
        assert ("show_model", ("local/fast",)) in views[0].calls
        assert state.read_selection() is None
    finally:
        await port.close()
        await host.close()


async def test_local_runtime_host_honours_external_profile_files(tmp_path, coco_home):
    from importlib.resources import files

    from coco.agent import cli as agent_cli

    config = _config()
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        files("coco.agent").joinpath("profiles/echo.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    profile_files = {"custom": custom}
    # With explicit sources, discovery must not inject providers of its own.
    assert agent_cli._provider_plugins(
        config, "custom", profile_files=profile_files, sources={}
    ) == {}

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        return cast(RuntimeView, view)

    host = LocalRuntimeHost(factory)
    request = AssemblyRequest(
        profile="custom",
        project=ProjectRef(key="project", root=tmp_path, name="project"),
        config=config,
        profile_files=profile_files,
        runtime_id="custom-1",
    )
    port = await host.create(request)
    snapshot = await port.start()
    assert snapshot.ref is not None
    assert snapshot.ref.profile == "custom"
    await port.close()
    await host.close()


async def _wait_for_profile(resources: Any, name: str) -> Any:
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        for resource in resources.list()[0]:
            if resource.kind.endswith("/Profile") and resource.metadata.name == name:
                return resource
        await anyio.sleep(0.05)
    raise AssertionError(f"no Profile resource {name!r}")


async def test_local_runtime_profile_select_switches_in_place(tmp_path, coco_home):
    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    profiles = coco_home / "profiles"
    profiles.mkdir()
    (profiles / "switched.yaml").write_text(
        "plugins: [tools, agent-loop, sessions, compaction, clock, context, "
        "auto-review, agent-echo, agent-commands, trace, skill]\n",
        encoding="utf-8",
    )
    (profiles / "broken.yaml").write_text("plugins: [missing-plugin]\n", encoding="utf-8")
    request = AssemblyRequest(
        profile="echo",
        project=ProjectRef(key="project", root=tmp_path, name="project"),
        config=_config(),
        runtime_id="switch-1",
    )
    host = LocalRuntimeHost(factory)
    port = await host.create(request)
    try:
        await port.start()
        resource = await _wait_for_profile(port.resources, "switched")
        reply = await port.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=resource.metadata.namespace,
                name=resource.metadata.name,
                action="select",
            )
        )
        assert reply.ok and reply.result["restart"] is False
        assert read_yaml(config_file())["core"]["profile"] == "switched"
        assert port.state == "idle"
        assert any(
            item.kind == "Skill" for item in port.resources.definitions()
        ), "the new profile's plugin was set up in place"

        await port.send("/model local/fast")
        await anyio.sleep(0.1)
        await port.send("hello")
        args = await _wait_for(views[0], "finish_assistant")
        assert args and "echo: hello" in str(args[0])
        assert port.state == "idle"

        failed = await port.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=resource.kind,
                namespace=resource.metadata.namespace,
                name="broken",
                action="select",
            )
        )
        assert not failed.ok and failed.error_code == "rejected"
        assert read_yaml(config_file())["core"]["profile"] == "switched"
        assert port.state == "idle"
        await port.send("still alive")
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            replies = [
                payload for name, payload in views[0].calls if name == "finish_assistant"
            ]
            if len(replies) >= 2 and "still alive" in str(replies[-1]):
                break
            await anyio.sleep(0.05)
        else:
            raise AssertionError(
                f"runtime stopped after the failed switch: {port.state!r}"
            )
    finally:
        await port.close()
        await host.close()


async def _select_profile(port: Any, name: str) -> Any:
    resource = await _wait_for_profile(port.resources, name)
    return await port.apply_resource_intent(
        ResourceIntent(
            op="action",
            kind=resource.kind,
            namespace=resource.metadata.namespace,
            name=resource.metadata.name,
            action="select",
        )
    )


async def test_local_runtime_profile_select_rebinds_drive_services(
    tmp_path, coco_home, monkeypatch
):
    data = tmp_path / "data"
    monkeypatch.setenv("COCO_DATA_HOME", str(data))
    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    profiles = coco_home / "profiles"
    profiles.mkdir()
    (profiles / "no-sessions.yaml").write_text(
        "plugins: [tools, agent-loop, compaction, clock, context, auto-review, "
        "agent-echo, agent-commands, trace]\n",
        encoding="utf-8",
    )
    (profiles / "no-loop.yaml").write_text(
        "plugins: [sessions, clock, context, agent-echo]\n", encoding="utf-8"
    )
    request = AssemblyRequest(
        profile="echo",
        project=ProjectRef(key="project", root=tmp_path, name="project"),
        config=_config(),
        runtime_id="switch-services",
    )
    host = LocalRuntimeHost(factory)
    port = await host.create(request)
    try:
        await port.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            files = list((data / "sessions" / "sessions").glob("*.jsonl"))
            if files and files[0].read_text(encoding="utf-8") and (
                ("set_review", (True,)) in views[0].calls
            ):
                break
            await anyio.sleep(0.05)
        else:
            raise AssertionError(f"drive did not start; calls={views[0].calls!r}")
        [session_file] = files

        await port.send("/model local/fast")
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if ("show_model", ("local/fast",)) in views[0].calls:
                break
            await anyio.sleep(0.05)
        else:
            raise AssertionError(f"model not selected; calls={views[0].calls!r}")
        before = session_file.read_text(encoding="utf-8")

        assert (await _select_profile(port, "no-sessions")).ok
        await port.send("/sessions")
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if any(
                name == "show_notice"
                and args
                and "sessions plugin is not in this profile" in str(args[0])
                for name, args in views[0].calls
            ):
                break
            await anyio.sleep(0.05)
        else:
            raise AssertionError(f"no notice; calls={views[0].calls!r}")
        await port.send("no session")
        args = await _wait_for(views[0], "finish_assistant")
        assert args and "echo: no session" in str(args[0])
        assert session_file.read_text(encoding="utf-8") == before, (
            "a turn after the sessions plugin was removed must not land on the disposed store"
        )

        assert (await _select_profile(port, "echo")).ok
        await port.send("persisted again")
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            replies = [
                payload for name, payload in views[0].calls if name == "finish_assistant"
            ]
            if any("persisted again" in str(item) for item in replies):
                break
            await anyio.sleep(0.05)
        else:
            raise AssertionError("the switched-back store did not answer")
        assert "persisted again" in session_file.read_text(encoding="utf-8"), (
            "a new sessions store after switching back must land the turn"
        )

        reply = await _select_profile(port, "no-loop")
        assert reply.ok and reply.result["restart"] is False
        await port.send("/tools")
        await port.send("no loop")
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if any(
                name == "show_notice"
                and args
                and "no agent loop in this profile" in str(args[0])
                for name, args in views[0].calls
            ):
                break
            await anyio.sleep(0.05)
        else:
            raise AssertionError(f"no loop notice; calls={views[0].calls!r}")
        assert any(
            name == "show_notice" and args and "unknown command /tools" in str(args[0])
            for name, args in views[0].calls
        ), "the removed commands plugin must not answer /tools"
        assert ("set_review", (False,)) in views[0].calls
        assert port.state == "idle"
    finally:
        await port.close()
        await host.close()


async def test_process_runtime_host_starts_the_daemon(tmp_path, coco_home):
    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    host = ProcessRuntimeHost(factory)
    port = await host.create(_request(tmp_path, "process-1"))
    try:
        assert not hasattr(port, "panel")
        snapshot = await port.start()
        assert snapshot.ref is not None
        assert snapshot.ref.runtime == "process-1"
        assert snapshot.definitions
        assert views and views[0].configured is snapshot
        assert host._proc is not None and host._proc.stdout is not None
        assert isinstance(host._proc.stdout, io.BufferedReader)
        await port.send("/model local/fast")
        await anyio.sleep(0.1)
        await port.send("hello process")
        args = await _wait_for(views[0], "finish_assistant")
        assert args and "echo: hello process" in str(args[0])
    finally:
        await host.close()


async def test_process_runtime_host_default_runtime_ids_are_unique(tmp_path, coco_home):
    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    def request() -> AssemblyRequest:
        return AssemblyRequest(
            profile="echo",
            project=ProjectRef(key="project", root=tmp_path, name="project"),
            config=_config(),
        )

    host = ProcessRuntimeHost(factory)
    port_a = await host.create(request())
    port_b = await host.create(request())
    try:
        assert port_a.ref.runtime != port_b.ref.runtime
        assert len(host._ports) == 2
        snapshot_a = await port_a.start()
        snapshot_b = await port_b.start()
        assert snapshot_a.ref is not None
        assert snapshot_b.ref is not None
        assert snapshot_a.ref.runtime == port_a.ref.runtime
        assert snapshot_b.ref.runtime == port_b.ref.runtime
        await port_a.close()
        assert port_b.state == "idle"
        assert not port_b._closed.is_set()
    finally:
        await host.close()


async def test_process_runtime_host_dispatches_every_frame(tmp_path, coco_home):
    write_yaml(config_file(), _config().plugin_config)
    views: list[CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    host = ProcessRuntimeHost(factory)
    port = await host.create(_request(tmp_path, "process-frames"))
    try:
        await port.start()
        await port.send("/model local/fast")
        await anyio.sleep(0.1)
        messages = [f"frame {index}" for index in range(5)]
        for message in messages:
            await port.send(message)
        deadline = time.monotonic() + 8.0
        replies: list[Any] = []
        while time.monotonic() < deadline:
            replies = [args[0] for name, args in views[0].calls if name == "finish_assistant"]
            if len(replies) >= len(messages):
                break
            await anyio.sleep(0.05)
        assert len(replies) == len(messages)
        for message, reply in zip(messages, replies, strict=True):
            assert f"echo: {message}" in str(reply)
    finally:
        await host.close()


def test_list_resources_survives_concurrent_resource_events():
    """Ref #219: listing resources while the reader thread mutates the map
    must never raise RuntimeError or observe a torn state."""
    import sys

    from coco.api.front import RuntimeRef
    from coco.api.resources import ObjectMeta, Resource, ResourceEvent

    host = ProcessRuntimeHost(lambda ref, port: cast(RuntimeView, object()))
    port = ProcessRuntimePort(
        host,
        RuntimeRef(runtime="r-race"),
        None,
        profile=None,
        project=None,
        config=None,
        new=True,
        resume=None,
        resume_latest=False,
    )

    def writer(stop: threading.Event) -> None:
        index = 0
        while not stop.is_set():
            resource = Resource(
                kind="p/K",
                metadata=ObjectMeta(
                    namespace="", name=f"n{index % 2000}", resource_version=index
                ),
                spec={},
                status={},
            )
            port._apply_resource_event(
                ResourceEvent(
                    op="added" if index % 7 else "deleted",
                    resource=resource,
                    resource_version=index,
                )
            )
            index += 1

    stop = threading.Event()
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # force frequent reader/writer interleaving
    thread = threading.Thread(target=writer, args=(stop,), daemon=True)
    thread.start()
    try:
        for _ in range(500):
            rows, version = port.list_resources()
            assert isinstance(rows, tuple)
            assert version >= 0
    finally:
        stop.set()
        sys.setswitchinterval(previous_interval)
        thread.join(timeout=5)


def test_resource_event_history_stays_bounded():
    """Ref #109: the client-side resource event mirror keeps only the newest
    RESOURCE_HISTORY_LIMIT events; a cursor below the retained floor expires
    while a cursor inside the window still replays the retained events."""
    from coco.api.errors import ResourceCursorExpired
    from coco.api.front import RuntimeRef
    from coco.api.resources import ObjectMeta, Resource, ResourceEvent
    from coco.core.constants import RESOURCE_HISTORY_LIMIT

    host = ProcessRuntimeHost(lambda ref, port: cast(RuntimeView, object()))
    port = ProcessRuntimePort(
        host,
        RuntimeRef(runtime="r-bound"),
        None,
        profile=None,
        project=None,
        config=None,
        new=True,
        resume=None,
        resume_latest=False,
    )

    total = RESOURCE_HISTORY_LIMIT + 20
    for version in range(1, total + 1):
        resource = Resource(
            kind="p/K",
            metadata=ObjectMeta(
                namespace="", name=f"n{version}", resource_version=version
            ),
            spec={},
            status={},
        )
        port._apply_resource_event(
            ResourceEvent(
                op="added", resource=resource, resource_version=version
            )
        )

    assert len(port._resource_events) == RESOURCE_HISTORY_LIMIT
    assert port._resource_floor == total - RESOURCE_HISTORY_LIMIT

    api = port.resources
    assert api is not None

    # A cursor older than the retained window expires.
    with pytest.raises(ResourceCursorExpired):
        api.watch(lambda event: None, since=1)

    # A cursor inside the window still replays the retained events.
    seen: list[Any] = []
    api.watch(seen.append, since=total - RESOURCE_HISTORY_LIMIT)
    assert [event.resource_version for event in seen] == list(
        range(total - RESOURCE_HISTORY_LIMIT + 1, total + 1)
    )
