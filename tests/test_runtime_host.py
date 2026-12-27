"""Runtime hosts: local threads and the stdio daemon speak the same contract."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, cast

import anyio
import pytest
from coco.agent.runtime.front import RuntimeView
from coco.agent.runtime.local import LocalRuntimeHost
from coco.agent.runtime.process import ProcessRuntimeHost
from coco.api.assembly import AssemblyRequest, ProjectRef
from coco.api.config import AppConfig
from coco.core.paths import config_file
from coco.core.yaml import write_yaml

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
