"""Reconcile queue merging, backoff, cancellation and action dispatch."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import anyio
import pytest

import coco.core.constants as constants
from coco.api.models import Event, EventKind
from coco.api.resources import (
    ActionResult,
    CommandResult,
    Resource,
    ResourceController,
    ResourceIntent,
)
from coco.core.discovery import PluginSource
from coco.core.resources.definitions import load_plugin_resources
from coco.core.resources.runtime import ResourceRuntime
from coco.core.resources.store import MemoryStore

pytestmark = pytest.mark.anyio

DOC_YAML = """
kind: Doc
scope: user
retention: durable
spec:
  title: {type: text, default: ""}
  count: {type: int, default: 0}
status:
  seen: {type: text, default: ""}
concurrency: {concurrency}
actions:
  slow: {}
  ping:
    kind_level: true
    input:
      value: {type: int, default: 1}
"""


def resources_for(tmp_path: Path, *, concurrency: int = 1) -> Any:
    root = tmp_path / f"pkg_{uuid.uuid4().hex[:8]}"
    (root / "resources").mkdir(parents=True)
    (root / "resources" / "doc.yaml").write_text(
        DOC_YAML.replace("{concurrency}", str(concurrency)), encoding="utf-8"
    )
    module_name = f"reconcile_test_{uuid.uuid4().hex[:8]}"
    module_file = root / f"{module_name}.py"
    module_file.write_text(
        "from coco.api.plugin import Plugin\n"
        "class TestPlugin(Plugin):\n"
        "    resource_files = ('resources/*.yaml',)\n"
        "    migration_dir = None\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location(module_name, module_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return load_plugin_resources(
        PluginSource(key="p", cls=module.TestPlugin, dist="p", version="0.1.0")
    )


class QueueController(ResourceController):
    def __init__(self) -> None:
        self.calls: list[Resource] = []
        self.gate: anyio.Event | None = None
        self.started: anyio.Event | None = None
        self.block_first = False
        self.fail_times = 0
        self.active = 0
        self.max_active = 0
        self.action_calls: list[tuple[Resource | None, str, dict[str, Any]]] = []
        self.action_gate: anyio.Event | None = None
        self.action_started: anyio.Event | None = None
        self.action_block_first = False
        self.action_result: ActionResult | CommandResult | str | None = None
        self.cancelled = False

    async def reconcile(self, resource: Resource, api: Any) -> None:
        self.calls.append(resource)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.block_first and len(self.calls) in (1, 2):
                assert self.started is not None and self.gate is not None
                self.started.set()
                await self.gate.wait()
            if self.fail_times > 0:
                self.fail_times -= 1
                raise RuntimeError("boom")
            await api.status({"seen": resource.spec.get("title", "")})
        except anyio.get_cancelled_exc_class():
            self.cancelled = True
            raise
        finally:
            self.active -= 1

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: Any,
    ) -> ActionResult | CommandResult | str | None:
        del api
        self.action_calls.append((resource, action, dict(args)))
        if self.action_block_first and len(self.action_calls) == 1:
            assert self.action_started is not None and self.action_gate is not None
            self.action_started.set()
            await self.action_gate.wait()
        return self.action_result

    async def on_deleted(self, resource: Resource) -> None:
        del resource


async def make_runtime(
    tmp_path: Path,
    tg: Any,
    *,
    concurrency: int = 1,
    emit: Callable[[Event], None] | None = None,
) -> tuple[ResourceRuntime, QueueController]:
    loaded = resources_for(tmp_path, concurrency=concurrency)
    runtime = ResourceRuntime(
        resources=(loaded,),
        store=MemoryStore(),
        task_group=tg,
        emit=emit,
    )
    controller = QueueController()
    runtime.register_controller("p", "Doc", controller)
    return runtime, controller


async def create_doc(runtime: ResourceRuntime, name: str, title: str = "") -> Any:
    return await runtime.apply(
        ResourceIntent(
            op="create",
            kind="p/Doc",
            name=name,
            spec={"title": title},
            request_id=f"create-{name}",
        )
    )


async def patch_doc(runtime: ResourceRuntime, name: str, title: str) -> Any:
    return await runtime.apply(
        ResourceIntent(op="patch", kind="p/Doc", name=name, spec={"title": title})
    )


async def test_reconcile_triggers_merge_to_one_extra_run_when_controller_is_blocked(tmp_path):
    async with anyio.create_task_group() as tg:
        runtime, controller = await make_runtime(tmp_path, tg)
        controller.block_first = True
        controller.started = anyio.Event()
        controller.gate = anyio.Event()
        assert (await create_doc(runtime, "a", "v0")).ok
        with anyio.fail_after(2):
            await controller.started.wait()
        assert len(controller.calls) == 1
        # Several triggers while the first reconcile runs collapse into one rerun.
        assert (await patch_doc(runtime, "a", "v1")).ok
        assert (await patch_doc(runtime, "a", "v2")).ok
        assert (await patch_doc(runtime, "a", "v3")).ok
        controller.gate.set()
        await anyio.sleep(0.05)
        assert len(controller.calls) == 2
        result = runtime.get("p/Doc", "", "a")
        assert result is not None and result.spec["title"] == "v3"
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_initial_burst_before_first_run_is_coalesced(tmp_path):
    async with anyio.create_task_group() as tg:
        runtime, controller = await make_runtime(tmp_path, tg)
        # No await between writes: the queued worker has not started yet, so all
        # triggers coalesce into one reconcile of the final spec.
        assert (await create_doc(runtime, "a", "v0")).ok
        assert (await patch_doc(runtime, "a", "v1")).ok
        assert (await patch_doc(runtime, "a", "v2")).ok
        await anyio.sleep(0.05)
        assert len(controller.calls) == 1
        assert controller.calls[0].spec["title"] == "v2"
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_reconcile_failure_backs_off_and_resets_after_success(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "RESOURCE_BACKOFF_BASE", 0.01)
    monkeypatch.setattr(constants, "RESOURCE_BACKOFF_CAP", 0.04)
    events: list[Event] = []
    async with anyio.create_task_group() as tg:
        runtime, controller = await make_runtime(tmp_path, tg, emit=events.append)
        controller.fail_times = 2
        assert (await create_doc(runtime, "a", "v0")).ok
        with anyio.fail_after(2):
            while len(controller.calls) < 3:
                await anyio.sleep(0.01)
        errors = [
            event
            for event in events
            if event.kind == EventKind.ERROR and (event.detail or {}).get("category") == "resource"
        ]
        assert len(errors) == 2
        assert all("boom" in str((event.detail or {}).get("text", "")) for event in errors)
        result = runtime.get("p/Doc", "", "a")
        assert result is not None and result.status["seen"] == "v0"

        # A failure after a success starts again at the base delay (backoff reset).
        controller.fail_times = 1
        assert (await patch_doc(runtime, "a", "v1")).ok
        with anyio.fail_after(2):
            while len(controller.calls) < 5:
                await anyio.sleep(0.01)
        result = runtime.get("p/Doc", "", "a")
        assert result is not None and result.status["seen"] == "v1"
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_dispose_cancels_queued_and_in_flight_reconciles(tmp_path):
    async with anyio.create_task_group() as tg:
        runtime, controller = await make_runtime(tmp_path, tg)
        controller.block_first = True
        controller.started = anyio.Event()
        controller.gate = anyio.Event()
        assert (await create_doc(runtime, "a", "v0")).ok
        with anyio.fail_after(2):
            await controller.started.wait()
        assert (await create_doc(runtime, "b", "v0")).ok
        with anyio.fail_after(2):
            await runtime.dispose_owner("p")
        assert controller.cancelled is True
        assert len(controller.calls) == 1
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_kind_concurrency_limits_parallel_reconciles(tmp_path):
    async with anyio.create_task_group() as tg:
        runtime, controller = await make_runtime(tmp_path, tg, concurrency=2)
        controller.block_first = True
        controller.started = anyio.Event()
        controller.gate = anyio.Event()
        assert (await create_doc(runtime, "a", "v0")).ok
        assert (await create_doc(runtime, "b", "v0")).ok
        assert (await create_doc(runtime, "c", "v0")).ok
        with anyio.fail_after(2):
            await controller.started.wait()
        await anyio.sleep(0.05)
        assert controller.active == 2
        assert controller.max_active == 2
        controller.gate.set()
        with anyio.fail_after(2):
            while len(controller.calls) < 3:
                await anyio.sleep(0.01)
        assert controller.max_active <= 2
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_actions_are_serialized_per_resource_and_kind_level(tmp_path):
    async with anyio.create_task_group() as tg:
        runtime, controller = await make_runtime(tmp_path, tg)
        assert (await create_doc(runtime, "a", "v0")).ok
        await anyio.sleep(0.02)
        controller.action_block_first = True
        controller.action_started = anyio.Event()
        controller.action_gate = anyio.Event()
        replies: list[Any] = []

        async def send(name: str, action: str, args: dict[str, Any] | None = None) -> None:
            replies.append(
                await runtime.apply(
                    ResourceIntent(
                        op="action",
                        kind="p/Doc",
                        name=name,
                        action=action,
                        args=args or {},
                    )
                )
            )

        async with anyio.create_task_group() as actions:
            actions.start_soon(send, "a", "slow")
            with anyio.fail_after(2):
                await controller.action_started.wait()
            actions.start_soon(send, "a", "slow")
            await anyio.sleep(0.05)
            assert len(controller.action_calls) == 1
            actions.start_soon(send, "a", "slow")
            await anyio.sleep(0.02)
            assert len(controller.action_calls) == 1
            controller.action_gate.set()
        assert len(controller.action_calls) == 3
        assert all(reply.ok for reply in replies)
        assert all(
            resource is not None and resource.metadata.name == "a"
            for resource, _, _ in controller.action_calls
        )

        # Kind-level action: controller receives no resource target and calls
        # serialize on the kind key.
        controller.action_calls.clear()
        controller.action_block_first = True
        controller.action_started = anyio.Event()
        controller.action_gate = anyio.Event()
        async with anyio.create_task_group() as actions:
            actions.start_soon(send, "", "ping", {"value": 2})
            with anyio.fail_after(2):
                await controller.action_started.wait()
            actions.start_soon(send, "", "ping", {"value": 3})
            await anyio.sleep(0.05)
            assert len(controller.action_calls) == 1
            controller.action_gate.set()
        assert len(controller.action_calls) == 2
        assert all(resource is None for resource, _, _ in controller.action_calls)
        assert [args["value"] for _, _, args in controller.action_calls] == [2, 3]
        await runtime.shutdown()
        tg.cancel_scope.cancel()


async def test_start_resyncs_loaded_resources_once(tmp_path):
    async with anyio.create_task_group() as tg:
        loaded = resources_for(tmp_path)
        store = MemoryStore()
        # Seed a persisted row before the runtime starts.
        from coco.core.resources.store import StoredRow

        definition = next(d for d in loaded.definitions if d.kind == "Doc")
        store.create_row(
            StoredRow(
                kind=definition.type,
                namespace="",
                name="seeded",
                uid="uid-1",
                schema_version=definition.version,
                schema_hash=definition.schema_hash,
                labels={},
                annotations={},
                resource_version=0,
                generation=1,
                created_at=1.0,
                spec={"title": "seeded", "count": 0},
                status={"seen": ""},
            )
        )
        runtime = ResourceRuntime(resources=(loaded,), store=store, task_group=tg)
        controller = QueueController()
        runtime.register_controller("p", "Doc", controller)
        await runtime.start()
        with anyio.fail_after(2):
            while len(controller.calls) < 1:
                await anyio.sleep(0.01)
        await anyio.sleep(0.05)
        assert len(controller.calls) == 1
        assert controller.calls[0].metadata.name == "seeded"
        await runtime.shutdown()
        tg.cancel_scope.cancel()
