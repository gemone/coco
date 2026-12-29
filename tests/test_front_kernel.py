"""The shared front kernel, multi-runtime aggregation and wire codecs."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, cast

import anyio
import pytest

from coco.agent.front_kernel import FrontKernel
from coco.agent.loop import AgentLoop
from coco.agent.presentation import ProjectionContext, project
from coco.agent.runtime import wire
from coco.agent.runtime.front import RuntimeFrontHost, RuntimeView
from coco.agent.runtime.local import LocalRuntimeHost
from coco.agent.runtime.process import ProcessRuntimeHost
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.api.assembly import AssemblyRequest, PluginSource, ProjectRef
from coco.api.config import AppConfig
from coco.api.front import (
    DefinitionFrame,
    FrontSnapshot,
    ResourceEventFrame,
    ResourceSnapshotFrame,
)
from coco.api.resources import (
    CommandResult,
    IntentReply,
    ObjectMeta,
    Resource,
    ResourceEvent,
    ResourceIntent,
    ResourceRef,
)
from coco.core.paths import config_file
from coco.core.resources.definitions import load_plugin_resources
from coco.core.yaml import read_yaml, write_yaml
from coco.sessions import SessionStore
from coco.tools.builtin import CodingTools

pytestmark = pytest.mark.anyio


def _definitions() -> tuple[Any, ...]:
    out: list[Any] = []
    for key, cls in (
        ("agent-loop", AgentLoop),
        ("sessions", SessionStore),
        ("tools", CodingTools),
    ):
        out.extend(
            load_plugin_resources(
                PluginSource(key=key, cls=cls, version="0.1.0")
            ).definitions
        )
    return tuple(out)


def _all_definitions() -> tuple[Any, ...]:
    from coco.core.resources.definitions import builtin_definitions

    return (*builtin_definitions("0.1.0"), *_definitions())


def _def(definitions: tuple[Any, ...], kind: str) -> Any:
    return next(item for item in definitions if item.kind == kind)


def _resource(
    definition: Any,
    name: str,
    *,
    spec: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    namespace: str = "",
    version: int = 1,
) -> Resource:
    return Resource(
        kind=definition.type,
        metadata=ObjectMeta(
            namespace=namespace,
            name=name,
            resource_version=version,
            generation=1,
            uid=f"{namespace}-{name}",
        ),
        spec=MappingProxyType(dict(spec or {})),
        status=MappingProxyType(dict(status or {})),
    )


# --- kernel -------------------------------------------------------------------


def test_kernel_projects_context_and_manifest_views_from_plain_fields():
    definitions = _definitions()
    session = _def(definitions, "Session")
    profile = _def(definitions, "Profile")
    tool_call = _def(definitions, "ToolCall")
    model = _def(definitions, "Model")
    kernel = FrontKernel()
    kernel.configure(
        "r1",
        FrontSnapshot(
            ref=None,
            definitions=definitions,
        ),
    )
    kernel.set_session("r1", "s1")
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="r1",
            resources=(
                _resource(
                    session,
                    "s1",
                    namespace="s1",
                    spec={"title": "chat"},
                    status={
                        "title": "chat",
                        "updated": None,
                        "turns": 1,
                        "project": {"key": "", "root": "", "name": ""},
                        "cwd": "",
                        "model": "local/fast",
                        "compacting": False,
                    },
                    version=1,
                ),
                _resource(
                    model,
                    "local/fast",
                    spec={
                        "provider": "local",
                        "name": "fast",
                        "wire_id": "echo-1",
                        "label": "local / fast (echo-1)",
                        "type": "echo",
                        "params": {},
                        "meta": {},
                    },
                ),
                _resource(
                    profile,
                    "code",
                    spec={"name": "code", "summary": "tools"},
                    status={"current": True},
                ),
                _resource(
                    tool_call,
                    "c1",
                    namespace="s1",
                    spec={"session": "s1", "call": "c1", "tool": "edit", "args": {}},
                    status={
                        "phase": "succeeded",
                        "headline": "edit a.py",
                        "meta": "",
                        "detail": "",
                        "body": "+new",
                        "failed": False,
                        "duration": 0.25,
                        "syntax": "diff",
                    },
                ),
            ),
            resource_version=4,
        )
    )
    context = kernel.context("r1")
    assert context.session == "s1"
    assert context.model == "local/fast"
    assert context.profile == "code"
    projected = kernel.views(
        runtime="r1", surface="inline", kind=tool_call.type
    )[0]
    assert projected.view.data["body"] == "+new"
    assert projected.view.data["format"] == "code"
    assert projected.view.data["syntax"] == "diff"
    directed = kernel.views(runtime="r1", surface="status", kind=model.type)
    assert directed[0].data["value"] == "local / fast (echo-1)"
    assert projected.identity.startswith("r1:")
    # The UI manifest projects the plain body; presentation stays UI-side.
    resource = kernel.resource("r1", tool_call.type, "s1", "c1")
    assert resource is not None
    plain = project(
        TUI_MANIFEST, tool_call, [resource], ProjectionContext(session="s1")
    )[0]
    assert plain.data["body"] == "+new"
    assert plain.data["format"] == "code"
    assert plain.data["syntax"] == "diff"


def test_ui_manifest_formatting_stays_on_the_ui_side():
    definitions = _definitions()
    tool_call = _def(definitions, "ToolCall")
    resource = _resource(
        tool_call,
        "c1",
        namespace="s1",
        spec={"session": "s1", "call": "c1", "tool": "edit", "args": {}},
        status={
            "phase": "succeeded",
            "headline": "edit a.py",
            "meta": "",
            "detail": "",
            "body": "x = 1",
            "failed": False,
            "duration": 0.5,
            "syntax": "python",
        },
    )
    tui = project(TUI_MANIFEST, tool_call, [resource], ProjectionContext())[0]
    assert tui.data["format"] == "code"
    assert tui.data["syntax"] == "python"
    assert tui.data["body"] == "x = 1"


def test_kernel_aggregates_surfaces_across_runtimes_with_runtime_prefix():
    definitions = _all_definitions()
    approval_def = _def(definitions, "Approval")
    task_def = _def(definitions, "Task")
    notice_def = _def(definitions, "Notice")
    status_def = _def(definitions, "Model")
    kernel = FrontKernel()
    for runtime in ("alpha", "beta"):
        kernel.configure(runtime, FrontSnapshot(definitions=definitions))
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="alpha",
            resources=(
                _resource(
                    approval_def,
                    "a1",
                    namespace="s1",
                    spec={
                        "session": "s1",
                        "call": "c1",
                        "tool": "write_file",
                        "preview": "write a.py",
                        "facts": {"cwd": "/w", "read_only": False},
                        "question": "write a.py?",
                    },
                    status={"decision": "pending"},
                ),
                _resource(
                    task_def,
                    "t1",
                    spec={"command": "pytest", "cwd": "/w", "session": "s1"},
                    status={
                        "state": "failed",
                        "exit_code": 1,
                        "started_at": 1.0,
                        "finished_at": 2.0,
                        "log_tail": "boom",
                    },
                ),
                _resource(
                    status_def,
                    "local/fast",
                    spec={
                        "provider": "local",
                        "name": "fast",
                        "wire_id": "echo-1",
                        "label": "alpha model",
                        "type": "echo",
                        "params": {},
                        "meta": {},
                    },
                ),
            ),
            resource_version=3,
        )
    )
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="beta",
            resources=(
                _resource(
                    approval_def,
                    "a2",
                    namespace="s2",
                    spec={
                        "session": "s2",
                        "call": "c2",
                        "tool": "run_command",
                        "preview": "run ls",
                        "facts": {"cwd": "/w", "read_only": False},
                        "question": "run ls?",
                    },
                    status={"decision": "pending"},
                ),
                _resource(
                    notice_def,
                    "n1",
                    spec={
                        "level": "warning",
                        "text": "beta notice",
                        "source": "test",
                        "session": None,
                        "dismissed": False,
                    },
                    status={
                        "level": "warning",
                        "text": "beta notice",
                        "source": "test",
                        "session": None,
                        "dismissed": False,
                    },
                ),
                _resource(
                    status_def,
                    "other/fast",
                    spec={
                        "provider": "other",
                        "name": "fast",
                        "wire_id": "x-1",
                        "label": "beta model",
                        "type": "echo",
                        "params": {},
                        "meta": {},
                    },
                ),
            ),
            resource_version=2,
        )
    )
    inbox_views = kernel.aggregate("inbox")
    assert {view.runtime for view in inbox_views} == {"alpha", "beta"}
    assert all(view.identity.startswith(f"{view.runtime}:") for view in inbox_views)
    items = kernel.items("inbox")
    assert len(items) == 2
    assert {item.runtime for item in items} == {"alpha", "beta"}
    assert len({item.identity for item in items}) == len(items)
    status_items = kernel.items("status")
    assert {item.runtime for item in status_items} == {"alpha", "beta"}
    assert {item.payload["value"] for item in status_items} == {
        "local / fast (echo-1)",
        "other / fast (x-1)",
    }
    # Runtime-prefixed views project independently.
    beta_inbox = kernel.views(runtime="beta", surface="inbox")
    assert all(item.runtime == "beta" for item in beta_inbox)
    assert kernel.views(runtime="alpha", surface="inbox") != beta_inbox
    # Inspector aggregation is derived from declarations, not a kind.
    assert all(
        view.surface == "inspector" for view in kernel.aggregate("inspector")
    )


def test_kernel_action_intents_and_forms():
    definitions = _definitions()
    provider_def = _def(definitions, "Provider")
    kernel = FrontKernel()
    kernel.configure("r1", FrontSnapshot(definitions=definitions))
    form = kernel.action_form(
        "r1", provider_def.type, "add-model", namespace="", name="local"
    )
    assert form is not None and form.view.component == "form"
    intent = kernel.intent_for_view(form, "add-model", args={"name": "slow"})
    assert intent.kind == provider_def.type
    assert intent.name == "local"
    assert intent.action == "add-model"
    spec = kernel.action_spec("r1", provider_def.type, "add-provider")
    assert spec is not None and spec["kind_level"] is True
    assert spec["label"] == "add provider"
    assert kernel.action_spec("r1", provider_def.type, "nope") is None


def test_kernel_apply_definition_event_updates_resources():
    definitions = _definitions()
    session = _def(definitions, "Session")
    kernel = FrontKernel()
    kernel.apply_definitions(DefinitionFrame(runtime="r", definitions=definitions))
    resource = _resource(session, "s1", spec={"title": "a"})
    kernel.apply_event(ResourceEventFrame(runtime="r", event=ResourceEvent(op="added", resource=resource, resource_version=1)))
    assert kernel.resource("r", session.type, "", "s1") == resource
    deleted = ResourceEvent(op="deleted", resource=resource, resource_version=2)
    kernel.apply_event(ResourceEventFrame(runtime="r", event=deleted))
    assert kernel.resource("r", session.type, "", "s1") is None


# --- wire codec -----------------------------------------------------------------


def test_wire_round_trips_field_only_definitions_resources_intents_and_replies():
    definitions = _definitions()
    for definition in definitions:
        decoded = wire.decode_definition(wire.encode_definition(definition))
        assert decoded.type == definition.type
        assert decoded.scope == definition.scope
        assert decoded.retention == definition.retention
        assert decoded.schema.hash == definition.schema.hash
        assert not hasattr(decoded, "views")
        assert [action.name for action in decoded.actions] == [
            action.name for action in definition.actions
        ]
        assert not hasattr(decoded.actions[0], "label") if decoded.actions else True
        assert decoded.immutable == definition.immutable
        assert decoded.version == definition.version
        assert decoded.schema_hash == definition.schema_hash
    approval = _def(definitions, "Approval")
    resource = _resource(
        approval,
        "a1",
        namespace="s1",
        spec={
            "session": "s1",
            "call": "c1",
            "tool": "write_file",
            "preview": "write a.py",
            "facts": {"cwd": "/w", "read_only": False},
            "question": "write a.py?",
        },
        status={"decision": "pending"},
    )
    decoded = wire.decode_resource(wire.encode_resource(resource))
    assert decoded.kind == approval.type
    assert decoded.metadata.uid == resource.metadata.uid
    assert decoded.metadata.namespace == "s1"
    assert decoded.metadata.resource_version == 1
    assert decoded.spec["preview"] == "write a.py"
    assert decoded.status == {"decision": "pending"}

    event = ResourceEvent(op="modified", resource=resource, resource_version=4)
    decoded_event = wire.decode_resource_event(wire.encode_resource_event(event))
    assert decoded_event.op == "modified"
    assert decoded_event.resource_version == 4
    assert decoded_event.resource.kind == event.resource.kind
    assert decoded_event.resource.metadata == event.resource.metadata
    assert decoded_event.resource.spec["question"] == "write a.py?"
    assert decoded_event.resource.status == {"decision": "pending"}

    intent = ResourceIntent(
        op="patch",
        kind=approval.type,
        namespace="s1",
        name="a1",
        spec={"question": "next"},
        action="allow",
        args={"x": ["a"]},
        resource_version=4,
        request_id="r1",
    )
    decoded_intent = wire.decode_intent(wire.encode_intent(intent))
    assert decoded_intent.kind == intent.kind
    assert decoded_intent.spec == intent.spec
    assert decoded_intent.args["x"] == ["a"]

    ref = ResourceRef(kind=approval.type, namespace="s1", name="a1")
    reply = IntentReply(
        request_id="r1",
        ok=True,
        result=CommandResult(level="warning", text="careful"),
        resources=(ref,),
    )
    decoded_reply = wire.decode_intent_reply(wire.encode_intent_reply(reply))
    assert decoded_reply.request_id == "r1"
    assert decoded_reply.ok is True
    assert decoded_reply.result == CommandResult(level="warning", text="careful")
    assert decoded_reply.resources == (ref,)
    failure = IntentReply(
        request_id="r2",
        ok=False,
        error="spec.title: required",
        error_code="validation",
        error_field="spec.title",
    )
    decoded_failure = wire.decode_intent_reply(wire.encode_intent_reply(failure))
    assert decoded_failure.error == "spec.title: required"
    assert decoded_failure.error_code == "validation"
    assert decoded_failure.error_field == "spec.title"
    encoded_definition = wire.encode_definition(approval)
    assert "views" not in encoded_definition
    for action in encoded_definition["actions"]:
        assert "label" not in action and "tone" not in action and "key" not in action


def test_snapshot_carries_definitions_without_ui_capabilities():
    definitions = _definitions()
    snapshot = FrontSnapshot(ref=None, definitions=definitions)
    encoded = wire.encode_snapshot(snapshot)
    assert "capabilities" not in encoded
    assert "status_left" not in encoded and "status_right" not in encoded
    assert "labels" not in encoded and "commands" not in encoded
    decoded = wire.decode_snapshot(encoded)
    assert [item.type for item in decoded.definitions] == [
        item.type for item in definitions
    ]


# --- local runtime resource channel ---------------------------------------------


class _CapturingView:
    def __init__(self, ref: Any, port: Any) -> None:
        self.ref = ref
        self.port = port

    def configure(self, snapshot: Any) -> None:
        self.snapshot = snapshot

    def close(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any) -> None:
            return None

        return call


async def _wait_until(predicate: Any, timeout: float = 5.0) -> Any:
    with anyio.fail_after(timeout):
        while True:
            value = predicate()
            if value:
                return value
            await anyio.sleep(0.02)


@pytest.fixture
def res_homes(tmp_path, monkeypatch):
    for name, key in (
        ("config", "COCO_CONFIG_HOME"),
        ("state", "COCO_STATE_HOME"),
        ("data", "COCO_DATA_HOME"),
    ):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    return tmp_path


async def test_local_runtime_port_exposes_definitions_list_watch_and_intents(res_homes):
    config_path = config_file()
    write_yaml(
        config_path,
        {
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "echo-1"}},
                }
            }
        },
    )
    views: list[_CapturingView] = []

    def factory(ref: Any, port: Any) -> RuntimeView:
        view = _CapturingView(ref, port)
        views.append(view)
        return cast(RuntimeView, view)

    host = LocalRuntimeHost(factory)
    request = AssemblyRequest(
        profile="echo",
        project=ProjectRef(key="proj", root=res_homes, name="proj"),
        config=AppConfig(
            plugin_config={
                "provider": {
                    "local": {"type": "echo", "model": {"fast": {"id": "echo-1"}}}
                }
            }
        ),
        runtime_id="local-res",
    )
    port = await host.create(request)
    try:
        snapshot = await port.start()
        assert snapshot is not None and snapshot.definitions
        assert any(item.type.endswith("/Model") for item in snapshot.definitions)
        resources_api = port.resources
        assert resources_api is not None
        assert resources_api.definitions()

        # The catalog projection activates once the resource front is provided.
        models = await _wait_until(
            lambda: [
                resource
                for resource in resources_api.list()[0]
                if resource.kind.endswith("/Model")
            ]
            or None
        )
        assert any(resource.spec.get("name") == "fast" for resource in models)
        model = next(item for item in models if item.spec.get("name") == "fast")

        events: list[ResourceEvent] = []
        watch = resources_api.watch(events.append)
        reply = await port.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=model.kind,
                namespace=model.metadata.namespace,
                name=model.metadata.name,
                action="set-effort",
                args={"level": "high"},
            )
        )
        assert reply.ok and reply.result["reasoning_effort"] == "high"
        assert await _wait_until(lambda: events or None)
        assert any(event.resource.metadata.name == model.metadata.name for event in events)
        assert any(event.resource.kind == model.kind for event in events)
        assert (
            read_yaml(config_path, what="configuration")["provider"]["local"][
                "model"
            ]["fast"]["params"]["reasoning_effort"]
            == "high"
        )
        watch.cancel()
        assert watch.cancelled

        bad = await port.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=model.kind,
                namespace=model.metadata.namespace,
                name=model.metadata.name,
                action="explode",
            )
        )
        assert not bad.ok and "unknown action" in bad.error and bad.error_code == "unknown_action"
    finally:
        await port.close()
        await host.close()


async def test_process_runtime_port_round_trips_resources_and_watch(res_homes):
    config_path = config_file()
    write_yaml(
        config_path,
        {
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "echo-1"}},
                }
            }
        },
    )

    def factory(ref: Any, port: Any) -> RuntimeView:
        return cast(RuntimeView, _CapturingView(ref, port))

    host = ProcessRuntimeHost(factory)
    request = AssemblyRequest(
        profile="echo",
        project=ProjectRef(key="proj", root=res_homes, name="proj"),
        config=AppConfig(
            plugin_config={
                "provider": {
                    "local": {"type": "echo", "model": {"fast": {"id": "echo-1"}}}
                }
            }
        ),
        runtime_id="process-res",
    )
    port = await host.create(request)
    try:
        snapshot = await port.start()
        assert snapshot is not None
        resources_api = port.resources
        assert resources_api is not None
        await _wait_until(
            lambda: any(
                item.type.endswith("/Model")
                for item in resources_api.definitions()
            )
        )
        models = await _wait_until(
            lambda: [
                resource
                for resource in resources_api.list()[0]
                if resource.kind.endswith("/Model")
            ]
            or None
        )
        model = next(item for item in models if item.spec.get("name") == "fast")
        events: list[ResourceEvent] = []
        watch = resources_api.watch(events.append)
        reply = await port.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=model.kind,
                namespace=model.metadata.namespace,
                name=model.metadata.name,
                action="set-effort",
                args={"level": "low"},
            )
        )
        assert reply.ok and reply.result["reasoning_effort"] == "low"
        await _wait_until(lambda: events or None)
        assert any(event.resource.kind == model.kind for event in events)
        watch.cancel()
        bad = await port.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind=model.kind,
                namespace=model.metadata.namespace,
                name=model.metadata.name,
                action="explode",
            )
        )
        assert not bad.ok and "unknown action" in bad.error and bad.error_code == "unknown_action"
    finally:
        await port.close()
        await host.close()
