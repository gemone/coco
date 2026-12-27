"""Field-only resource contract, UI-owned presentation and the process protocol."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import anyio
import pytest

import coco.agent.runtime.wire as wire
from coco.agent.front_kernel import FrontKernel
from coco.agent.loop import AgentLoop
from coco.agent.presentation import (
    BODY_FORMATS,
    COMMON_ACTIONS,
    COMMON_VIEWS,
    FORMATS,
    SCALAR_FORMATS,
    ActionPresentation,
    ProjectionContext,
    project,
)
from coco.agent.runtime.front import RuntimeView
from coco.agent.runtime.process import ProcessRuntimeHost
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.api.assembly import AssemblyRequest, PluginSource, ProjectRef
from coco.api.config import AppConfig
from coco.api.front import FrontSnapshot, ResourceSnapshotFrame
from coco.api.resources import ResourceIntent
from coco.api.yaml import loads
from coco.core.paths import config_file
from coco.core.resources.definitions import (
    builtin_definitions,
    load_plugin_resources,
)
from coco.core.yaml import write_yaml
from coco.flet.presentation import FLET_MANIFEST
from coco.sessions import SessionStore
from coco.skill import Skills
from coco.tools.builtin import CodingTools

pytestmark = pytest.mark.anyio


def _shipped_definitions() -> tuple[Any, ...]:
    defs: list[Any] = list(builtin_definitions("0.1.0"))
    for key, cls in (
        ("agent-loop", AgentLoop),
        ("sessions", SessionStore),
        ("tools", CodingTools),
        ("skill", Skills),
    ):
        defs.extend(load_plugin_resources(PluginSource(key=key, cls=cls, version="0.1.0")).definitions)
    return tuple(defs)


def _walk_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        out = set(value)
        for item in value.values():
            out |= _walk_keys(item)
        return out
    if isinstance(value, list):
        out: set[str] = set()
        for item in value:
            out |= _walk_keys(item)
        return out
    return set()


def test_resource_yaml_is_field_and_action_only():
    paths = sorted(path for path in Path("packages").glob("*/src/**/resources/*.yaml"))
    assert paths
    for path in paths:
        data = loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert set(data) <= {
            "kind",
            "scope",
            "retention",
            "spec",
            "status",
            "actions",
            "immutable",
            "concurrency",
        }, path
        assert "views" not in data, path
        actions = data.get("actions") or {}
        for name, decl in actions.items():
            assert set(decl or {}) <= {"kind_level", "args", "input"}, (path, name)
        for section in ("spec", "status"):
            fields = data.get(section) or {}
            for name, decl in fields.items():
                assert name not in {"label", "tone", "slot", "placement"}
                if isinstance(decl, dict):
                    assert decl.get("type") != "nodes", (path, name)


def test_builtin_and_shipped_definitions_are_presentation_free():
    for definition in _shipped_definitions():
        assert not hasattr(definition, "views")
        for action in definition.actions:
            assert not hasattr(action, "label")
            assert not hasattr(action, "tone")
            assert not hasattr(action, "key")
        for field in (*definition.schema.spec, *definition.schema.status):
            assert field.type != "nodes"
            assert field.name not in {"label", "tone", "slot", "placement"}


def test_each_ui_manifest_covers_every_shipped_kind_and_action():
    definitions = _shipped_definitions()
    for manifest in (TUI_MANIFEST, FLET_MANIFEST):
        for definition in definitions:
            assert manifest.views_for(definition.type), definition.type
            for action in definition.actions:
                table = manifest._table(manifest.actions, definition.type)
                assert action.name in table, (definition.type, action.name)


def test_same_plain_resource_projects_in_each_ui_process():
    definitions = {item.kind: item for item in _shipped_definitions()}
    model = definitions["Model"]
    from coco.api.resources import ObjectMeta, Resource

    resource = Resource(
        kind=model.type,
        metadata=ObjectMeta(namespace="", name="local/fast", resource_version=2),
        spec={
            "provider": "local",
            "name": "fast",
            "wire_id": "echo-1",
            "type": "echo",
            "params": {},
            "meta": {},
        },
        status={},
    )
    context = ProjectionContext(model="local/fast")
    tui = project(TUI_MANIFEST, model, [resource], context)
    flet = project(FLET_MANIFEST, model, [resource], context)
    assert tui == flet
    rows = next(view for view in tui if view.component == "list").data["rows"]
    assert rows[0]["values"]["model"] == "local / fast (echo-1)"


def test_wire_frames_carry_no_view_or_capability_data():
    definitions = _shipped_definitions()
    snapshot = wire.encode_snapshot(FrontSnapshot(ref=None, definitions=definitions))
    encoded_definition = wire.encode_definition(definitions[0])
    assert "views" not in encoded_definition
    assert all(
        "label" not in action and "tone" not in action and "key" not in action
        for action in encoded_definition["actions"]
    )
    assert not ({"capabilities", "status_left", "status_right", "front"} & set(snapshot))
    assert {"definitions"} <= set(snapshot)
    # A plain resource crosses as metadata/spec/status only.
    resource = {
        "kind": "agent-loop/Model",
        "metadata": {"namespace": "", "name": "m", "resource_version": 1},
        "spec": {"provider": "p", "name": "n", "wire_id": "id", "type": "echo", "params": {}, "meta": {}},
        "status": {},
    }
    assert {"kind", "metadata", "spec", "status"} == set(resource)
    assert wire.WIRE_VERSION >= 2


class _Capturing:
    def __init__(self, ref: Any, port: Any) -> None:
        self.ref = ref
        self.port = port
        self.calls: list[str] = []

    def configure(self, snapshot: Any) -> None:
        self.calls.append("configure")

    def close(self) -> None:
        self.calls.append("close")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any) -> None:
            self.calls.append(name)

        return call


async def _wait_until(predicate: Any, timeout: float = 8.0) -> Any:
    with anyio.fail_after(timeout):
        while True:
            value = predicate()
            if value:
                return value
            await anyio.sleep(0.02)


@pytest.fixture
def homes(tmp_path, monkeypatch):
    for name, key in (
        ("config", "COCO_CONFIG_HOME"),
        ("state", "COCO_STATE_HOME"),
        ("data", "COCO_DATA_HOME"),
    ):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    return tmp_path


async def test_out_of_process_ui_projects_resources_and_replays_cursor(homes):
    write_yaml(
        config_file(),
        {
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "echo-1"}},
                }
            }
        },
    )
    host = ProcessRuntimeHost(lambda ref, port: cast(RuntimeView, _Capturing(ref, port)))
    port = await host.create(
        AssemblyRequest(
            profile="echo",
            project=ProjectRef(key="proj", root=homes, name="proj"),
            config=AppConfig(
                plugin_config={
                    "provider": {
                        "local": {
                            "type": "echo",
                            "model": {"fast": {"id": "echo-1"}},
                        }
                    }
                }
            ),
            runtime_id="ui-process",
        )
    )
    try:
        snapshot = await port.start()
        assert snapshot.definitions
        api = port.resources
        assert api is not None

        def ready_snapshot() -> tuple[tuple[Any, ...], int] | None:
            rows, current = api.list()
            if any(resource.kind.endswith("/Model") for resource in rows):
                return tuple(rows), current
            return None

        resources, version = await _wait_until(ready_snapshot)
        # The UI process builds its own kernel and projects locally from the
        # definitions and plain resources it received over the wire.
        kernel = FrontKernel(FLET_MANIFEST)
        kernel.configure("ui-process", snapshot)
        kernel.apply_snapshot(
            ResourceSnapshotFrame(runtime="ui-process", resources=resources, resource_version=version)
        )
        model = next(item for item in resources if item.kind.endswith("/Model"))
        before = model.metadata.resource_version
        cursor = version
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
        assert reply.resources and reply.resources[0].name == model.metadata.name
        assert not hasattr(reply, "view") and not hasattr(reply, "notice")
        replayed: list[Any] = []
        watch = api.watch(replayed.append, since=version)
        await _wait_until(
            lambda: any(
                event.resource.kind == model.kind and event.resource.metadata.resource_version > before
                for event in replayed
            )
        )
        # A fresh cursor watch replays events after the requested version.
        cursor_events: list[Any] = []
        cursor_watch = api.watch(cursor_events.append, since=cursor)
        assert any(
            event.resource.kind == model.kind and event.resource.metadata.resource_version > before
            for event in cursor_events
        )
        watch.cancel()
        cursor_watch.cancel()
    finally:
        await port.close()
        await host.close()


def test_ui_manifests_use_closed_formats_with_a_separate_syntax_hint():
    assert set(FORMATS) == set(SCALAR_FORMATS) | set(BODY_FORMATS)

    def formats(value: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(value, dict):
            raw = value.get("format")
            if isinstance(raw, str):
                found.add(raw)
            for item in value.values():
                found |= formats(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                found |= formats(item)
        return found

    for manifest in (TUI_MANIFEST, FLET_MANIFEST):
        for views in manifest.views.values():
            for view in views:
                assert formats(dict(view.config)) <= set(FORMATS), view.name
        tool = next(v for v in manifest.views_for("ToolCall") if v.name == "inline")
        assert tool.config["format"] == "code"
        assert tool.config["syntax"] == "{status.syntax}"


def test_manifests_share_their_views_and_actions_from_the_common_tables():
    """Both fronts build from the shared tables; the TUI adds its own ToolCall
    inspector view on top, while the Flet manifest carries the common entry."""
    assert set(COMMON_VIEWS) <= set(TUI_MANIFEST.views)
    assert set(COMMON_VIEWS) <= set(FLET_MANIFEST.views)
    assert dict(TUI_MANIFEST.actions) == dict(COMMON_ACTIONS)
    assert dict(FLET_MANIFEST.actions) == dict(COMMON_ACTIONS)
    assert TUI_MANIFEST.views_for("ToolCall") == COMMON_VIEWS["ToolCall"] + (
        next(v for v in TUI_MANIFEST.views["ToolCall"] if v.name == "inspector"),
    )
    assert FLET_MANIFEST.views_for("ToolCall") == COMMON_VIEWS["ToolCall"]


def test_mutating_one_front_manifest_leaves_the_shared_tables_and_the_other_intact():
    """Each manifest owns fresh mapping proxies over the shared tables: a
    front's manifest rejects mutation, and neither shares its mutable dicts
    with the other front or the shared module-level tables."""
    approval = dict(TUI_MANIFEST.actions["Approval"])
    with pytest.raises(TypeError):
        cast("Any", TUI_MANIFEST.actions["Approval"])["allow"] = ActionPresentation("other")
    with pytest.raises(TypeError):
        cast("Any", FLET_MANIFEST.actions["Approval"])["allow"] = ActionPresentation("other")
    with pytest.raises(TypeError):
        cast("Any", TUI_MANIFEST.actions)["NewKind"] = MappingProxyType({})
    with pytest.raises(TypeError):
        cast("Any", FLET_MANIFEST.actions)["NewKind"] = MappingProxyType({})
    with pytest.raises(TypeError):
        cast("Any", COMMON_ACTIONS["Approval"])["allow"] = ActionPresentation("other")
    with pytest.raises(TypeError):
        cast("Any", COMMON_ACTIONS)["NewKind"] = MappingProxyType({})
    with pytest.raises(TypeError):
        cast("Any", TUI_MANIFEST.views)["NewKind"] = ()
    with pytest.raises(TypeError):
        cast("Any", FLET_MANIFEST.views)["NewKind"] = ()
    assert TUI_MANIFEST.actions["Approval"] is not FLET_MANIFEST.actions["Approval"]
    assert TUI_MANIFEST.actions["Approval"] is not COMMON_ACTIONS["Approval"]
    assert dict(TUI_MANIFEST.actions["Approval"]) == approval
    assert dict(FLET_MANIFEST.actions["Approval"]) == approval
