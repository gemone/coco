"""Resource views live in UI manifests: projection and action intents.

A front no longer registers panels or tool views; each UI distribution maps
resource kinds and fields to its own layouts, labels and key hints. These
tests cover the functional surfaces the old panel tests named: approval bar,
session/model/profile/command pickers, task and usage status.
"""

from __future__ import annotations

import importlib.util
from types import MappingProxyType
from typing import Any

import pytest

from coco.agent.front_kernel import FrontKernel
from coco.agent.loop import AgentLoop
from coco.agent.presentation import ProjectionContext, project
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.agent.tui_render import (
    list_rows,
    plain_text,
    render_bar,
    render_form,
    render_inbox,
    render_list,
)
from coco.api.assembly import PluginSource
from coco.api.front import DefinitionFrame, ResourceSnapshotFrame
from coco.api.resources import ObjectMeta, Resource, ResourceIntent
from coco.core.resources.definitions import load_plugin_resources
from coco.flet.presentation import FLET_MANIFEST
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
        loaded = load_plugin_resources(
            PluginSource(key=key, cls=cls, version="0.1.0")
        )
        out.extend(loaded.definitions)
    return tuple(out)


def _definition(definitions: tuple[Any, ...], kind: str) -> Any:
    return next(item for item in definitions if item.kind == kind)


def _resource(
    definition: Any,
    name: str,
    *,
    spec: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    namespace: str = "",
) -> Resource:
    return Resource(
        kind=definition.type,
        metadata=ObjectMeta(namespace=namespace, name=name, resource_version=1),
        spec=MappingProxyType(dict(spec or {})),
        status=MappingProxyType(dict(status or {})),
    )


def _view(definition: Any, resources: list[Resource], surface: str, view: str) -> Any:
    context = ProjectionContext()
    for manifest in (TUI_MANIFEST, FLET_MANIFEST):
        views = project(manifest, definition, resources, context)
        found = next(item for item in views if item.view == view)
        assert found.surface == surface
        return found
    raise AssertionError("unreachable")


def test_old_panel_module_and_contracts_are_retired():
    assert importlib.util.find_spec("coco.agent.panels") is None
    from coco.agent.front import FrontHost

    assert not hasattr(FrontHost, "open_panel")
    assert not hasattr(FrontHost, "_open_panel")


def test_functional_surfaces_are_declared_in_ui_manifests():
    definitions = _definitions()
    for manifest in (TUI_MANIFEST, FLET_MANIFEST):
        for definition in definitions:
            assert not hasattr(definition, "views")
        approval = _definition(definitions, "Approval")
        assert {item.name for item in manifest.views_for(approval.type)} >= {
            "bar",
            "inbox",
            "inspector",
        }
        session = _definition(definitions, "Session")
        assert any(
            item.name == "list" and item.surface == "overlay"
            for item in manifest.views_for(session.type)
        )
        for kind in ("Model", "Profile", "Command"):
            definition = _definition(definitions, kind)
            assert any(
                item.name == "overlay" and item.surface == "overlay"
                for item in manifest.views_for(definition.type)
            )
        task = _definition(definitions, "Task")
        assert any(item.surface == "inbox" for item in manifest.views_for(task.type))
        usage = _definition(definitions, "SessionUsage")
        assert any(item.surface == "inspector" for item in manifest.views_for(usage.type))
        assert any(item.surface == "status" for item in manifest.views_for(usage.type))
        turn = _definition(definitions, "Turn")
        assert any(item.surface == "status" for item in manifest.views_for(turn.type))


def test_approval_bar_and_inbox_project_for_the_generic_renderer():
    definitions = _definitions()
    approval = _definition(definitions, "Approval")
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
    kernel = FrontKernel()
    kernel.apply_definitions(
        DefinitionFrame(runtime="r1", definitions=definitions)
    )
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="r1",
            resources=(resource,),
            resource_version=1,
            namespace="s1",
        )
    )
    bar = kernel.views(runtime="r1", surface="bar", kind=approval.type)[0]
    assert [action["name"] for action in bar.data["actions"]] == [
        "allow",
        "deny",
        "always",
    ]
    assert [action["label"] for action in bar.data["actions"]] == [
        "allow",
        "deny",
        "always",
    ]
    bar_render = render_bar(bar.view, keys={"approve": "y"})
    assert "write a.py?" in plain_text(bar_render)
    inbox = kernel.views(runtime="r1", surface="inbox", kind=approval.type)[0]
    assert inbox.data["category"] == "decision"
    assert render_inbox(inbox.view, keys={"approve": "y"}) is not None

    intent = kernel.intent_for_view(bar, "allow")
    assert intent.op == "action"
    assert intent.kind == approval.type
    assert intent.namespace == "s1"
    assert intent.name == "a1"
    assert intent.action == "allow"


def test_session_model_profile_and_command_lists_project_as_overlays():
    definitions = _definitions()
    kernel = FrontKernel()
    kernel.apply_definitions(
        DefinitionFrame(runtime="r1", definitions=definitions)
    )
    session = _definition(definitions, "Session")
    model = _definition(definitions, "Model")
    profile = _definition(definitions, "Profile")
    command = _definition(definitions, "Command")
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="r1",
            resources=(
                _resource(
                    session,
                    "s1",
                    spec={"title": "first"},
                    status={
                        "title": "first",
                        "updated": None,
                        "turns": 2,
                        "project": {"key": "", "root": "", "name": ""},
                        "cwd": "",
                        "model": "local/fast",
                        "compacting": False,
                    },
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
                    command,
                    "demo",
                    spec={"name": "demo", "summary": "demo", "source": "plugin"},
                ),
            ),
            resource_version=4,
            namespace="s1",
        )
    )
    session_view = kernel.views(runtime="r1", surface="overlay", kind=session.type)[0]
    model_view = kernel.views(runtime="r1", surface="overlay", kind=model.type)[0]
    profile_view = kernel.views(runtime="r1", surface="overlay", kind=profile.type)[0]
    command_view = kernel.views(runtime="r1", surface="overlay", kind=command.type)[0]
    assert [row.name for row in list_rows(session_view.view)] == ["s1"]
    assert [row.name for row in list_rows(model_view.view)] == ["local/fast"]
    assert [row.name for row in list_rows(profile_view.view)] == ["code"]
    assert [row.name for row in list_rows(command_view.view)] == ["demo"]
    assert render_list(model_view.view) is not None
    context = kernel.context("r1")
    assert context.model == "local/fast"
    assert context.profile == "code"
    assert context.session == ""


def test_action_form_projects_input_schema_generically():
    definitions = _definitions()
    kernel = FrontKernel()
    kernel.apply_definitions(
        DefinitionFrame(runtime="r1", definitions=definitions)
    )
    provider = _definition(definitions, "Provider")
    form = kernel.action_form(
        "r1", provider.type, "add-provider", namespace="", name=""
    )
    assert form is not None
    assert form.view.component == "form"
    assert form.view.surface == "overlay"
    fields = {field["name"]: field for field in form.view.data["fields"]}
    assert {"provider", "type", "url", "secret", "name", "model", "params"} <= set(
        fields
    )
    assert fields["provider"]["required"] is True
    assert render_form(form.view, keys={"approve": "y"}) is not None
    session = _definition(definitions, "Session")
    rename = kernel.action_form(
        "r1", session.type, "rename", namespace="", name="s1"
    )
    assert rename is not None
    assert [field["name"] for field in rename.view.data["fields"]] == ["title"]
    spec = kernel.action_spec("r1", provider.type, "add-provider")
    assert spec is not None and spec["kind_level"] is True
    assert spec["label"] == "add provider"
    assert kernel.action_spec("r1", provider.type, "nope") is None
