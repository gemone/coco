"""Resource views replace the old panels: definitions, projections and intents.

A front no longer registers panels or tool views; it projects contract views
from the definitions and sends ``ResourceIntent`` values back. These tests
cover the functional surfaces the old panel tests named: approval bar,
session/model/profile/command pickers, task and usage status.
"""

from __future__ import annotations

import importlib.util
from types import MappingProxyType
from typing import Any

import pytest
from conftest import TEST_PROFILE, entry

from coco.agent.front_kernel import FrontKernel
from coco.agent.loop import AgentLoop
from coco.agent.tui_render import (
    list_rows,
    render_bar,
    render_form,
    plain_text,
    render_inbox,
    render_list,
)
from coco.api.assembly import PluginSource
from coco.api.front import (
    DefinitionFrame,
    FrontSnapshot,
    ResourceSnapshotFrame,
    ViewRefFrame,
)
from coco.api.resources import ObjectMeta, Resource, ResourceIntent, ViewRef, project
from coco.api.ui import UiCapabilities, UiText
from coco.core.resources.definitions import load_plugin_resources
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


def test_old_panel_module_and_contracts_are_retired():
    assert importlib.util.find_spec("coco.agent.panels") is None
    from coco.agent.front import FrontHost

    assert not hasattr(FrontHost, "open_panel")
    assert not hasattr(FrontHost, "_open_panel")


def test_functional_surfaces_are_declared_in_definitions():
    definitions = _definitions()
    by_kind = {definition.kind: definition for definition in definitions}
    assert by_kind["Approval"].view("bar") is not None
    assert by_kind["Approval"].view("inbox") is not None
    assert by_kind["Session"].view("list").surface == "overlay"
    assert by_kind["Model"].view("overlay").surface == "overlay"
    assert by_kind["Profile"].view("overlay").surface == "overlay"
    assert by_kind["Command"].view("overlay").surface == "overlay"
    assert by_kind["Task"].view("inbox") is not None
    assert by_kind["SessionUsage"].view("inspector") is not None
    assert any(view.surface == "status" for view in by_kind["SessionUsage"].views)
    assert any(view.surface == "status" for view in by_kind["Turn"].views)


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
            "preview": (UiText("write a.py"),),
            "facts": {"cwd": "/w", "read_only": False},
            "question": "write a.py?",
        },
        status={"decision": "pending"},
    )
    kernel = FrontKernel(UiCapabilities(front="tui"))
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
    kernel = FrontKernel(UiCapabilities(front="tui"))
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
    # Context is derived from resources: Session.status.model + Profile.current.
    context = kernel.context("r1")
    assert context.model == "local/fast"
    assert context.profile == "code"
    assert context.session == ""


def test_action_form_projects_input_schema_generically():
    definitions = _definitions()
    kernel = FrontKernel(UiCapabilities(front="tui"))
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


def test_view_ref_resolves_to_the_projected_overlay():
    definitions = _definitions()
    kernel = FrontKernel(UiCapabilities(front="tui"))
    kernel.apply_definitions(
        DefinitionFrame(runtime="r1", definitions=definitions)
    )
    model = _definition(definitions, "Model")
    kernel.apply_snapshot(
        ResourceSnapshotFrame(runtime="r1", resources=(), resource_version=0)
    )
    resolved = kernel.resolve_view_ref(
        ViewRefFrame(
            runtime="r1",
            view=ViewRef(kind=model.type, view="overlay"),
        )
    )
    assert resolved is not None
    assert resolved.view.view == "overlay"
    assert resolved.identity == f"r1:{model.type}/overlay"
    assert kernel.resolve_view_ref(
        ViewRefFrame(runtime="r1", view=ViewRef(kind="nope/K", view="overlay"))
    ) is None
