"""The contract surface keeps resource/field/action contracts and nothing UI.

All presentation vocabulary — view specs, projected views, view references,
UI node trees and capability descriptors — has moved to the UI side. The
contract itself is field-only and transportable.
"""

from __future__ import annotations

import importlib.util
from dataclasses import FrozenInstanceError, fields
from typing import get_args

import pytest

import coco.api as api
import coco.api.front as front
import coco.api.resources as resources
from coco.api import (
    ActionResult,
    ActionSpec,
    CommandResult,
    FieldSpec,
    IntentReply,
    ResourceDefinition,
    ResourceRef,
    SchemaSpec,
)
from coco.api.front import FrontSnapshot


def test_the_retired_ui_contract_is_absent_from_coco_api():
    retired = (
        "UiCapabilities",
        "UiNode",
        "UiText",
        "UiCode",
        "UiDiff",
        "UiImage",
        "UiRole",
        "UiTone",
        "adapt_nodes",
        "node_fallback",
        "node_kind",
        "ViewSpec",
        "ProjectedView",
        "ProjectionContext",
        "project",
        "ViewRef",
        "Condition",
        "SURFACES",
        "COMPONENTS",
        "VIEW_FORMATS",
        "bind_value",
        "binding_paths",
        "binding_references",
        "evaluate_condition",
        "validate_binding_path",
    )
    for name in retired:
        assert not hasattr(api, name), f"coco.api still exports {name}"
    assert importlib.util.find_spec("coco.api.ui") is None
    for name in retired:
        assert not hasattr(resources, name), f"coco.api.resources still defines {name}"


def test_the_front_contract_carries_no_ui_vocabulary():
    assert not hasattr(front, "ViewRefFrame")
    snapshot_fields = {item.name for item in fields(FrontSnapshot)}
    assert snapshot_fields == {
        "ref",
        "error",
        "notice",
        "tasks",
        "context_window",
        "definitions",
    }
    assert "capabilities" not in snapshot_fields
    assert "status_left" not in snapshot_fields
    assert "status_right" not in snapshot_fields
    assert all(not name.startswith("Ui") for name in dir(api))


def test_resource_definitions_and_actions_are_field_only():
    definition_fields = {item.name for item in fields(ResourceDefinition)}
    assert "views" not in definition_fields
    assert not hasattr(ResourceDefinition, "view")
    action_fields = {item.name for item in fields(ActionSpec)}
    assert action_fields == {"name", "kind_level", "args", "input"}
    field_types = get_args(resources.FieldType)
    assert "nodes" not in field_types
    assert "text" in field_types


def test_action_results_are_domain_values_not_presentation_notices():
    reply_fields = {item.name for item in fields(IntentReply)}
    assert "view" not in reply_fields
    assert "notice" not in reply_fields
    assert {"ok", "error", "error_code", "error_field", "result", "resources"} <= reply_fields
    command = CommandResult(level="warning", text="careful")
    result = ActionResult(
        result=command,
        resources=(ResourceRef(kind="demo/Note", namespace="s1", name="a"),),
    )
    assert result.result == command
    assert result.resources[0].name == "a"
    reply = IntentReply(
        request_id="r1",
        ok=True,
        result=command,
        resources=result.resources,
    )
    assert reply.ok and reply.result is command


def test_field_specs_and_records_are_frozen():
    spec = FieldSpec(name="title", type="text")
    with pytest.raises(FrozenInstanceError):
        spec.name = "other"  # type: ignore[misc]
    reply = IntentReply(request_id="r", ok=False, error="bad", error_code="rejected")
    with pytest.raises(FrozenInstanceError):
        reply.ok = True  # type: ignore[misc]
    definition = ResourceDefinition(
        owner="demo",
        kind="Note",
        scope="user",
        retention="durable",
        schema=SchemaSpec(spec=(FieldSpec(name="title", type="text"),)),
        actions=(ActionSpec(name="rename"),),
        immutable=frozenset(),
    )
    assert definition.type == "demo/Note"
    assert definition.schema_hash
