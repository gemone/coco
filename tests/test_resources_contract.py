"""The declarative resource contract: schema validation, projection and frames."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from typing import Any

import pytest

import coco.api as api
from coco.api.errors import (
    ActionRejected,
    ContractViolation,
    MigrationError,
    ResourceConflict,
    ResourceNotFound,
    ResourceValidationError,
)
from coco.api.front import (
    DefinitionFrame,
    FrontEvent,
    FrontSnapshot,
    IntentFrame,
    IntentReplyFrame,
    ResourceEventFrame,
    ResourceSnapshotFrame,
    RuntimePort,
    ViewRefFrame,
)
from coco.api.models import Event, EventKind
from coco.api.resources import (
    MISSING,
    ActionSpec,
    Condition,
    FieldSpec,
    IntentReply,
    ObjectMeta,
    ProjectedView,
    ProjectionContext,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    SchemaSpec,
    ViewRef,
    ViewSpec,
    bind_value,
    binding_paths,
    evaluate_condition,
    normalize_field,
    normalize_schema_fields,
    project,
    schema_hash,
    validate_action_args,
    validate_binding_path,
    validate_fields,
    validate_resource_value,
)
from coco.api.ui import UiCapabilities, UiCode, UiText


def _definition(
    *,
    views: tuple[ViewSpec, ...] = (),
    actions: tuple[ActionSpec, ...] = (),
    immutable: frozenset[str] = frozenset(),
    status_fields: dict[str, Any] | None = None,
) -> ResourceDefinition:
    return ResourceDefinition(
        owner="demo",
        kind="Note",
        scope="user",
        retention="durable",
        schema=SchemaSpec(
            spec=normalize_schema_fields(
                {
                    "title": {"type": "text", "required": True},
                    "count": {"type": "int", "default": 0},
                    "tags": {"type": "list", "of": "text", "default": []},
                    "meta": {
                        "type": "section",
                        "fields": {"owner": {"type": "text", "default": ""}},
                    },
                },
                where="spec",
            ),
            status=normalize_schema_fields(
                status_fields or {"ready": {"type": "bool", "default": False}},
                where="status",
            ),
        ),
        views=views,
        actions=actions,
        immutable=immutable,
    )


def _resource(name: str, spec: dict[str, Any], status: dict[str, Any] | None = None) -> Resource:
    return Resource(
        kind="demo/Note",
        metadata=ObjectMeta(uid=f"uid-{name}", resource_version=1, generation=1, namespace="", name=name),
        spec=spec,
        status=status or {},
    )


def test_all_resource_contract_types_are_exported_from_coco_api():
    for name in (
        "ResourceDefinition",
        "Resource",
        "ResourceIntent",
        "ViewRef",
        "IntentReply",
        "ResourceEvent",
        "ResourceController",
        "ReconcileApi",
        "ResourceWatch",
        "ResourceApi",
        "ResourceNotFound",
        "ResourceConflict",
        "ResourceValidationError",
        "ActionRejected",
        "MigrationError",
        "EventKind",
        "DefinitionFrame",
        "ResourceSnapshotFrame",
        "ResourceEventFrame",
        "IntentFrame",
        "IntentReplyFrame",
        "ViewRefFrame",
    ):
        assert hasattr(api, name), name


def test_resource_event_vocabulary_is_on_event_kind():
    assert EventKind.RESOURCE_ADDED == "resource.added"
    assert EventKind.RESOURCE_MODIFIED == "resource.modified"
    assert EventKind.RESOURCE_DELETED == "resource.deleted"


def test_normalize_field_covers_closed_vocabulary_and_unknown_keys():
    spec = normalize_field("title", {"type": "text", "min_length": 1, "max_length": 10, "default": "x"})
    assert spec.type == "text" and spec.min_length == 1 and spec.max_length == 10
    with pytest.raises(ResourceValidationError, match="unknown key"):
        normalize_field("title", {"type": "text", "bogus": 1})
    with pytest.raises(ResourceValidationError, match="unknown field type"):
        normalize_field("title", {"type": "blob"})
    with pytest.raises(ResourceValidationError, match="enum requires"):
        normalize_field("mode", {"type": "enum"})
    with pytest.raises(ResourceValidationError, match="only enum"):
        normalize_field("mode", {"type": "text", "values": ["a"]})
    with pytest.raises(ResourceValidationError, match="list requires"):
        normalize_field("tags", {"type": "list"})
    with pytest.raises(ResourceValidationError, match="section requires"):
        normalize_field("meta", {"type": "section"})
    with pytest.raises(ResourceValidationError, match="not supported"):
        normalize_field("count", {"type": "int", "min_length": 1})
    with pytest.raises(ResourceValidationError, match="min is greater"):
        normalize_field("count", {"type": "int", "min": 5, "max": 1})
    with pytest.raises(ResourceValidationError, match="expected int"):
        normalize_field("count", {"type": "int", "default": "nope"})
    with pytest.raises(ResourceValidationError, match="expected text"):
        normalize_field("tags", {"type": "list", "of": "text", "default": [1]})


def test_validate_fields_fills_defaults_and_names_paths():
    specs = normalize_schema_fields(
        {
            "title": {"type": "text", "required": True},
            "count": {"type": "int", "default": 2},
            "tags": {"type": "list", "of": "text", "default": []},
            "meta": {
                "type": "section",
                "fields": {"owner": {"type": "text", "default": "me"}},
            },
        },
        where="spec",
    )
    normalized = validate_fields(specs, {"title": "a", "meta": {}}, where="spec")
    assert normalized == {"title": "a", "count": 2, "tags": [], "meta": {"owner": "me"}}
    with pytest.raises(ResourceValidationError, match=r"spec\.title: required"):
        validate_fields(specs, {}, where="spec")
    with pytest.raises(ResourceValidationError, match=r"spec\.extra: unknown field"):
        validate_fields(specs, {"title": "a", "extra": 1}, where="spec")
    with pytest.raises(ResourceValidationError, match=r"spec\.count: expected int"):
        validate_fields(specs, {"title": "a", "count": "x"}, where="spec")
    with pytest.raises(ResourceValidationError, match=r"spec\.tags\[0\]: expected text"):
        validate_fields(specs, {"title": "a", "tags": [1]}, where="spec")
    relaxed = validate_fields(
        normalize_schema_fields({"id": {"type": "text", "required": True}}, where="status"),
        {},
        where="status",
        require_required=False,
    )
    assert relaxed == {}


def test_validate_action_args_merges_static_args_and_validates_input():
    action = ActionSpec(
        name="add",
        input=normalize_schema_fields(
            {
                "url": {"type": "text", "required": True},
                "title": {"type": "text", "default": ""},
                "kind": {"type": "text", "default": "doc"},
            },
            where="action input",
        ),
        args={"kind": "link"},
    )
    assert validate_action_args(action, {"url": "u"}) == {
        "url": "u",
        "title": "",
        "kind": "link",
    }
    with pytest.raises(ResourceValidationError, match=r"args\.url: required"):
        validate_action_args(action, {})
    with pytest.raises(ResourceValidationError, match=r"args\.extra: unknown field"):
        validate_action_args(action, {"url": "u", "extra": 1})
    with pytest.raises(ResourceValidationError, match=r"args\.url: expected text"):
        validate_action_args(action, {"url": 4})


def test_binding_helpers_validate_and_resolve_paths():
    assert validate_binding_path("spec.meta.owner") == ("spec", "meta.owner")
    with pytest.raises(ResourceValidationError):
        validate_binding_path("meta.owner")
    with pytest.raises(ResourceValidationError):
        validate_binding_path("spec.items[0]")
    assert binding_paths("{spec.title} / {status.ready}") == ("spec.title", "status.ready")
    resource = _resource("a", {"title": "Hello", "count": 3}, {"ready": True})
    assert bind_value("{spec.title}", resource) == "Hello"
    assert bind_value("{spec.count}", resource) == 3
    assert bind_value("t={spec.title} c={spec.count}", resource) == "t=Hello c=3"
    assert bind_value("literal", resource) == "literal"
    assert evaluate_condition(Condition(path="status.ready"), resource) is True
    assert evaluate_condition(Condition(path="status.ready", equals=False), resource) is False


def test_schema_hash_ignores_views_and_actions_but_tracks_schema():
    base = _definition()
    with_views = _definition(
        views=(ViewSpec(name="v", surface="overlay", component="list"),),
        actions=(ActionSpec(name="a", label="A"),),
    )
    assert base.schema_hash == schema_hash(base.schema) == with_views.schema_hash
    changed = _definition(status_fields={"ready": {"type": "bool", "default": True}})
    assert changed.schema_hash != base.schema_hash


def test_project_list_rows_bind_and_sort_deterministically():
    definition = _definition(
        views=(
            ViewSpec(
                name="list",
                surface="overlay",
                component="list",
                config={
                    "title": "notes",
                    "search": True,
                    "row_action": "open",
                    "kind_actions": ("add",),
                    "empty": "none",
                    "columns": (
                        {"label": "title", "bind": "{spec.title}", "format": "plain"},
                        {"label": "ready", "bind": "{status.ready}", "format": "plain"},
                    ),
                },
            ),
        ),
        actions=(ActionSpec(name="open", label="open"), ActionSpec(name="add", kind_level=True)),
    )
    caps = UiCapabilities(front="tui", nodes=frozenset({"text"}))
    resources = [
        _resource("b", {"title": "B", "count": 0, "tags": [], "meta": {"owner": ""}}, {"ready": True}),
        _resource("a", {"title": "A", "count": 0, "tags": [], "meta": {"owner": ""}}, {"ready": False}),
    ]
    views = project(definition, resources, caps, ProjectionContext(session="s"))
    assert len(views) == 1
    view = views[0]
    assert isinstance(view, ProjectedView)
    assert view.kind == "demo/Note" and view.surface == "overlay" and view.title == "notes"
    rows = view.data["rows"]
    assert [row["name"] for row in rows] == ["a", "b"]
    assert rows[0]["values"] == {"title": "A", "ready": False}
    assert view.data["row_action"]["name"] == "open"
    assert view.data["kind_actions"][0]["name"] == "add"
    assert view.data["search"] is True and view.data["empty"] == "none"
    # Deterministic regardless of input order.
    again = project(definition, list(reversed(resources)), caps, ProjectionContext(session="s"))
    assert again == views


def test_project_nodes_degrade_through_capabilities():
    definition = _definition(
        status_fields={"body": {"type": "nodes", "default": []}},
        views=(
            ViewSpec(
                name="inline",
                surface="inline",
                component="inline",
                config={
                    "role": "tool",
                    "tone": "neutral",
                    "headline": "{spec.title}",
                    "body": "{status.body}",
                },
            ),
        ),
    )
    nodes = (UiCode(text="x = 1", language="python"), UiText(text="hello", format="markdown"))
    resource = _resource("a", {"title": "T"}, {"body": tuple(nodes)})
    # Ensure body validates as nodes.
    resource = Resource(
        kind=resource.kind,
        metadata=resource.metadata,
        spec=resource.spec,
        status={"body": nodes},
    )
    rich = UiCapabilities(front="gui", nodes=frozenset({"text", "markdown", "code"}))
    plain = UiCapabilities(front="tui", nodes=frozenset({"text"}))
    rich_view = project(definition, [resource], rich)[0]
    plain_view = project(definition, [resource], plain)[0]
    assert rich_view.data["body"] == nodes
    assert [node.text for node in plain_view.data["body"]] == ["x = 1", "hello"]
    assert rich_view.data["headline"] == "T"


def test_project_status_view_resolves_bindings():
    definition = _definition(
        views=(
            ViewSpec(
                name="status",
                surface="status",
                component="status",
                config={
                    "label": "{spec.title}",
                    "value": "{spec.count}",
                    "tone": "{status.ready}",
                    "slot": "segment",
                    "order": 4,
                },
            ),
        )
    )
    caps = UiCapabilities(front="tui")
    view = project(definition, [_resource("a", {"title": "L", "count": 7}, {"ready": True})], caps)[0]
    assert view.data["label"] == "L" and view.data["value"] == 7
    assert view.data["tone"] is True and view.data["slot"] == "segment" and view.data["order"] == 4


def test_validate_resource_value_checks_spec_or_status():
    definition = _definition()
    assert validate_resource_value(definition, {"title": "t"}, where="spec")["title"] == "t"
    with pytest.raises(ResourceValidationError):
        validate_resource_value(definition, {"title": "t"}, where="status")


def test_frozen_contract_records_and_front_frames():
    frame = DefinitionFrame(runtime="rt", definitions=(), resource_version=3)
    with pytest.raises(FrozenInstanceError):
        frame.runtime = "other"  # type: ignore[misc]
    snapshot = FrontSnapshot(ref=None, definitions=(_definition(),))
    assert len(snapshot.definitions) == 1
    event = Event(kind=EventKind.RESOURCE_ADDED, detail={"kind": "demo/Note"})
    resource_event = ResourceEvent(op="added", resource=_resource("a", {"title": "t"}), resource_version=1)
    front_event = FrontEvent(runtime="rt", event=event, resource=resource_event)
    assert front_event.resource is resource_event
    reply = IntentReply(request_id="r", ok=True, view=ViewRef(kind="demo/Note", view="detail"))
    reply_frame = IntentReplyFrame(runtime="rt", reply=reply)
    assert reply_frame.view == reply.view
    assert ResourceSnapshotFrame(runtime="rt").resources == ()
    assert ResourceEventFrame(runtime="rt", event=resource_event).event is resource_event
    assert IntentFrame(runtime="rt", intent=ResourceIntent(op="create", kind="demo/Note")).intent.op == "create"
    assert ViewRefFrame(runtime="rt", view=reply.view).view == reply.view  # type: ignore[arg-type]
    assert [f.name for f in fields(DefinitionFrame)][:2] == ["runtime", "definitions"]
    assert MISSING is not None


class _BarePort(RuntimePort):
    """A RuntimePort subclass with no resource channel: defaults degrade."""

    @property
    def ref(self):
        raise NotImplementedError

    @property
    def state(self):
        raise NotImplementedError

    @property
    def snapshot(self):
        raise NotImplementedError

    async def start(self):
        raise NotImplementedError

    async def send(self, line: str) -> None:
        raise NotImplementedError

    def cancel(self) -> None:
        raise NotImplementedError

    async def answer(self, request_id: str, decision: str) -> None:
        raise NotImplementedError

    async def panel(self, request: Any) -> None:
        raise NotImplementedError

    async def stop_task(self, task_id: str) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    def subscribe(self, handler: Any) -> Any:
        raise NotImplementedError


def test_runtime_port_resource_channel_degrades_without_one():
    port: RuntimePort = _BarePort()
    assert port.resources is None
    assert port.resource_definitions() == ()
    assert port.list_resources() == ((), 0)
    assert port.watch_resources(lambda event: None) is None


@pytest.mark.anyio
async def test_runtime_port_intent_without_channel_returns_readable_error():
    port: RuntimePort = _BarePort()
    reply = await port.apply_resource_intent(
        ResourceIntent(op="create", kind="demo/Note", name="a", request_id="req")
    )
    assert reply.request_id == "req" and reply.ok is False and "resource channel" in reply.error
