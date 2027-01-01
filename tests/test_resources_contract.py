"""The declarative resource contract: schema validation, results and frames."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from typing import Any

import pytest

import coco.api as api
from coco.api.errors import ResourceValidationError
from coco.api.front import (
    DefinitionFrame,
    FrontEvent,
    FrontSnapshot,
    IntentFrame,
    IntentReplyFrame,
    ResourceEventFrame,
    ResourceSnapshotFrame,
    RuntimePort,
)
from coco.api.models import Event, EventKind
from coco.api.resources import (
    MISSING,
    ActionResult,
    ActionSpec,
    CommandResult,
    FieldSpec,
    IntentReply,
    ObjectMeta,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    ResourceRef,
    SchemaSpec,
    normalize_field,
    normalize_schema_fields,
    schema_hash,
    validate_action_args,
    validate_fields,
    validate_resource_value,
)


def _definition(
    *,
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
        actions=actions,
        immutable=immutable,
    )


def _resource(
    name: str, spec: dict[str, Any], status: dict[str, Any] | None = None
) -> Resource:
    return Resource(
        kind="demo/Note",
        metadata=ObjectMeta(
            uid=f"uid-{name}", resource_version=1, generation=1, namespace="", name=name
        ),
        spec=spec,
        status=status or {},
    )


def test_field_only_contract_types_are_exported_from_coco_api():
    for name in (
        "ResourceDefinition",
        "Resource",
        "ResourceIntent",
        "ResourceRef",
        "IntentReply",
        "ActionResult",
        "CommandResult",
        "ResourceEvent",
        "ResourceController",
        "ReconcileApi",
        "ResourceWatch",
        "ResourceApi",
        "ResourceNotFound",
        "ResourceConflict",
        "ResourceValidationError",
        "ResourceCursorExpired",
        "ActionRejected",
        "MigrationError",
        "EventKind",
        "DefinitionFrame",
        "ResourceSnapshotFrame",
        "ResourceEventFrame",
        "IntentFrame",
        "IntentReplyFrame",
    ):
        assert hasattr(api, name), name


def test_resource_event_vocabulary_is_on_event_kind():
    assert EventKind.RESOURCE_ADDED == "resource.added"
    assert EventKind.RESOURCE_MODIFIED == "resource.modified"
    assert EventKind.RESOURCE_DELETED == "resource.deleted"


def test_normalize_field_covers_closed_vocabulary_and_unknown_keys():
    spec = normalize_field(
        "title", {"type": "text", "min_length": 1, "max_length": 10, "default": "x"}
    )
    assert spec.type == "text" and spec.min_length == 1 and spec.max_length == 10
    with pytest.raises(ResourceValidationError, match="unknown key"):
        normalize_field("title", {"type": "text", "bogus": 1})
    with pytest.raises(ResourceValidationError, match="unknown field type"):
        normalize_field("title", {"type": "blob"})
    with pytest.raises(ResourceValidationError, match="unknown field type"):
        normalize_field("body", {"type": "nodes"})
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


def test_schema_hash_tracks_schema_only():
    base = _definition()
    with_actions = _definition(actions=(ActionSpec(name="a"),))
    assert base.schema_hash == schema_hash(base.schema) == with_actions.schema_hash
    changed = _definition(status_fields={"ready": {"type": "bool", "default": True}})
    assert changed.schema_hash != base.schema_hash


def test_validate_resource_value_checks_spec_or_status():
    definition = _definition()
    assert validate_resource_value(definition, {"title": "t"}, where="spec")["title"] == "t"
    with pytest.raises(ResourceValidationError):
        validate_resource_value(definition, {"title": "t"}, where="status")


def test_action_results_carry_domain_payloads_and_resource_references():
    ref = ResourceRef(kind="demo/Note", name="a")
    command = CommandResult(level="warning", text="caution")
    outcome = ActionResult(result=command, resources=(ref,))
    assert outcome.result == command and outcome.resources == (ref,)
    reply = IntentReply(
        request_id="r1",
        ok=True,
        result=command,
        resources=(ref,),
    )
    assert reply.result == command and reply.resources == (ref,)
    failure = IntentReply(
        request_id="r2",
        ok=False,
        error="args.url: required",
        error_code="validation",
        error_field="args.url",
    )
    assert failure.error_code == "validation" and failure.error_field == "args.url"


def test_frozen_contract_records_and_front_frames():
    frame = DefinitionFrame(runtime="rt", definitions=(), resource_version=3)
    with pytest.raises(FrozenInstanceError):
        frame.runtime = "other"  # type: ignore[misc]
    definition = _definition(actions=(ActionSpec(name="open"),))
    snapshot = FrontSnapshot(ref=None, definitions=(definition,))
    assert len(snapshot.definitions) == 1
    assert not hasattr(snapshot, "capabilities")
    event = Event(kind=EventKind.RESOURCE_ADDED, detail={"kind": "demo/Note"})
    resource_event = ResourceEvent(
        op="added", resource=_resource("a", {"title": "t"}), resource_version=1
    )
    front_event = FrontEvent(runtime="rt", event=event, resource=resource_event)
    assert front_event.resource is resource_event
    reply = IntentReply(request_id="r", ok=True, result={"ok": True})
    reply_frame = IntentReplyFrame(runtime="rt", reply=reply)
    assert reply_frame.reply is reply
    assert ResourceSnapshotFrame(runtime="rt").resources == ()
    assert ResourceEventFrame(runtime="rt", event=resource_event).event is resource_event
    assert (
        IntentFrame(
            runtime="rt", intent=ResourceIntent(op="create", kind="demo/Note")
        ).intent.op
        == "create"
    )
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

    async def answer(self, request_id: str, decision: str, note: str = "") -> None:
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
    assert reply.request_id == "req" and reply.ok is False
    assert "resource channel" in reply.error
    assert reply.error_code == "no_resource_channel"
