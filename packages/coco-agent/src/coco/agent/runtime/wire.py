"""Wire helpers for the process runtime host.

Frames are newline-delimited UTF-8 JSON objects.  The runtime's semantic view
calls travel as ``view`` frames; the daemon and client share the small codec
here so both sides speak the same vocabulary without importing a toolkit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import msgspec
from collections.abc import Mapping
from types import MappingProxyType

from coco.api.assembly import ProjectRef
from coco.api.front import FrontSnapshot, RuntimeRef
from coco.api.models import Event, ImagePart, Message
from coco.api.resources import (
    MISSING,
    ActionSpec,
    Condition,
    FieldSpec,
    IntentReply,
    ObjectMeta,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    SchemaSpec,
    ViewRef,
    ViewSpec,
)
from coco.api.tasks import TaskInfo
from coco.api.ui import UiCapabilities, UiCode, UiDiff, UiImage, UiText

WIRE_VERSION = 1


def encode_frame(kind: str, **fields: Any) -> bytes:
    payload: dict[str, Any] = {"wire": WIRE_VERSION, "type": kind}
    payload.update(fields)
    return msgspec.json.encode(payload) + b"\n"


def decode_frame(line: bytes | str) -> dict[str, Any]:
    raw = msgspec.json.decode(line)
    if not isinstance(raw, dict):
        raise ValueError("runtime wire frame must be a JSON object")
    if raw.get("wire") != WIRE_VERSION:
        raise ValueError(f"unsupported runtime wire version: {raw.get('wire')!r}")
    return raw


def encode_args(args: tuple[Any, ...]) -> list[Any]:
    return [
        encode_snapshot(value) if isinstance(value, FrontSnapshot) else msgspec.to_builtins(value)
        for value in args
    ]


def encode_snapshot(snapshot: FrontSnapshot) -> Any:
    ref = None
    if snapshot.ref is not None:
        project = snapshot.ref.project
        ref = {
            "runtime": snapshot.ref.runtime,
            "project": (
                None
                if project is None
                else {
                    "key": project.key,
                    "root": str(project.root),
                    "name": project.name,
                    "profile": project.profile,
                }
            ),
            "profile": snapshot.ref.profile,
            "session": snapshot.ref.session,
        }
    caps = snapshot.capabilities
    capabilities = (
        None
        if caps is None
        else {
            "front": caps.front,
            "nodes": sorted(caps.nodes),
            "mouse": caps.mouse,
            "modal": caps.modal,
        }
    )
    return {
        "ref": ref,
        "front": snapshot.front,
        "capabilities": capabilities,
        "labels": dict(snapshot.labels),
        "selection": snapshot.selection,
        "error": snapshot.error,
        "notice": snapshot.notice,
        "commands": [list(pair) for pair in snapshot.commands],
        "status_left": list(snapshot.status_left),
        "status_right": list(snapshot.status_right),
        "tasks": [msgspec.to_builtins(task) for task in snapshot.tasks],
        "context_window": snapshot.context_window,
        "definitions": [encode_definition(item) for item in snapshot.definitions],
    }


def decode_snapshot(data: Any) -> FrontSnapshot:
    raw = dict(data or {})
    ref_raw = raw.get("ref")
    ref: RuntimeRef | None = None
    if isinstance(ref_raw, dict):
        project_raw = ref_raw.get("project")
        project: ProjectRef | None = None
        if isinstance(project_raw, dict):
            project = ProjectRef(
                key=str(project_raw.get("key", "")),
                root=Path(str(project_raw.get("root", ""))),
                name=str(project_raw.get("name", "")),
                profile=str(project_raw.get("profile", "")),
            )
        ref = RuntimeRef(
            runtime=str(ref_raw.get("runtime", "")),
            project=project,
            profile=str(ref_raw.get("profile", "")),
            session=ref_raw.get("session"),
        )
    caps_raw = raw.get("capabilities")
    capabilities = (
        UiCapabilities(
            front=str(caps_raw.get("front", "")),
            nodes=frozenset(caps_raw.get("nodes") or ()),
            mouse=bool(caps_raw.get("mouse", False)),
            modal=bool(caps_raw.get("modal", False)),
        )
        if isinstance(caps_raw, dict)
        else None
    )
    tasks = tuple(msgspec.convert(item, TaskInfo) for item in (raw.get("tasks") or ()))
    raw_window = raw.get("context_window")
    context_window = (
        raw_window
        if isinstance(raw_window, int)
        and not isinstance(raw_window, bool)
        and raw_window > 0
        else None
    )
    return FrontSnapshot(
        ref=ref,
        front=str(raw.get("front", "")),
        capabilities=capabilities,
        labels=dict(raw.get("labels") or {}),
        selection=raw.get("selection"),
        error=raw.get("error"),
        notice=raw.get("notice"),
        commands=tuple((str(pair[0]), str(pair[1])) for pair in (raw.get("commands") or ())),
        status_left=tuple(raw.get("status_left") or ("model", "review")),
        status_right=tuple(raw.get("status_right") or ("ctx", "tok", "state")),
        tasks=tasks,
        context_window=context_window,
        definitions=tuple(
            decode_definition(item) for item in (raw.get("definitions") or ())
        ),
    )


def encode_event(event: Event) -> Any:
    return msgspec.to_builtins(event)


def decode_event(data: Any) -> Event:
    return msgspec.convert(data, Event)


def _decode_node(data: Any) -> Any:
    if not isinstance(data, dict):
        return UiText(str(data))
    if "alt" in data:
        return UiImage(path=str(data.get("path", "")), alt=str(data.get("alt", "")), mime=str(data.get("mime", "")))
    if "patch" in data:
        return UiDiff(patch=str(data.get("patch", "")), path=str(data.get("path", "")))
    if "language" in data:
        return UiCode(text=str(data.get("text", "")), language=str(data.get("language", "")))
    return UiText(
        text=str(data.get("text", "")),
        format=cast(Any, data.get("format", "plain")),
        tone=cast(Any, data.get("tone", "neutral")),
    )


def decode_args(method: str, args: list[Any]) -> tuple[Any, ...]:
    if method == "configure":
        return (decode_snapshot(args[0]),)
    if method == "show_tool":
        return (dict(args[0] or {}), None)
    if method == "load_history":
        return (msgspec.convert(args[0], list[Message]),)
    if method == "show_user":
        images = tuple(msgspec.convert(args[1], list[ImagePart])) if len(args) > 1 else ()
        return (str(args[0]), images)
    if method in {"show_notice", "show_reasoning", "show_delta", "finish_assistant", "show_review", "tool_started"}:
        return (str(args[0]),)
    if method == "show_model":
        return (args[0],)
    if method == "set_review":
        return (bool(args[0]),)
    if method in {"set_model_labels", "show_usage"}:
        return (dict(args[0] or {}),)
    return tuple(args)


# --- resource layer codec ------------------------------------------------------


def _encode_value(value: Any) -> Any:
    if isinstance(value, UiText):
        return {
            "$node": "text",
            "text": value.text,
            "format": value.format,
            "tone": value.tone,
        }
    if isinstance(value, UiCode):
        return {"$node": "code", "text": value.text, "language": value.language}
    if isinstance(value, UiDiff):
        return {"$node": "diff", "patch": value.patch, "path": value.path}
    if isinstance(value, UiImage):
        return {
            "$node": "image",
            "path": value.path,
            "alt": value.alt,
            "mime": value.mime,
        }
    if isinstance(value, Mapping):
        return {str(key): _encode_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(item) for item in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        tag = value.get("$node")
        if tag == "text":
            return UiText(
                str(value.get("text", "")),
                format=value.get("format", "plain"),
                tone=value.get("tone", "neutral"),
            )
        if tag == "code":
            return UiCode(str(value.get("text", "")), str(value.get("language", "")))
        if tag == "diff":
            return UiDiff(str(value.get("patch", "")), str(value.get("path", "")))
        if tag == "image":
            return UiImage(
                str(value.get("path", "")),
                str(value.get("alt", "")),
                str(value.get("mime", "")),
            )
        return {str(key): _decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    return value


def _encode_field(field: FieldSpec) -> Any:
    data: dict[str, Any] = {
        "name": field.name,
        "type": field.type,
        "required": field.required,
        "nullable": field.nullable,
    }
    if field.default is not MISSING:
        data["has_default"] = True
        data["default"] = _encode_value(field.default)
    for key in ("min_length", "max_length", "pattern", "min", "max"):
        value = getattr(field, key)
        if value is not None:
            data[key] = value
    if field.values:
        data["values"] = [_encode_value(item) for item in field.values]
    if field.of is not None:
        data["of"] = _encode_field(field.of)
    if field.fields:
        data["fields"] = [_encode_field(item) for item in field.fields]
    return data


def _decode_field(data: Any) -> FieldSpec:
    raw = dict(data)
    default = _decode_value(raw["default"]) if raw.get("has_default") else MISSING
    return FieldSpec(
        name=str(raw["name"]),
        type=raw["type"],
        required=bool(raw.get("required", False)),
        nullable=bool(raw.get("nullable", False)),
        default=default,
        min_length=raw.get("min_length"),
        max_length=raw.get("max_length"),
        pattern=raw.get("pattern"),
        min=raw.get("min"),
        max=raw.get("max"),
        values=tuple(_decode_value(item) for item in raw.get("values", ())),
        of=_decode_field(raw["of"]) if raw.get("of") is not None else None,
        fields=tuple(_decode_field(item) for item in raw.get("fields", ())),
    )


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        tag = value.get("$condition")
        if tag is not None:
            raw = dict(tag)
            return Condition(
                path=str(raw["path"]),
                equals=_decode_value(raw["equals"]) if "equals" in raw else MISSING,
            )
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _encode_config(value: Any) -> Any:
    if isinstance(value, Condition):
        data = {"path": value.path}
        if value.equals is not MISSING:
            data["equals"] = _encode_value(value.equals)
        return {"$condition": data}
    if isinstance(value, Mapping):
        return {str(key): _encode_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_config(item) for item in value]
    return _encode_value(value)


def encode_definition(definition: ResourceDefinition) -> Any:
    return {
        "owner": definition.owner,
        "kind": definition.kind,
        "scope": definition.scope,
        "retention": definition.retention,
        "schema": {
            "spec": [_encode_field(item) for item in definition.schema.spec],
            "status": [_encode_field(item) for item in definition.schema.status],
        },
        "views": [
            {
                "name": view.name,
                "surface": view.surface,
                "component": view.component,
                "config": _encode_config(view.config),
            }
            for view in definition.views
        ],
        "actions": [
            {
                "name": action.name,
                "label": action.label,
                "tone": action.tone,
                "key": action.key,
                "kind_level": action.kind_level,
                "args": _encode_value(action.args),
                "input": [_encode_field(item) for item in action.input],
            }
            for action in definition.actions
        ],
        "immutable": sorted(definition.immutable),
        "concurrency": definition.concurrency,
        "version": definition.version,
        "schema_hash": definition.schema_hash,
    }


def decode_definition(data: Any) -> ResourceDefinition:
    raw = dict(data)
    schema_raw = dict(raw["schema"])
    return ResourceDefinition(
        owner=str(raw["owner"]),
        kind=str(raw["kind"]),
        scope=raw["scope"],
        retention=raw["retention"],
        schema=SchemaSpec(
            spec=tuple(_decode_field(item) for item in schema_raw.get("spec", ())),
            status=tuple(_decode_field(item) for item in schema_raw.get("status", ())),
        ),
        views=tuple(
            ViewSpec(
                name=str(view["name"]),
                surface=view["surface"],
                component=view["component"],
                config=_freeze(view.get("config") or {}),
            )
            for view in raw.get("views", ())
        ),
        actions=tuple(
            ActionSpec(
                name=str(action["name"]),
                label=str(action.get("label", "")),
                tone=action.get("tone", "neutral"),
                key=str(action.get("key", "")),
                kind_level=bool(action.get("kind_level", False)),
                args=_freeze(_decode_value(action.get("args") or {})),
                input=tuple(
                    _decode_field(item) for item in action.get("input", ())
                ),
            )
            for action in raw.get("actions", ())
        ),
        immutable=frozenset(str(item) for item in raw.get("immutable", ())),
        concurrency=int(raw.get("concurrency", 1)),
        version=str(raw.get("version", "")),
        schema_hash=str(raw.get("schema_hash", "")),
    )


def encode_resource(resource: Resource) -> Any:
    meta = resource.metadata
    return {
        "kind": resource.kind,
        "metadata": {
            "uid": meta.uid,
            "resource_version": meta.resource_version,
            "generation": meta.generation,
            "labels": dict(meta.labels),
            "annotations": dict(meta.annotations),
            "created_at": meta.created_at,
            "schema_version": meta.schema_version,
            "schema_hash": meta.schema_hash,
            "namespace": meta.namespace,
            "name": meta.name,
        },
        "spec": _encode_value(dict(resource.spec)),
        "status": _encode_value(dict(resource.status)),
    }


def decode_resource(data: Any) -> Resource:
    raw = dict(data)
    meta_raw = dict(raw.get("metadata") or {})
    return Resource(
        kind=str(raw["kind"]),
        metadata=ObjectMeta(
            uid=str(meta_raw.get("uid", "")),
            resource_version=int(meta_raw.get("resource_version", 0)),
            generation=int(meta_raw.get("generation", 0)),
            labels=MappingProxyType(dict(meta_raw.get("labels") or {})),
            annotations=MappingProxyType(dict(meta_raw.get("annotations") or {})),
            created_at=float(meta_raw.get("created_at", 0.0)),
            schema_version=str(meta_raw.get("schema_version", "")),
            schema_hash=str(meta_raw.get("schema_hash", "")),
            namespace=str(meta_raw.get("namespace", "")),
            name=str(meta_raw.get("name", "")),
        ),
        spec=MappingProxyType(dict(_decode_value(raw.get("spec") or {}))),
        status=MappingProxyType(dict(_decode_value(raw.get("status") or {}))),
    )


def encode_resource_event(event: ResourceEvent) -> Any:
    return {
        "op": event.op,
        "resource": encode_resource(event.resource),
        "resource_version": event.resource_version,
    }


def decode_resource_event(data: Any) -> ResourceEvent:
    raw = dict(data)
    return ResourceEvent(
        op=raw["op"],
        resource=decode_resource(raw["resource"]),
        resource_version=int(raw["resource_version"]),
    )


def encode_intent(intent: ResourceIntent) -> Any:
    return {
        "op": intent.op,
        "kind": intent.kind,
        "namespace": intent.namespace,
        "name": intent.name,
        "spec": _encode_value(intent.spec) if intent.spec is not None else None,
        "action": intent.action,
        "args": _encode_value(dict(intent.args)),
        "resource_version": intent.resource_version,
        "request_id": intent.request_id,
    }


def decode_intent(data: Any) -> ResourceIntent:
    raw = dict(data)
    spec = _decode_value(raw["spec"]) if raw.get("spec") is not None else None
    return ResourceIntent(
        op=raw["op"],
        kind=str(raw["kind"]),
        namespace=str(raw.get("namespace", "")),
        name=str(raw.get("name", "")),
        spec=spec,
        action=str(raw.get("action", "")),
        args=dict(_decode_value(raw.get("args") or {})),
        resource_version=raw.get("resource_version"),
        request_id=str(raw.get("request_id", "")),
    )


def encode_view_ref(ref: ViewRef) -> Any:
    return {
        "kind": ref.kind,
        "view": ref.view,
        "namespace": ref.namespace,
        "name": ref.name,
        "payload": _encode_value(dict(ref.payload)),
    }


def decode_view_ref(data: Any) -> ViewRef:
    raw = dict(data)
    return ViewRef(
        kind=str(raw["kind"]),
        view=str(raw["view"]),
        namespace=str(raw.get("namespace", "")),
        name=str(raw.get("name", "")),
        payload=MappingProxyType(dict(_decode_value(raw.get("payload") or {}))),
    )


def encode_intent_reply(reply: IntentReply) -> Any:
    return {
        "request_id": reply.request_id,
        "ok": reply.ok,
        "error": reply.error,
        "notice": reply.notice,
        "view": encode_view_ref(reply.view) if reply.view is not None else None,
    }


def decode_intent_reply(data: Any) -> IntentReply:
    raw = dict(data)
    return IntentReply(
        request_id=str(raw.get("request_id", "")),
        ok=bool(raw.get("ok", False)),
        error=str(raw.get("error", "")),
        notice=str(raw.get("notice", "")),
        view=(
            decode_view_ref(raw["view"]) if raw.get("view") is not None else None
        ),
    )
