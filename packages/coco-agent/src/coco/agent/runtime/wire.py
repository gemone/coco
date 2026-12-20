"""Wire helpers for the process runtime host.

Frames are newline-delimited UTF-8 JSON objects.  The runtime's semantic view
calls travel as ``view`` frames; the daemon and client share the small codec
here so both sides speak the same vocabulary without importing a toolkit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import msgspec
from coco.api.assembly import ProjectRef
from coco.api.front import FrontSnapshot, PanelRequest, RuntimeRef
from coco.api.models import Event, ImagePart, Message
from coco.api.tasks import TaskInfo
from coco.api.ui import PanelView, ToolView, UiCapabilities, UiCode, UiDiff, UiImage, UiText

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
        "open_panel": snapshot.open_panel,
        "error": snapshot.error,
        "notice": snapshot.notice,
        "commands": [list(pair) for pair in snapshot.commands],
        "status_left": list(snapshot.status_left),
        "status_right": list(snapshot.status_right),
        "tasks": [msgspec.to_builtins(task) for task in snapshot.tasks],
        "context_window": snapshot.context_window,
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
        open_panel=raw.get("open_panel"),
        error=raw.get("error"),
        notice=raw.get("notice"),
        commands=tuple((str(pair[0]), str(pair[1])) for pair in (raw.get("commands") or ())),
        status_left=tuple(raw.get("status_left") or ("model", "review")),
        status_right=tuple(raw.get("status_right") or ("ctx", "tok", "state")),
        tasks=tasks,
        context_window=context_window,
    )


def encode_event(event: Event) -> Any:
    return msgspec.to_builtins(event)


def decode_event(data: Any) -> Event:
    return msgspec.convert(data, Event)


def encode_panel_request(request: PanelRequest) -> Any:
    return msgspec.to_builtins(request)


def decode_panel_request(data: Any) -> PanelRequest:
    return msgspec.convert(data, PanelRequest)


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


def decode_tool_view(data: Any) -> ToolView | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        return None
    content = tuple(_decode_node(node) for node in data.get("content", ()) or ())
    return ToolView(
        headline=str(data.get("headline", "")),
        meta=str(data.get("meta", "")),
        body=data.get("body"),
        failed=bool(data.get("failed", False)),
        detail=str(data.get("detail", "")),
        duration=data.get("duration"),
        syntax=str(data.get("syntax", "")),
        content=content,
    )


def decode_args(method: str, args: list[Any]) -> tuple[Any, ...]:
    if method == "configure":
        return (decode_snapshot(args[0]),)
    if method == "show_panel":
        return (str(args[0]), msgspec.convert(args[1], PanelView))
    if method == "show_tool":
        return (
            dict(args[0] or {}),
            decode_tool_view(args[1]) if len(args) > 1 else None,
        )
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
