"""Wire mapping for the Anthropic Messages API.

Pure dict-level functions: coco ``Message``/``Tool`` in, the API's JSON shapes
out. Tests pin them without a client or a network.
"""

import json
from collections.abc import Sequence
from typing import Any

from coco.api.errors import ProviderError
from coco.api.models import ContentPart, ImagePart, Message, ToolCall
from coco.api.provider import Delta, DeltaKind
from coco.api.tools import Tool


def _content(content: str | tuple[ContentPart, ...], role: str) -> str | list[dict[str, Any]]:
    """Expand content parts into the Messages API's block list.

    A bare string passes through untouched, so text-only history keeps its
    original shape. An assistant turn may carry only text: an image there is a
    contract misuse, not something to forward.
    """
    if isinstance(content, str):
        return content
    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, ImagePart):
            if role == "assistant":
                raise ProviderError("anthropic: an assistant message may not carry an image part")
            blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": part.media_type, "data": part.data},
            })
        else:
            blocks.append({"type": "text", "text": part.text})
    return blocks


def to_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Wire mapping. The API wants strict user/assistant alternation: an assistant
    turn's tool requests ride as ``tool_use`` blocks and consecutive tool results
    merge into one user message of ``tool_result`` blocks."""
    out: list[dict[str, Any]] = []
    buffered: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            buffered.append(
                {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
            )
            continue
        if buffered:
            out.append({"role": "user", "content": buffered})
            buffered = []
        if message.role == "assistant" and message.tool_calls:
            content: list[dict[str, Any]] = []
            blocks = _content(message.content, "assistant")
            if isinstance(blocks, str):
                if blocks:
                    content.append({"type": "text", "text": blocks})
            else:
                content.extend(blocks)
            for call in message.tool_calls:
                try:
                    arguments = json.loads(call.arguments)
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        f"anthropic: tool call {call.name!r} carries malformed JSON: {call.arguments!r}"
                    ) from exc
                block = {"type": "tool_use", "id": call.id, "name": call.name, "input": arguments}
                content.append(block)
            out.append({"role": "assistant", "content": content})
            continue
        out.append({"role": message.role, "content": _content(message.content, message.role)})
    if buffered:
        out.append({"role": "user", "content": buffered})
    return out


def to_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Tools to the Messages API's schema shape."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.parameters}
        for t in tools
    ]


def from_messages_response(response: dict[str, Any]) -> Message:
    """The reply message: ``text`` blocks joined with newlines, ``tool_use``
    blocks become :class:`ToolCall`s with the input re-encoded as JSON text
    -- parsing it is the tool's job, not the provider's."""
    try:
        blocks = response["content"]
        text = "\n".join(block["text"] for block in blocks if block.get("type") == "text")
        calls = tuple(
            ToolCall(id=block["id"], name=block["name"], arguments=json.dumps(block["input"], ensure_ascii=False))
            for block in blocks
            if block.get("type") == "tool_use"
        )
    except (KeyError, TypeError) as exc:
        raise ProviderError(f"anthropic: unexpected response shape: {response!r}") from exc
    if not text and not calls:
        raise ProviderError(f"anthropic: unexpected response shape: {response!r}")
    return Message.agent(text, tool_calls=calls)


class MessagesStreamAccumulator:
    """Assemble one streamed Messages reply from its event dicts.

    Feed each event's ``model_dump``: ``content_block_start`` opens a slot for
    each text or tool-use block by ``index`` (a text block may start late --
    a bare ``text_delta`` still accumulates), ``text_delta`` answers with a
    ``TEXT`` fragment and ``thinking_delta`` with a display-only ``REASONING``
    one that is never accumulated, and ``input_json_delta`` appends to its
    tool-use block's argument text. Other block types are ignored; a thinking
    delta needs no block slot to be forwarded.

    ``message()`` rebuilds the content blocks -- parsing the tool arguments as
    JSON, ``{}`` when a no-argument tool streamed none -- and hands them to
    :func:`from_messages_response`.
    """

    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}

    def feed(self, event: dict[str, Any]) -> tuple[Delta, ...]:
        """Accumulate one event; return the fragments it carried."""
        kind = event.get("type")
        if kind == "content_block_start":
            self._start(event)
        elif kind == "content_block_delta":
            return self._delta(event)
        return ()

    def _start(self, event: dict[str, Any]) -> None:
        try:
            index = event["index"]
            block = event["content_block"]
            block_type = block["type"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"anthropic: unexpected stream event: {event!r}") from exc
        if block_type == "text":
            slot = self._blocks.get(index)
            if slot is not None and slot["type"] == "text":
                # A bare text_delta may have opened the slot first; the late
                # start adds to it instead of dropping what already arrived.
                slot["text"] += block.get("text") or ""
            else:
                self._blocks[index] = {"type": "text", "text": block.get("text") or ""}
        elif block_type == "tool_use":
            self._blocks[index] = {
                "type": "tool_use",
                "id": block.get("id") or "",
                "name": block.get("name") or "",
                "json": "",
            }

    def _delta(self, event: dict[str, Any]) -> tuple[Delta, ...]:
        try:
            index = event["index"]
            delta = event["delta"]
            delta_type = delta["type"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"anthropic: unexpected stream event: {event!r}") from exc
        if delta_type == "thinking_delta":
            text = delta.get("thinking") or ""
            return (Delta(kind=DeltaKind.REASONING, text=text),) if text else ()
        if delta_type == "text_delta":
            text = delta.get("text") or ""
            if not text:
                return ()
            slot = self._blocks.get(index)
            if slot is None:
                slot = self._blocks[index] = {"type": "text", "text": ""}
            if slot["type"] != "text":
                return ()
            slot["text"] += text
            return (Delta(kind=DeltaKind.TEXT, text=text),)
        if delta_type == "input_json_delta":
            slot = self._blocks.get(index)
            if slot is not None and slot["type"] == "tool_use":
                slot["json"] += delta.get("partial_json") or ""
        return ()

    def message(self) -> Message:
        """The authoritative reply the accumulated events spell out."""
        content: list[dict[str, Any]] = []
        for index in sorted(self._blocks):
            slot = self._blocks[index]
            if slot["type"] == "text":
                content.append({"type": "text", "text": slot["text"]})
                continue
            try:
                arguments = json.loads(slot["json"] or "{}")
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    f"anthropic: tool call {slot['name']!r} carries malformed JSON: {slot['json']!r}"
                ) from exc
            content.append({"type": "tool_use", "id": slot["id"], "name": slot["name"], "input": arguments})
        return from_messages_response({"content": content})
