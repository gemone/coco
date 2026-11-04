"""Wire mapping for the Anthropic Messages API.

Pure dict-level functions: coco ``Message``/``Tool`` in, the API's JSON shapes
out. Tests pin them without a client or a network.
"""

import json
from collections.abc import Sequence
from typing import Any

from coco.api.errors import ProviderError
from coco.api.models import Message, ToolCall
from coco.api.tools import Tool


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
            if message.content:
                content.append({"type": "text", "text": message.content})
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
        out.append({"role": message.role, "content": message.content})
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
