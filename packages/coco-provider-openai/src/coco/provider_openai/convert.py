"""Wire mapping for the Chat Completions API.

Pure dict-level functions: coco ``Message``/``Tool`` in, the API's JSON shapes
out. Tests pin them without a client or a network.
"""

from collections.abc import Sequence
from typing import Any

from coco.api.errors import ProviderError
from coco.api.models import Message, ToolCall
from coco.api.tools import Tool


def to_chat_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Wire mapping: coco's roles are already OpenAI's roles; an assistant turn's
    tool requests ride as ``tool_calls`` and each result answers as role ``tool``."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            out.append({
                "role": "assistant",
                "content": message.content or None,
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in message.tool_calls
                ],
            })
        elif message.role == "tool":
            out.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
        else:
            out.append({"role": message.role, "content": message.content})
    return out


def to_chat_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Tools to the Chat Completions function shape."""
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def from_chat_completion(response: dict[str, Any]) -> Message:
    """The reply message: content (``None`` stays empty), and each entry in
    ``tool_calls`` becomes a :class:`ToolCall` carrying the JSON text the model
    produced -- parsing it is the tool's job, not the provider's."""
    try:
        message = response["choices"][0]["message"]
        content = message.get("content")
        calls = tuple(
            ToolCall(id=call["id"], name=call["function"]["name"], arguments=call["function"]["arguments"])
            for call in message.get("tool_calls") or ()
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"openai: unexpected response shape: {response!r}") from exc
    return Message.agent(content or "", tool_calls=calls)
