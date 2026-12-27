"""Wire mapping for the Chat Completions API.

Pure dict-level functions: coco ``Message``/``Tool`` in, the API's JSON shapes
out. Tests pin them without a client or a network.

Audit contract: every mapped reply carries the call's ``finish_reason`` and
``usage`` when the wire reported them. ``finish_reason`` is already an
openai-style token ("stop", "length", "tool_calls", ...) and passes through
as-is; ``usage`` renames ``prompt_tokens``/``completion_tokens`` into the
normalized ``input_tokens``/``output_tokens`` and maps
``prompt_tokens_details.cached_tokens`` to ``cache_read_input_tokens`` (a
subset of ``input_tokens``). A reply without either keeps the fields ``None``
-- the audit is additive, never a reply failure.
"""

from collections.abc import Sequence
from typing import Any

import msgspec
from coco.api.errors import ProviderError
from coco.api.models import CACHE_READ_INPUT_TOKENS, ContentPart, ImagePart, Message, ToolCall
from coco.api.provider import Delta, DeltaKind
from coco.api.tools import Tool


def _assistant_text(message: Message) -> str:
    """An assistant turn's text; an image part there is a contract misuse."""
    if message.images:
        raise ProviderError("openai: an assistant message may not carry an image part")
    return message.text


def _user_content(content: str | tuple[ContentPart, ...]) -> str | list[dict[str, Any]]:
    """User content as bare text or the API's text/image_url part list."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, ImagePart):
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{part.media_type};base64,{part.data}"},
            })
        else:
            parts.append({"type": "text", "text": part.text})
    return parts


def to_chat_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Wire mapping: coco's roles are already OpenAI's roles; an assistant turn's
    tool requests ride as ``tool_calls`` and each result answers as role ``tool``."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            out.append({
                "role": "assistant",
                # Empty text rides as "": the chat API accepts an empty
                # string, while a null content is refused by proxies that
                # translate the turn to the Responses shape.
                "content": _assistant_text(message),
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in message.tool_calls
                ],
            })
        elif message.role == "tool":
            out.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
        elif message.role == "assistant":
            out.append({"role": "assistant", "content": _assistant_text(message)})
        else:
            out.append({"role": "user", "content": _user_content(message.content)})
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
    produced -- parsing it is the tool's job, not the provider's.

    The audit fields ride along when the wire named them: the choice's
    ``finish_reason`` passes through (openai's tokens are the normalized set)
    and ``usage`` is renamed into ``{"input_tokens", "output_tokens"}`` -- a
    malformed or absent ``usage`` costs the field, never the reply.
    """
    try:
        choice = response["choices"][0]
        message = choice["message"]
        content = message.get("content")
        calls = tuple(
            ToolCall(id=call["id"], name=call["function"]["name"], arguments=call["function"]["arguments"])
            for call in message.get("tool_calls") or ()
        )
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"openai: unexpected response shape: {response!r}") from exc
    return msgspec.structs.replace(
        Message.agent(content or "", tool_calls=calls),
        finish_reason=choice.get("finish_reason"),
        usage=_usage(raw=response.get("usage")),
    )


def _usage_from(
    raw: Any, input_key: str, output_key: str, *detail_keys: str
) -> dict[str, int] | None:
    """Wire usage normalized to ``input_tokens``/``output_tokens`` plus
    ``cache_read_input_tokens`` when a token-detail table reports
    ``cached_tokens``. Both OpenAI key families (``prompt_tokens`` /
    ``completion_tokens`` and ``input_tokens`` / ``output_tokens``) share this.
    Absent or malformed input answers ``None`` -- the audit rides on the reply,
    it never fails one."""
    if not isinstance(raw, dict):
        return None
    try:
        usage = {
            "input_tokens": int(raw[input_key]),
            "output_tokens": int(raw[output_key]),
        }
    except (KeyError, TypeError, ValueError):
        return None
    for key in detail_keys:
        details = raw.get(key)
        if not isinstance(details, dict):
            continue
        cached = details.get("cached_tokens")
        if cached is None:
            continue
        try:
            usage[CACHE_READ_INPUT_TOKENS] = int(cached)
            break
        except (TypeError, ValueError):
            continue
    return usage


def _usage(raw: Any) -> dict[str, int] | None:
    """Chat Completions usage: ``prompt_tokens``/``completion_tokens``."""
    return _usage_from(
        raw,
        "prompt_tokens",
        "completion_tokens",
        "prompt_tokens_details",
        "input_tokens_details",
    )


class ChatStreamAccumulator:
    """Assemble one streamed Chat Completions reply from its chunk dicts.

    Pure dicts in, like the rest of the module: feed each chunk's
    ``model_dump`` and each call answers with the :class:`Delta` fragments it
    carried -- an empty tuple when it carried none. Only ``content`` enters the
    reply body; ``reasoning_content`` (DeepSeek) and ``reasoning`` (some
    gateways) stream as display-only reasoning, ahead of the body when one
    chunk carries both.

    ``tool_calls`` arrive fragmented across chunks and are keyed by ``index``:
    ``id`` is overwritten when a chunk carries one, names and arguments are
    concatenated. ``message()`` rebuilds the non-streaming response shape and
    hands it to :func:`from_chat_completion`, so the authoritative reply is
    mapped exactly once, by the same function -- the choice's ``finish_reason``
    and the terminal ``usage`` ride along under the same audit contract as the
    buffered path.

    ``usage`` capture tolerates the chunk order gateways vary: the usage-only
    chunk (empty ``choices``) reports it under ``include_usage``, any chunk may
    carry one, and the last chunk reporting wins.
    """

    def __init__(self) -> None:
        self._content: list[str] = []
        self._calls: dict[int, dict[str, str]] = {}
        self._finish_reason: str | None = None
        self._usage: dict[str, int] | None = None

    def feed(self, chunk: dict[str, Any]) -> tuple[Delta, ...]:
        """Accumulate one chunk; return the fragments it carried."""
        try:
            choices = chunk.get("choices") or ()
            if not choices:
                # A usage-only chunk carries no reply body; its usage is the
                # point. Capture it before the body-less return.
                self._usage = _usage(raw=chunk.get("usage")) or self._usage
                return ()
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            if finish_reason is not None:
                self._finish_reason = finish_reason
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            text = delta.get("content") or ""
            calls = delta.get("tool_calls") or ()
        except (AttributeError, TypeError) as exc:
            raise ProviderError(f"openai: unexpected stream chunk: {chunk!r}") from exc
        fragments: list[Delta] = []
        if reasoning:
            fragments.append(Delta(kind=DeltaKind.REASONING, text=reasoning))
        if text:
            self._content.append(text)
            fragments.append(Delta(kind=DeltaKind.TEXT, text=text))
        for call in calls:
            self._add_call(call)
        self._usage = _usage(raw=chunk.get("usage")) or self._usage
        return tuple(fragments)

    def _add_call(self, call: Any) -> None:
        try:
            index = call["index"]
            function = call.get("function") or {}
        except (KeyError, AttributeError, TypeError) as exc:
            raise ProviderError(f"openai: unexpected stream tool call: {call!r}") from exc
        slot = self._calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
        if call.get("id"):
            slot["id"] = call["id"]
        if function.get("name"):
            slot["name"] += function["name"]
        if function.get("arguments"):
            slot["arguments"] += function["arguments"]

    def message(self) -> Message:
        """The authoritative reply the accumulated fragments spell out."""
        calls = [
            {
                "id": self._calls[index]["id"],
                "type": "function",
                "function": {
                    "name": self._calls[index]["name"],
                    # A no-argument call streams no fragments; an empty string
                    # would not parse as JSON, so mirror the anthropic mapper.
                    "arguments": self._calls[index]["arguments"] or "{}",
                },
            }
            for index in sorted(self._calls)
        ]
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self._content)}
        if calls:
            message["tool_calls"] = calls
        completion: dict[str, Any] = {"choices": [{"message": message}]}
        if self._finish_reason is not None:
            completion["choices"][0]["finish_reason"] = self._finish_reason
        if self._usage is not None:
            # The captured usage rides back in its wire shape, so
            # from_chat_completion maps it exactly once like everything else.
            wire_usage: dict[str, Any] = {
                "prompt_tokens": self._usage["input_tokens"],
                "completion_tokens": self._usage["output_tokens"],
            }
            cached = self._usage.get(CACHE_READ_INPUT_TOKENS)
            if cached is not None:
                wire_usage["prompt_tokens_details"] = {"cached_tokens": cached}
            completion["usage"] = wire_usage
        return from_chat_completion(completion)
