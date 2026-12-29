"""Wire mapping for the Anthropic Messages API.

Pure dict-level functions: coco ``Message``/``Tool`` in, the API's JSON shapes
out. Tests pin them without a client or a network.

Audit contract: every mapped reply carries the call's ``finish_reason`` and
``usage`` when the wire reported them. ``finish_reason`` normalizes the
Messages API's ``stop_reason`` into the openai-style tokens --
``max_tokens`` to ``length``, ``end_turn`` to ``stop``, ``tool_use`` to
``tool_calls`` -- and an unknown reason passes through as reported;
``usage`` keeps its ``input_tokens``/``output_tokens`` keys and adds
``cache_read_input_tokens``/``cache_creation_input_tokens`` when reported.
A reply without either keeps the fields ``None`` -- the audit is additive,
never a reply failure.
"""

import contextlib
import json
from collections.abc import Sequence
from typing import Any

import msgspec
from coco.api.errors import ProviderError
from coco.api.models import (
    CACHE_CREATION_INPUT_TOKENS,
    CACHE_READ_INPUT_TOKENS,
    ContentPart,
    ImagePart,
    Message,
    ToolCall,
)
from coco.api.provider import CachePolicy, Delta, DeltaKind
from coco.api.tools import Tool


def cache_control(policy: CachePolicy) -> dict[str, Any]:
    """The wire ``cache_control`` marker for one prompt-cache policy."""
    control: dict[str, Any] = {"type": "ephemeral"}
    if policy.ttl:
        control["ttl"] = policy.ttl
    return control


def _mark_last_block(blocks: list[dict[str, Any]], control: dict[str, Any]) -> None:
    """Attach a cache breakpoint to the last content block in place."""
    if blocks:
        blocks[-1] = {**blocks[-1], "cache_control": dict(control)}


def _mark_message_content(message: dict[str, Any], control: dict[str, Any]) -> None:
    """Attach a cache breakpoint to a message's trailing content block."""
    content = message.get("content")
    if isinstance(content, str):
        if content:
            message["content"] = [
                {"type": "text", "text": content, "cache_control": dict(control)}
            ]
    elif isinstance(content, list):
        _mark_last_block(content, control)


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


def to_messages(
    messages: list[Message], *, cache_control: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Wire mapping. The API wants strict user/assistant alternation: an assistant
    turn's tool requests ride as ``tool_use`` blocks, consecutive tool results
    merge into one user message of ``tool_result`` blocks, and consecutive user
    turns merge into one user message -- the ledger's corrective prompts (the
    loop's round-budget capilogue, the truncated-reply nudge) may follow a user
    turn or a tool result directly, and two ``user`` messages in a row would
    fail the call. When ``cache_control`` is given, the trailing block of the
    final message carries the cache breakpoint."""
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
        mapped = _content(message.content, message.role)
        if message.role == "user" and out and out[-1]["role"] == "user":
            out[-1]["content"] = _merged(out[-1]["content"], mapped)
            continue
        out.append({"role": message.role, "content": mapped})
    if buffered:
        out.append({"role": "user", "content": buffered})
    if cache_control is not None and out:
        _mark_message_content(out[-1], cache_control)
    return out


def _text_blocks(content: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One user turn's content as a block list: a bare string becomes one
    text block, a part list passes through."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content)


def _merged(
    left: str | list[dict[str, Any]], right: str | list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Two user turns' contents as one block list, in order."""
    return _text_blocks(left) + _text_blocks(right)


def to_tools(
    tools: Sequence[Tool], *, cache_control: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Tools to the Messages API's schema shape; with ``cache_control`` the
    last definition carries the cache breakpoint."""
    mapped = [
        {"name": t.name, "description": t.description, "input_schema": t.parameters}
        for t in tools
    ]
    if cache_control is not None and mapped:
        mapped[-1] = {**mapped[-1], "cache_control": dict(cache_control)}
    return mapped


def from_messages_response(response: dict[str, Any]) -> Message:
    """The reply message: ``text`` blocks joined with newlines, ``tool_use``
    blocks become :class:`ToolCall`s with the input re-encoded as JSON text
    -- parsing it is the tool's job, not the provider's. ``thinking`` and
    ``redacted_thinking`` blocks are ignored for the body; a reply that
    carries only those, or that stopped on ``max_tokens`` with no text and
    no calls, is an empty message so the loop can retry it. A response with
    no text, no calls, no reasoning, and no truncation is still a shape error.

    The audit fields ride along when the wire named them: ``stop_reason``
    normalizes through the module's mapping into a finish token, and
    ``usage`` keeps its ``input_tokens``/``output_tokens`` keys. A malformed
    or absent audit payload costs the fields, never the reply.
    """
    try:
        blocks = response["content"]
        text = "\n".join(block["text"] for block in blocks if block.get("type") == "text")
        calls = tuple(
            ToolCall(id=block["id"], name=block["name"], arguments=json.dumps(block["input"], ensure_ascii=False))
            for block in blocks
            if block.get("type") == "tool_use"
        )
        reasoning = any(
            block.get("type") in {"thinking", "redacted_thinking"} for block in blocks
        )
    except (KeyError, TypeError) as exc:
        raise ProviderError(f"anthropic: unexpected response shape: {response!r}") from exc
    if not text and not calls and response.get("stop_reason") != "max_tokens" and not reasoning:
        raise ProviderError(f"anthropic: unexpected response shape: {response!r}")
    return msgspec.structs.replace(
        Message.agent(text, tool_calls=calls),
        finish_reason=_finish_reason(response.get("stop_reason")),
        usage=_usage(raw=response.get("usage")),
    )


#: The Messages API's stop reasons into the audit's openai-style tokens; an
#: unknown reason passes through as reported.
_STOP_REASONS = {
    "end_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def _finish_reason(stop_reason: Any) -> str | None:
    """``stop_reason`` through the normalization map; ``None`` stays ``None``."""
    if stop_reason is None:
        return None
    return _STOP_REASONS.get(stop_reason, stop_reason)


def _cache_fields(raw: dict[str, Any]) -> dict[str, int]:
    """The cache-accounting fields a wire usage dict carries, if any.

    ``cache_creation_input_tokens`` and ``cache_read_input_tokens`` are kept
    separately from ``input_tokens`` (Anthropic's additive accounting); a
    missing or malformed field is skipped rather than failing the reply.
    """
    fields: dict[str, int] = {}
    for key in (CACHE_READ_INPUT_TOKENS, CACHE_CREATION_INPUT_TOKENS):
        value = raw.get(key)
        if value is None:
            continue
        try:
            fields[key] = int(value)
        except (TypeError, ValueError):
            continue
    return fields


def _usage(raw: Any) -> dict[str, int] | None:
    """The wire usage, kept under its ``input_tokens``/``output_tokens`` keys
    plus the cache read/write keys when the wire reported them. Absent or
    malformed base input answers ``None`` -- the audit rides on the reply, it
    never fails one."""
    if not isinstance(raw, dict):
        return None
    try:
        usage = {
            "input_tokens": int(raw["input_tokens"]),
            "output_tokens": int(raw["output_tokens"]),
        }
    except (KeyError, TypeError, ValueError):
        return None
    usage.update(_cache_fields(raw))
    return usage


class MessagesStreamAccumulator:
    """Assemble one streamed Messages reply from its event dicts.

    Feed each event's ``model_dump``: ``content_block_start`` opens a slot for
    each text or tool-use block by ``index`` (a text block may start late --
    a bare ``text_delta`` still accumulates), ``text_delta`` answers with a
    ``TEXT`` fragment and ``thinking_delta`` with a display-only ``REASONING``
    one that is never accumulated, and ``input_json_delta`` appends to its
    tool-use block's argument text. Other block types are ignored; a thinking
    delta needs no block slot to be forwarded. A thinking-only stream still
    marks that reasoning arrived, so ``message()`` can hand an empty reply
    to :func:`from_messages_response` instead of a shape error.

    ``message()`` rebuilds the content blocks -- parsing the tool arguments as
    JSON, ``{}`` when a no-argument tool streamed none -- and hands them to
    :func:`from_messages_response` with the audit halves the events carried:
    ``message_start`` reports the input tokens, ``message_delta`` the stop
    reason and the output tokens. A ``tool_use`` whose JSON does not parse is
    a provider error unless the stop reason is ``max_tokens``: that partial
    call is dropped so the reply lands with ``finish_reason="length"`` and
    the loop's truncated-reply guard can recover.
    """

    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}
        self._stop_reason: str | None = None
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None
        self._cache_usage: dict[str, int] = {}
        self._had_reasoning: bool = False

    def feed(self, event: dict[str, Any]) -> tuple[Delta, ...]:
        """Accumulate one event; return the fragments it carried."""
        kind = event.get("type")
        if kind == "content_block_start":
            self._start(event)
        elif kind == "content_block_delta":
            return self._delta(event)
        elif kind == "message_start":
            self._tokens_in(event)
        elif kind == "message_delta":
            self._finish(event)
        return ()

    def _tokens_in(self, event: dict[str, Any]) -> None:
        """``message_start``'s usage: the input-token and cache halves of the
        audit. A missing or malformed usage costs the field, never the reply."""
        try:
            usage = event["message"]["usage"]
        except (KeyError, TypeError):
            return
        if not isinstance(usage, dict):
            return
        with contextlib.suppress(KeyError, TypeError, ValueError):
            self._input_tokens = int(usage["input_tokens"])
        with contextlib.suppress(KeyError, TypeError, ValueError):
            self._output_tokens = int(usage["output_tokens"])
        self._cache_usage.update(_cache_fields(usage))

    def _finish(self, event: dict[str, Any]) -> None:
        """``message_delta``'s halves: the stop reason and the output-token
        count. A missing or malformed usage costs the field, never the
        reply."""
        try:
            delta = event["delta"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"anthropic: unexpected stream event: {event!r}") from exc
        stop_reason = delta.get("stop_reason")
        if stop_reason is not None:
            self._stop_reason = stop_reason
        usage = event.get("usage") or None
        if isinstance(usage, dict):
            with contextlib.suppress(KeyError, TypeError, ValueError):
                self._output_tokens = int(usage["output_tokens"])
            self._cache_usage.update(_cache_fields(usage))

    def _start(self, event: dict[str, Any]) -> None:
        try:
            index = event["index"]
            block = event["content_block"]
            block_type = block["type"]
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"anthropic: unexpected stream event: {event!r}") from exc
        if block_type in {"thinking", "redacted_thinking"}:
            self._had_reasoning = True
            return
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
            self._had_reasoning = True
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
                if self._stop_reason == "max_tokens":
                    # Truncated mid-call: drop the partial tool_use so the
                    # loop sees finish_reason="length" with no structured
                    # calls and recovers through its truncated_empty guard.
                    continue
                raise ProviderError(
                    f"anthropic: tool call {slot['name']!r} carries malformed JSON: {slot['json']!r}"
                ) from exc
            content.append({"type": "tool_use", "id": slot["id"], "name": slot["name"], "input": arguments})
        if self._had_reasoning and not content:
            # Thinking never occupies a content slot; a reasoning-only stream
            # still has to look like one so from_messages_response accepts it.
            content.append({"type": "thinking", "thinking": ""})
        response: dict[str, Any] = {"content": content}
        if self._stop_reason is not None:
            response["stop_reason"] = self._stop_reason
        if self._input_tokens is not None and self._output_tokens is not None:
            usage = {"input_tokens": self._input_tokens, "output_tokens": self._output_tokens}
            usage.update(self._cache_usage)
            response["usage"] = usage
        return from_messages_response(response)
