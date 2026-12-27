"""Wire mapping for the Responses API.

The same pure-dict style as the Chat Completions mapping, against the other
API's item shapes: history rides as flat input items, replies come back as
output items.

Audit contract: every mapped reply carries the call's ``finish_reason`` and
``usage`` when the wire reported them. ``finish_reason`` normalizes the
terminal status into the openai-style tokens -- ``completed`` becomes
``stop`` (or ``tool_calls`` when the reply carries calls), an
``incomplete`` reply with ``incomplete_details.reason``
``max_output_tokens`` becomes ``length``; ``usage`` keeps its
``input_tokens``/``output_tokens`` keys and maps
``input_tokens_details.cached_tokens`` to ``cache_read_input_tokens`` (a
subset of ``input_tokens``). A reply without either keeps the fields ``None``
-- the audit is additive, never a reply failure.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import msgspec
from coco.api.errors import ProviderError
from coco.api.models import CACHE_READ_INPUT_TOKENS, ContentPart, ImagePart, Message, ToolCall
from coco.api.provider import Delta, DeltaKind
from coco.api.tools import Tool

from coco.provider_openai.overflow import error_fields, overflow_reason


def _stream_overflow_reason(event: Mapping[str, Any]) -> str | None:
    """``context_overflow`` when a stream failure event names one.

    An ``error`` event carries the code and message itself; a
    ``response.failed`` event nests them under ``response.error``. Anything the
    stream did not spell as an overflow passes through with no reason.
    """
    payload: Any = event
    if event.get("type") == "response.failed":
        response = event.get("response")
        if isinstance(response, Mapping):
            payload = response
    code, message = error_fields(payload)
    return overflow_reason(code, f"{message} {event!r}")


def _assistant_text(message: Message) -> str:
    """An assistant turn's text; an image part there is a contract misuse."""
    if message.images:
        raise ProviderError("openai-responses: an assistant message may not carry an image part")
    return message.text


def _user_content(content: str | tuple[ContentPart, ...]) -> list[dict[str, Any]]:
    """User content as the API's input_text/input_image part list."""
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, ImagePart):
            parts.append({
                "type": "input_image",
                "image_url": f"data:{part.media_type};base64,{part.data}",
                "detail": "auto",
            })
        else:
            parts.append({"type": "input_text", "text": part.text})
    return parts


def to_responses_input(messages: list[Message]) -> list[dict[str, Any]]:
    """History to flat input items. An assistant turn's tool requests become
    one ``function_call`` item per call -- its text, if any, rides ahead as
    its own assistant item -- and each result answers as a
    ``function_call_output`` item keyed by the call id."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            text = _assistant_text(message)
            if text:
                out.append({"role": "assistant", "content": [{"type": "output_text", "text": text}]})
            for call in message.tool_calls:
                try:
                    json.loads(call.arguments)
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        f"openai-responses: tool call {call.name!r} carries malformed JSON: {call.arguments!r}"
                    ) from exc
                item = {"type": "function_call", "call_id": call.id, "name": call.name, "arguments": call.arguments}
                out.append(item)
        elif message.role == "tool":
            out.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content})
        elif message.role == "assistant":
            out.append({
                "role": "assistant",
                "content": [{"type": "output_text", "text": _assistant_text(message)}],
            })
        else:
            out.append({"role": "user", "content": _user_content(message.content)})
    return out


def to_responses_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Tools to the Responses API's flat function shape."""
    return [
        {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
        for t in tools
    ]


def from_responses_response(response: dict[str, Any]) -> Message:
    """The reply message: ``output`` items of type ``message`` donate their
    ``output_text`` parts (joined with newlines) and ``function_call`` items
    become :class:`ToolCall`s; reasoning and other item types are ignored.

    The audit fields ride along when the wire named them: the terminal
    status normalizes to a finish token -- ``completed`` becomes ``stop``,
    or ``tool_calls`` when the reply carries calls, and an ``incomplete``
    reply maps its ``incomplete_details.reason`` (``max_output_tokens`` to
    ``length``); ``usage`` keeps its ``input_tokens``/``output_tokens``
    keys. A malformed or absent audit payload costs the fields, never the
    reply.
    """
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    try:
        for item in response["output"]:
            if item.get("type") == "message":
                text_parts.extend(part["text"] for part in item["content"] if part.get("type") == "output_text")
            elif item.get("type") == "function_call":
                calls.append(ToolCall(id=item["call_id"], name=item["name"], arguments=item["arguments"]))
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"openai-responses: unexpected response shape: {response!r}") from exc
    if not text_parts and not calls:
        raise ProviderError(f"openai-responses: unexpected response shape: {response!r}")
    return msgspec.structs.replace(
        Message.agent("\n".join(text_parts), tool_calls=tuple(calls)),
        finish_reason=_finish_reason(response, calls=bool(calls)),
        usage=_usage(raw=response.get("usage")),
    )


def _usage(raw: Any) -> dict[str, int] | None:
    """The wire usage, kept under its ``input_tokens``/``output_tokens`` keys
    plus ``cache_read_input_tokens`` when
    ``input_tokens_details.cached_tokens`` reports the cached subset. Absent or
    malformed input answers ``None`` -- the audit rides on the reply, it never
    fails one."""
    if not isinstance(raw, dict):
        return None
    try:
        usage = {
            "input_tokens": int(raw["input_tokens"]),
            "output_tokens": int(raw["output_tokens"]),
        }
    except (KeyError, TypeError, ValueError):
        return None
    for key in ("input_tokens_details", "prompt_tokens_details"):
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


def _finish_reason(response: dict[str, Any], calls: bool) -> str | None:
    """The terminal status, normalized to the openai-style finish tokens.

    ``completed`` is a plain stop unless the reply carries calls;
    ``incomplete`` maps its ``incomplete_details.reason`` -- ``length`` names
    the token limit, an unknown reason passes through.
    """
    status = response.get("status")
    if status == "completed":
        return "tool_calls" if calls else "stop"
    if status == "incomplete":
        details = response.get("incomplete_details")
        if isinstance(details, dict):
            reason = details.get("reason")
            if isinstance(reason, str) and reason != "max_output_tokens":
                return reason
        return "length"
    return None


class ResponsesStreamAccumulator:
    """Assemble one streamed Responses reply from its event dicts.

    Feed each event's ``model_dump``: ``response.output_text.delta`` answers
    with a ``TEXT`` fragment, and ``response.reasoning_summary_text.delta`` or
    ``response.reasoning_text.delta`` with a display-only ``REASONING`` one.
    ``response.completed`` or ``response.incomplete`` records the final
    response object -- a truncated reply is still a reply, as on the buffered
    path -- which ``message()`` maps through :func:`from_responses_response`,
    audit fields and all. An ``error`` or ``response.failed`` event fails the
    stream, and so does a stream that ends without either terminal event.
    """

    def __init__(self) -> None:
        self._response: dict[str, Any] | None = None

    def feed(self, event: dict[str, Any]) -> tuple[Delta, ...]:
        """Accumulate one event; return the fragments it carried."""
        kind = event.get("type")
        if kind in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
            text = event.get("delta") or ""
            return (Delta(kind=DeltaKind.REASONING, text=text),) if text else ()
        if kind == "response.output_text.delta":
            text = event.get("delta") or ""
            return (Delta(kind=DeltaKind.TEXT, text=text),) if text else ()
        if kind in {"response.completed", "response.incomplete"}:
            try:
                self._response = event["response"]
            except (KeyError, TypeError) as exc:
                raise ProviderError(f"openai-responses: unexpected stream event: {event!r}") from exc
        elif kind in {"error", "response.failed"}:
            reason = _stream_overflow_reason(event)
            raise ProviderError(
                f"openai-responses: stream failed: {event!r}",
                reason=reason,
            )
        return ()

    def message(self) -> Message:
        """The authoritative reply the terminal event carried."""
        if self._response is None:
            raise ProviderError(
                "openai-responses: stream ended without a completed or incomplete response"
            )
        return from_responses_response(self._response)
