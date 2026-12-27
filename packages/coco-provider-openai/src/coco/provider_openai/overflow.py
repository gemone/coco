"""Context-overflow detection shared by the OpenAI adapters' error paths.

The OpenAI APIs signal a prompt that exceeds the model's context window with
HTTP 400 and a structured error code ``context_length_exceeded`` (or a message
saying the maximum context length was exceeded). OpenAI-compatible gateways
spell the same condition differently, so the text is matched too. The
classification is the same for the buffered error path and for a stream's
``error`` / ``response.failed`` event.
"""

from collections.abc import Mapping
from typing import Any

from coco.api.errors import CONTEXT_OVERFLOW

#: Structured error codes the OpenAI APIs (and compatible gateways) use for a
#: prompt that exceeds the model's context window.
_OVERFLOW_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_overflow",
        "prompt_too_long",
    }
)

#: Message fragments that name the same condition when the endpoint carries no
#: structured code (or spells it only in ``error.message``).
_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "context length",
    "maximum context length",
    "prompt is too long",
    "too many tokens",
    "input is too long",
    "reduce the length of the messages",
    "exceeds the context window",
)


def overflow_reason(code: str, text: str) -> str | None:
    """``CONTEXT_OVERFLOW`` when the code or text names a context overflow.

    ``code`` is the structured error code (lowercased for the match); ``text``
    is the error message, or the whole exception/event repr when no message is
    structured. ``None`` leaves the caller to classify the failure otherwise.
    """
    lowered = text.lower()
    if code.lower() in _OVERFLOW_CODES or any(marker in lowered for marker in _OVERFLOW_MARKERS):
        return CONTEXT_OVERFLOW
    return None


def error_fields(payload: Any) -> tuple[str, str]:
    """The ``(code, message)`` an error object carries.

    Accepts the OpenAI error object shape (``code``/``type``/``message``) or a
    wrapper holding it under ``error`` (a response body or a stream event).
    """
    if not isinstance(payload, Mapping):
        return "", ""
    nested = payload.get("error")
    error: Mapping[str, Any] = nested if isinstance(nested, Mapping) else payload
    code = error.get("code") or error.get("type") or ""
    message = error.get("message") or ""
    return str(code), str(message)
