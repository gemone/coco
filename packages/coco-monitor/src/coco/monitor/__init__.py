"""The monitor: a supervising role that reviews a give-up reply and answers
with a direction.

The agent, when it stops short, says so -- "the task is not complete",
"unable to finish" -- and the turn ends there, with whatever it learned left
on the floor. This plugin puts a second role between that reply and the end
of the turn. It is a ``Model`` adapter, not a second loop: the driver selects
it by its provider's ``type``, it calls the real adapter underneath, and only
when a reply reports the work unfinished does it hold that reply back, ask a
supervising call what to do next, and hand the direction to the agent as one
more human message. A supervising role that answers ``ACCEPT`` releases the
reply unchanged -- the model's own account of what it delivered is respected;
one that answers ``CONTINUE: ...`` gets the agent another step.

The monitor's call is a session of its own: its own system prompt, its own
compressed view of the work (the request, the latest tool calls and what they
returned, the reply under review), and no tools. It can route to a different
model than the turn's: ``monitor.model`` sets the wire id, ``monitor.url`` and
``monitor.secret_name`` move the call to another endpoint -- a second opinion
is worth having from a second model.

Every failure in the monitor path is swallowed: a broken or slow supervisor
must never cost the agent the reply it already has. The budget is bounded both
ways -- consecutive reviews per turn stop at ``monitor.max_retries``, and a
reply carrying tool calls (the agent made progress) resets the count.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from msgspec.structs import replace

from coco.api.context import Context
from coco.api.models import Event, EventKind, Message
from coco.api.provider import FacadePlugin, Model, ModelSpec

#: The monitor's role. It judges, it does not work: no tools are offered, and
#: the answer is a two-word protocol so the wrapper never has to parse prose.
_MONITOR_ROLE = """\
You supervise a coding agent. You are given the task, the latest tool calls \
with what they returned, and the agent's reply that reports the work \
unfinished. Decide whether that reply leaves the task genuinely unfinished, \
or whether it is a defensible conclusion given what the tools returned.

Answer with exactly one of:
- ACCEPT -- the reply is the best available end state; nothing more is worth \
attempting.
- CONTINUE: <one concrete next step> -- the agent can still make progress. \
Name one specific action with the file, command, or value it should use. Do \
not restate the problem, do not write the code, do not explain at length."""

#: A reply that reports the work unfinished. Conservative on purpose: it is
#: read from the agent's own final text, never from tool output, and each
#: phrase names incompletion outright.
_GIVE_UP = re.compile(
    r"\b(?:"
    r"not complete|incomplete|"
    r"unable to (?:complete|finish|proceed)|"
    r"could not (?:complete|finish)|couldn.t (?:complete|finish)|"
    r"cannot (?:complete|finish)|can.t (?:complete|finish)|"
    r"have not (?:yet )?(?:finished|completed|generated|produced|written)|"
    r"was unable"
    r")\b",
    re.IGNORECASE,
)

#: How much of one tool call's arguments and result the monitor sees.
_ARG_CHARS = 200
_RESULT_CHARS = 300
#: How much of the agent's task text the monitor sees.
_TASK_CHARS = 2000
#: The longest direction the wrapper hands back.
_DIRECTION_CHARS = 400
#: The monitor's answer budget; it is a judgement, not an essay.
_MONITOR_MAX_TOKENS = 512
#: A direction that is itself a leaked tool template -- "<read_file> /app/x
#: </read_file>" -- is not a direction: the supervising model reproduced the
#: failure it was asked to fix, and handing it back would teach the agent
#: nothing.
_TEMPLATE = re.compile(r"</?[A-Za-z_][A-Za-z0-9_]*>|<arg_key>|<arg_value>")

#: The sentence that frames the direction for the agent.
_DIRECTION_FRAME = (
    "A monitor reviewed your work and this is the next step: {direction}\n"
    "Do not restate the problem or repeat what you already reported; take "
    "the step with the tools."
)


def _is_give_up(reply: Message) -> bool:
    """Whether a reply reports the work unfinished. A reply carrying tool
    calls is the agent still working, whatever its text says."""
    if reply.tool_calls:
        return False
    return bool(_GIVE_UP.search(reply.text))


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _request(messages: Sequence[Message]) -> str:
    """The task as the agent received it: the first human message."""
    for message in messages:
        if message.role == "user" and message.text.strip():
            return _clip(message.text, _TASK_CHARS)
    return "(no request found)"


def _recent_work(messages: Sequence[Message], lookback: int) -> str:
    """The latest tool calls and what they returned, newest last."""
    calls: dict[str, str] = {}
    lines: list[str] = []
    for message in messages:
        if message.role == "assistant":
            for call in message.tool_calls:
                calls[call.id] = call.name
                lines.append(
                    f"call {call.name}({_clip(call.arguments, _ARG_CHARS)})"
                )
        elif message.role == "tool":
            name = calls.get(message.tool_call_id or "", "tool")
            lines.append(f"  -> {name} returned: {_clip(message.text, _RESULT_CHARS)}")
    return "\n".join(lines[-lookback:]) if lines else "(no tool calls yet)"


def _review_prompt(messages: Sequence[Message], reply: Message, lookback: int) -> str:
    """The monitor's whole view: the request, the recent work, the reply."""
    return (
        f"# Task\n{_request(messages)}\n\n"
        f"# Latest tool calls\n{_recent_work(messages, lookback)}\n\n"
        f"# The agent's reply under review\n{_clip(reply.text, _TASK_CHARS)}"
    )


def _verdict(answer: str) -> str | None:
    """The direction to hand back, or ``None`` for ACCEPT.

    The protocol is read from the first non-empty line. An answer that does
    not follow it at all is treated as a direction: the monitor was asked for
    one, and its text is the best available reading.
    """
    text = answer.strip()
    if not text:
        return None
    first = text.splitlines()[0].strip()
    if first.upper().startswith("ACCEPT"):
        return None
    if ":" in first and first.upper().startswith("CONTINUE"):
        direction = first.split(":", 1)[1].strip()
        if direction:
            return _clip(direction, _DIRECTION_CHARS)
    return _clip(text, _DIRECTION_CHARS)


class MonitorModel(FacadePlugin):
    """``Model`` adapter: the real one, with a supervising role in front of a
    give-up reply.

    Its ``monitor`` config section: ``enabled`` (default true), ``inner`` (the
    adapter it wraps, default ``openai``), ``model`` (the wire id the monitor
    calls; empty keeps the turn's), ``url``/``secret_name`` (a different
    endpoint, when the second opinion comes from elsewhere), ``params`` (extra
    request parameters), ``max_retries`` (consecutive reviews per turn,
    default 2), ``lookback`` (how many tool lines the monitor sees, default
    12), and ``max_tokens`` (the monitor's answer budget, default 512).
    """

    provides = ((Model, "monitor"),)

    def __init__(self) -> None:
        self._ctx: Context | None = None
        self._inner_name = "openai"
        self._enabled = True
        self._model = ""
        self._url = ""
        self._secret_name = ""
        self._params: dict[str, Any] = {}
        self._max_retries = 2
        self._lookback = 12
        self._max_tokens = _MONITOR_MAX_TOKENS
        #: Consecutive reviews with no progress between them; reset by any
        #: reply that carries tool calls.
        self._reviews = 0

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._ctx = ctx
        section = ctx.config()
        self._inner_name = _text(section, "inner", self._inner_name)
        self._enabled = section.get("enabled", True) is not False
        self._model = _text(section, "model", "")
        self._url = _text(section, "url", "")
        self._secret_name = _text(section, "secret_name", "")
        params = section.get("params")
        self._params = dict(params) if isinstance(params, dict) else {}
        self._max_retries = _count(section, "max_retries", self._max_retries)
        self._lookback = _count(section, "lookback", self._lookback, minimum=1)
        self._max_tokens = _count(section, "max_tokens", self._max_tokens, minimum=1)

    def _inner(self) -> Model:
        assert self._ctx is not None
        return self._ctx.select(Model, self._inner_name)

    def _spec(self, spec: ModelSpec) -> ModelSpec:
        """The monitor's call: another role, another model if configured."""
        params = {**spec.params, **self._params}
        current = params.get("max_tokens")
        cap = self._max_tokens
        params["max_tokens"] = min(current, cap) if isinstance(current, int) else cap
        return replace(
            spec,
            id=self._model or spec.id,
            url=self._url or spec.url,
            secret=self._secret_name or spec.secret,
            system=_MONITOR_ROLE,
            params=params,
        )

    def _emit(self, kind: EventKind, detail: Mapping[str, str]) -> None:
        if self._ctx is None:
            return
        with contextlib.suppress(Exception):
            self._ctx.emit(Event(kind=kind, detail=detail))

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Any] | None = None,
        on_delta: Any = None,
    ) -> Message:
        reply = await self._inner().complete(
            messages, spec=spec, tools=tools, on_delta=on_delta
        )
        if reply.tool_calls:
            # Progress: the next give-up gets a fresh budget.
            self._reviews = 0
            return reply
        if not tools:
            # The turn's closing round runs without tools: a direction there
            # could only reword the last text, never act on it.
            return reply
        if (
            not self._enabled
            or self._reviews >= self._max_retries
            or not _is_give_up(reply)
        ):
            return reply
        self._reviews += 1
        try:
            answer = await self._inner().complete(
                [Message.human(_review_prompt(messages, reply, self._lookback))],
                spec=self._spec(spec),
            )
            direction = _verdict(answer.text)
        except Exception:  # the monitor must never cost the agent its reply
            self._emit(
                EventKind.GUARD,
                {"action": "monitor", "reason": "failed", "attempt": str(self._reviews)},
            )
            return reply
        if direction is None:
            self._emit(
                EventKind.GUARD,
                {"action": "monitor", "reason": "accepted", "attempt": str(self._reviews)},
            )
            return reply
        if _TEMPLATE.search(direction):
            self._emit(
                EventKind.GUARD,
                {"action": "monitor", "reason": "failed", "attempt": str(self._reviews)},
            )
            return reply
        self._emit(
            EventKind.GUARD,
            {
                "action": "monitor",
                "reason": "continue",
                "direction": direction,
                "attempt": str(self._reviews),
            },
        )
        self._emit(
            EventKind.CORRECTION,
            {"text": direction, "reason": "monitor_direction"},
        )
        try:
            return await self._inner().complete(
                [
                    *messages,
                    reply,
                    Message.human(_DIRECTION_FRAME.format(direction=direction)),
                ],
                spec=spec,
                tools=tools,
                on_delta=on_delta,
            )
        except Exception:
            return reply


def _text(section: Mapping[str, Any], key: str, default: str) -> str:
    value = section.get(key, default)
    return value.strip() if isinstance(value, str) else default


def _count(
    section: Mapping[str, Any], key: str, default: int, *, minimum: int = 0
) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        return default
    return value

