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
ways -- every turn starts with a fresh count of consecutive reviews, stopping
at ``monitor.max_retries``, and a reply carrying tool calls (the agent made
progress) resets the count within the turn. Each turn's count is keyed by its
trace identity, so another turn or another session never spends or resets it.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any

import msgspec
from msgspec.structs import replace

from coco.api import tracing
from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import ConfigError
from coco.api.models import Event, EventKind, Message, Provenance
from coco.api.notices import publish_notice, publish_status
from coco.api.provider import (
    Delta,
    FacadePlugin,
    Model,
    ModelSpec,
    complete_with_policy,
)
from coco.api.text import clip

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
#: Every monitor call is fail-open: one short wait lets a transient 429 heal,
#: and any later failure releases the agent's reply.
_MONITOR_RETRIES = 1
_MONITOR_BASE_SECONDS = 1.0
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
#: How many recent turn budgets the adapter keeps. A turn gets a fresh count
#: from its trace identity; retaining every turn would grow the map for the
#: assembly's lifetime.
_BUDGET_TURNS = 256


def _is_give_up(reply: Message) -> bool:
    """Whether a reply reports the work unfinished. A reply carrying tool
    calls is the agent still working, whatever its text says."""
    if reply.tool_calls:
        return False
    return bool(_GIVE_UP.search(reply.text))


#: The marker appended past the monitor's character budget on a cut.
_CLIP_MARKER = "…"


def _clip(text: str, limit: int) -> str:
    """Whitespace collapsed, then cut past ``limit``: the marker appends on
    top of the limit, so a cut keeps ``limit`` characters plus the marker.

    ``clip`` counts the marker inside its width; asking for ``limit +
    len(marker)`` gives exactly the kept ``limit`` characters and the marker.
    """
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return clip(text, limit + len(_CLIP_MARKER), marker=_CLIP_MARKER)


def _request(messages: Sequence[Message]) -> str:
    """The task as the agent received it: the first human message."""
    for message in messages:
        if (
            message.role == "user"
            and message.provenance is Provenance.HUMAN
            and message.text.strip()
        ):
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


_STATUS_ID = "monitor"


async def _publish_status(ctx: Context, enabled: bool) -> None:
    """Contribute the monitor's state as a generic status item, best effort."""
    try:
        await publish_status(ctx, _STATUS_ID, enabled)
    except Exception:
        return


async def _publish_notice(ctx: Context, *, level: str, text: str) -> None:
    """Publish one generic notice through the resource API, best effort."""
    try:
        await publish_notice(ctx, "monitor", level, text)
    except Exception:
        return


class MonitorConfig(Section, frozen=True):
    """The ``monitor`` section: the supervising call's route and budget.

    ``enabled`` (default true) makes the adapter a pure passthrough when
    false. ``inner`` is the adapter it wraps (default ``"openai"``), by its
    registered name. ``model`` is the review's wire id (default "" -- the
    turn's own); ``url`` and ``secret_name`` move the review to another
    endpoint, the secret a ``credentials.yaml`` name (both default "").
    ``params`` is a free mapping of extra request parameters for the review
    (default empty), passed to the adapter as written. ``max_retries`` bounds
    the consecutive reviews one turn gets (at least 0; default 2); every turn
    starts with a fresh count, and a reply carrying tool calls resets it.
    ``lookback`` is how many tool lines the review sees (at least 1; default
    12) and ``max_tokens`` its answer budget (at least 1; default 512).
    """

    enabled: bool = True
    inner: str = "openai"
    model: str = ""
    url: str = ""
    secret_name: str = ""
    params: dict[str, Any] = msgspec.field(default_factory=dict)
    max_retries: Annotated[int, msgspec.Meta(ge=0)] = 2
    lookback: Annotated[int, msgspec.Meta(ge=1)] = 12
    max_tokens: Annotated[int, msgspec.Meta(ge=1)] = _MONITOR_MAX_TOKENS


class MonitorModel(FacadePlugin):
    """``Model`` adapter: the real one, with a supervising role in front of a
    give-up reply.

    Its ``monitor`` config section is ``MonitorConfig``, whose docstring says
    what each field does.
    """

    provides = ((Model, "monitor"),)
    config_spec = MonitorConfig

    def __init__(self) -> None:
        self._ctx: Context | None = None
        self._cfg = MonitorConfig()
        #: Consecutive reviews with no progress between them, per turn trace;
        #: reset by any reply that carries tool calls.
        self._reviews_by_turn: dict[tracing.Trace | None, int] = {}

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._ctx = ctx
        self._cfg = ctx.config(MonitorConfig)
        if self._cfg.inner == "monitor":
            # A self-referencing inner is a configuration error, not a
            # recursion discovered mid-turn (the meter refuses it too).
            raise ConfigError("monitor: inner must name a different adapter")
        await _publish_status(ctx, self._cfg.enabled)

    def _inner(self) -> Model:
        assert self._ctx is not None
        return self._ctx.select(Model, self._cfg.inner)

    def _spec(self, spec: ModelSpec) -> ModelSpec:
        """The monitor's call: another role, another model if configured.

        The answer budget caps whichever output-cap key the merged parameters
        carry (``max_tokens``, ``max_completion_tokens`` or
        ``max_output_tokens``); with none, the Chat Completions default is
        used. A reasoning-configured call (``reasoning_effort``,
        ``reasoning`` or ``thinking``) keeps its parameters untouched: a
        chat-only cap can conflict with it.
        """
        params = {**spec.params, **self._cfg.params}
        if not any(key in params for key in ("reasoning_effort", "reasoning", "thinking")):
            key = next(
                (
                    key
                    for key in ("max_output_tokens", "max_completion_tokens", "max_tokens")
                    if key in params
                ),
                "max_tokens",
            )
            current = params.get(key)
            cap = self._cfg.max_tokens
            params[key] = min(current, cap) if isinstance(current, int) else cap
        return replace(
            spec,
            id=self._cfg.model or spec.id,
            url=self._cfg.url or spec.url,
            secret=self._cfg.secret_name or spec.secret,
            system=_MONITOR_ROLE,
            params=params,
        )

    def _emit(self, kind: EventKind, detail: Mapping[str, str]) -> None:
        if self._ctx is None:
            return
        with contextlib.suppress(Exception):
            self._ctx.emit(Event(kind=kind, detail=detail))

    async def _notice(self, *, level: str, text: str) -> None:
        """Report a monitor outcome as a generic notice, best effort."""
        if self._ctx is not None:
            await _publish_notice(self._ctx, level=level, text=text)

    def _set_reviews(self, turn: tracing.Trace | None, count: int) -> None:
        """Record one turn's review count, keeping the map bounded."""
        if count <= 0:
            self._reviews_by_turn.pop(turn, None)
            return
        self._reviews_by_turn.pop(turn, None)
        self._reviews_by_turn[turn] = count
        while len(self._reviews_by_turn) > _BUDGET_TURNS:
            self._reviews_by_turn.pop(next(iter(self._reviews_by_turn)))

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Any] | None = None,
        on_delta: Any = None,
    ) -> Message:
        turn = tracing.current()
        reviews = self._reviews_by_turn.get(turn, 0)
        # The reply under review may be discarded by the monitor, and one
        # caller sink must never hold two prompts' fragments: the call's
        # fragments are held here until the review decides. A reply that
        # commits replays them to the caller's sink in order; a discarded one
        # never reaches it, and the direction retry streams into the caller's
        # sink instead -- so the caller's coalescer only ever accumulates the
        # reply that lands, and its reasoning stamps the committed answer.
        held: list[Delta] = []

        def hold(delta: Delta) -> None:
            held.append(delta)

        reply = await self._inner().complete(
            messages, spec=spec, tools=tools, on_delta=hold
        )
        if reply.tool_calls:
            # Progress: the next give-up gets a fresh budget.
            self._set_reviews(turn, 0)
            self._release(on_delta, held)
            return reply
        if not tools:
            # The turn's closing round runs without tools: a direction there
            # could only reword the last text, never act on it.
            self._release(on_delta, held)
            return reply
        if (
            not self._cfg.enabled
            or reviews >= self._cfg.max_retries
            or not _is_give_up(reply)
        ):
            self._release(on_delta, held)
            return reply
        reviews += 1
        self._set_reviews(turn, reviews)
        try:
            answer = await complete_with_policy(
                self._inner(),
                [Message.human(_review_prompt(messages, reply, self._cfg.lookback))],
                spec=self._spec(spec),
                retries=_MONITOR_RETRIES,
                base_seconds=_MONITOR_BASE_SECONDS,
            )
            direction = _verdict(answer.text)
        except Exception:  # the monitor must never cost the agent its reply
            self._emit(
                EventKind.GUARD,
                {"action": "monitor", "reason": "failed", "attempt": str(reviews)},
            )
            await self._notice(level="warning", text="monitor review failed")
            self._release(on_delta, held)
            return reply
        if direction is None:
            self._emit(
                EventKind.GUARD,
                {"action": "monitor", "reason": "accepted", "attempt": str(reviews)},
            )
            self._release(on_delta, held)
            return reply
        if _TEMPLATE.search(direction):
            self._emit(
                EventKind.GUARD,
                {"action": "monitor", "reason": "failed", "attempt": str(reviews)},
            )
            await self._notice(
                level="warning", text="monitor discarded an invalid direction"
            )
            self._release(on_delta, held)
            return reply
        self._emit(
            EventKind.GUARD,
            {
                "action": "monitor",
                "reason": "continue",
                "direction": direction,
                "attempt": str(reviews),
            },
        )
        self._emit(
            EventKind.CORRECTION,
            {"text": direction, "reason": "monitor_direction"},
        )
        # The attempt boundary: the give-up reply is discarded and the retry
        # is a fresh stream, so the front resets its live block -- the
        # rejected text never merges into the committed reply. The held
        # give-up fragments are dropped with it.
        self._emit(
            EventKind.RETRY,
            {"reason": "monitor_direction", "attempt": str(reviews)},
        )
        await self._notice(level="info", text=f"monitor direction: {direction}")
        try:
            reply = await complete_with_policy(
                self._inner(),
                [
                    *messages,
                    reply,
                    Message.human(_DIRECTION_FRAME.format(direction=direction)),
                ],
                spec=spec,
                tools=tools,
                on_delta=on_delta,
                retries=_MONITOR_RETRIES,
                base_seconds=_MONITOR_BASE_SECONDS,
            )
        except Exception:
            # The retry failed: the original reply is the one that commits,
            # so its held fragments ride into the caller's sink.
            self._release(on_delta, held)
            return reply
        if reply.tool_calls:
            self._set_reviews(turn, 0)
        return reply

    @staticmethod
    def _release(sink: Any, held: Sequence[Delta]) -> None:
        """Hand the held fragments to the caller's sink, in arrival order."""
        if sink is None:
            return
        for delta in held:
            sink(delta)

