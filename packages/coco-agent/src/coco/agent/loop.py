"""The agent loop: one turn from the user's message to the assistant's reply."""

import contextlib
import json
import time
from collections.abc import Sequence

import msgspec
from dataclasses import dataclass
from typing import Any

import anyio

from coco.agent.capabilities import Gate, Loop
from coco.api import tracing
from coco.api.context import Context
from coco.api.models import Event, EventKind, Message, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import Delta, DeltaKind, Model, ModelSpec
from coco.api.tools import Tool

#: Subscriber payloads -- event details and gate previews -- are clipped to
#: this many characters; the model always sees the full text. A tool result
#: keeps more: the transcript is where a human checks what the tool actually
#: returned, while arguments and previews only need enough to identify the call.
_CLIP = 200
_RESULT_CLIP = 4000

#: Streaming fragments coalesce per kind before they reach the bus. A fragment
#: is emitted once the buffer holds this many characters...
_DELTA_FLUSH = 64
#: ...or once this much time has passed since that kind's previous emission.
#: Per kind, the two thresholds cap the stream at roughly ten events per
#: second -- far below the bus's per-turn delivery budget; adapters stream one
#: kind at a time, so alternation does not add throughput in practice. Each
#: kind's first fragment is exempt: it is always emitted at once, so a fast
#: first token followed by a stall still shows text.
_DELTA_INTERVAL = 0.1


def _clip(text: str, limit: int = _CLIP) -> str:
    """``text``, head-clipped for subscriber payloads when it runs long."""
    if len(text) <= limit:
        return text
    return text[:limit] + "…(clipped)"


class _DeltaSink:
    """Coalesces streamed fragments into reasoning and body events.

    A provider calls :meth:`feed` synchronously on the caller's task with each
    non-empty :class:`Delta`. Kinds buffer separately, and switching kinds
    flushes the pending buffer first, so event order follows the provider's
    order -- reasoning before body text when both stream. Each kind's first
    fragment is emitted at once; afterwards a buffer is emitted when it
    reaches ``_DELTA_FLUSH`` characters or ``_DELTA_INTERVAL`` seconds have
    passed since that kind's previous emission, so a burst of fragments
    becomes one event. The loop flushes the remainder when the model call
    returns. Reasoning becomes ``ASSISTANT_REASONING``, body text
    ``ASSISTANT_DELTA``; the authoritative reply travels separately in
    ``ASSISTANT_FINISHED``.
    """

    def __init__(self, ctx: Context) -> None:
        self._ctx = ctx
        self._kind: DeltaKind | None = None
        self._buffer = ""
        self._last_flush: dict[DeltaKind, float | None] = {
            DeltaKind.TEXT: None,
            DeltaKind.REASONING: None,
        }

    def feed(self, delta: Delta) -> None:
        """Accept one fragment; emit when a threshold is met."""
        if not delta.text:
            return
        # Equality, not identity: msgspec does not validate Struct
        # construction, so a Delta built with the bare string "reasoning" must
        # still compare equal to the enum member.
        if self._kind is not None and delta.kind != self._kind:
            self.flush()
        self._kind = delta.kind
        self._buffer += delta.text
        now = time.monotonic()
        last = self._last_flush[delta.kind]
        if last is None or len(self._buffer) >= _DELTA_FLUSH or now - last >= _DELTA_INTERVAL:
            self.flush(now)

    def flush(self, now: float | None = None) -> None:
        """Emit whatever is buffered; a no-op on an empty buffer."""
        if not self._buffer or self._kind is None:
            return
        kind = self._kind
        text, self._buffer = self._buffer, ""
        self._last_flush[kind] = time.monotonic() if now is None else now
        event = (
            EventKind.ASSISTANT_REASONING
            if kind == DeltaKind.REASONING
            else EventKind.ASSISTANT_DELTA
        )
        self._ctx.emit(Event(kind=event, detail={"text": text}))


@dataclass(frozen=True, slots=True)
class _Plan:
    """One approved call, staged by the resolution phase for the execution
    phase: the call itself for events and the ledger, the tool, the parsed
    arguments."""

    call: ToolCall
    tool: Tool
    arguments: dict[str, Any]


class _Batch:
    """One round's in-flight ledger state, shared between ``run_turn`` and the
    repair pass in its ``finally``. While a round runs, ``calls`` is the batch
    in call order and ``results`` holds every landed text keyed by call id --
    phase-1 refusals and executed results alike; once the round's ledger lands,
    both empty out, so the repair has nothing to recover. A plain dict is safe:
    trio tasks are single-threaded, so no result write overlaps the repair.
    """

    def __init__(self) -> None:
        self.calls: tuple[ToolCall, ...] = ()
        self.results: dict[str, str] = {}


class AgentLoop(Plugin, Loop):
    """Provides ``Loop`` as ``"simple"``: events, model calls, tool rounds.

    The turn is one causal chain: the trace pushed around the body makes every
    event -- and anything the provider emits -- join one flow. The loop does
    no I/O; reading the user and printing replies belong to the driver.

    The driver owns the model: every turn names the ``Model`` adapter to call
    and the resolved ``ModelSpec`` to hand it, so a session can switch
    adapters without being reassembled. The loop stores neither.

    Its ``agent-loop`` config section: ``max_rounds`` bounds the tool rounds
    of one turn (default 25), and ``permissions`` maps a tool name to
    ``"allow"``, ``"ask"`` or ``"deny"`` -- a tool with no entry behaves as
    ``"allow"`` when ``read_only``, as ``"ask"`` otherwise.
    """

    provides = ((Loop, "simple"),)

    def __init__(self) -> None:
        self._max_rounds = 25
        self._permissions: dict[str, str] = {}

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Loop, "simple", self)
        section = ctx.config()
        self._max_rounds = section.get("max_rounds", self._max_rounds)
        self._permissions = dict(section.get("permissions", {}))

    async def run_turn(
        self, ctx: Context, session: Session, *, model: Model, spec: ModelSpec
    ) -> None:
        """One turn: model calls and tool rounds until a plain reply.

        ``model`` is the adapter the driver selected; ``spec`` is the resolved
        call handed to it unchanged -- both are per-turn, never stored.

        The turn exits with a balanced ledger -- every assistant tool_calls
        segment has its tool replies -- so the next provider call never sees
        dangling tool_use. A round's tool messages land in call order even
        though approved calls execute concurrently. The round limit fills
        ``(round limit reached)``; an interrupted turn repairs the ledger with
        ``(turn interrupted)``, keeping whatever completed before the break.

        Every model call streams: its thinking arrives as
        ``ASSISTANT_REASONING`` events and its body text as
        ``ASSISTANT_DELTA`` events, coalesced per kind by the sink, and the
        call closes with one ``ASSISTANT_FINISHED`` carrying the authoritative
        ``reply.content``. A call that raises or is cancelled flushes what it
        streamed, emits the finish with an empty reply so the front can close
        its live block, and re-raises.
        """
        turn = sum(1 for m in session.messages if m.role == "user") + 1
        token = tracing.push(tracing.Trace(f"turn-{turn}", "agent.loop"))
        batch = _Batch()
        try:
            ctx.emit(Event(kind=EventKind.TURN_STARTED))
            rounds = 0
            while True:
                tools = self._toolset(ctx)
                sink = _DeltaSink(ctx)
                try:
                    reply = await model.complete(
                        list(session.messages), spec=spec, tools=tools, on_delta=sink.feed
                    )
                except BaseException:
                    # Best-effort: events the bus refuses must never replace
                    # the exception being unwound.
                    with contextlib.suppress(Exception):
                        sink.flush()
                    with contextlib.suppress(Exception):
                        ctx.emit(
                            Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""})
                        )
                    raise
                sink.flush()
                # The reply's clock: when it joined the conversation, so the
                # transcript can order by time later. Providers never send the
                # field; the loop owns the stamp.
                reply = msgspec.structs.replace(reply, timestamp=time.time())
                session.append(reply)
                ctx.emit(
                    Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": reply.content})
                )
                if not reply.tool_calls:
                    break
                if rounds >= self._max_rounds:
                    self._fill(session, "(round limit reached)")
                    break
                rounds += 1
                await self._run_batch(ctx, session, reply.tool_calls, tools, batch)
            reply_text = next(
                (m.content for m in reversed(session.messages) if m.role == "assistant"), ""
            )
            ctx.emit(Event(kind=EventKind.TURN_FINISHED, detail={"reply": reply_text}))
        finally:
            self._repair(session, batch)
            tracing.pop(token)

    def _toolset(self, ctx: Context) -> tuple[Tool, ...]:
        """The aggregated toolset for one model call, read fresh each round.

        Not cached: tool plugins may set up after the loop, and aggregation
        must see the final state. A pluggy call is cheap; flattening keeps the
        callers on plain tuples instead of one list per contributor.
        """
        caller = getattr(ctx.hook, "tools", None)
        if caller is None:
            return ()
        return tuple(t for ts in caller() for t in ts)

    async def _run_batch(
        self,
        ctx: Context,
        session: Session,
        calls: Sequence[ToolCall],
        tools: Sequence[Tool],
        batch: _Batch,
    ) -> None:
        """One tool round, in two phases: resolve every call in order -- policy,
        arguments, gate -- then run the approved ones together.

        Phase 1 is strictly serial, so approvals never overlap: each refusal
        lands in the batch ledger right away, each approval yields a plan.
        Phase 2 runs the plans as task-group children; every child emits its
        own started/finished events and lands its result keyed by call id, and
        the group closes only once every child has stopped. When it does, the
        batch lands in call order -- refusals and results interleaved by the
        call's position, whoever finished first -- and the batch state empties,
        so the turn's repair pass later finds nothing in flight.
        """
        batch.calls = tuple(calls)
        batch.results = {}
        plans: list[_Plan] = []
        for call in batch.calls:
            resolved = await self._resolve(ctx, call, tools)
            if isinstance(resolved, str):
                # A refusal is still an event the front must show: the call
                # happened, and the operator saw (or caused) its answer.
                ctx.emit(
                    Event(
                        kind=EventKind.TOOL_STARTED,
                        detail={"call": call.id, "tool": call.name, "args": _clip(call.arguments)},
                    )
                )
                ctx.emit(
                    Event(
                        kind=EventKind.TOOL_FINISHED,
                        detail={
                            "call": call.id,
                            "tool": call.name,
                            "result": _clip(resolved, _RESULT_CLIP),
                        },
                    )
                )
                batch.results[call.id] = resolved
            else:
                plans.append(resolved)
        if plans:
            async with anyio.create_task_group() as tg:
                for plan in plans:
                    tg.start_soon(self._run_one, ctx, plan, batch.results)
        for call in batch.calls:
            result = msgspec.structs.replace(
                Message.tool(call.id, batch.results[call.id]), timestamp=time.time()
            )
            session.append(result)
        batch.calls = ()
        batch.results = {}

    async def _run_one(self, ctx: Context, plan: _Plan, results: dict[str, str]) -> None:
        """One approved call as a task-group child: its events, its run, its
        result. The tool's exception becomes the result text, never an escape.
        After the run returns there is no further checkpoint, so cancellation
        cannot split the finish from the store: a TOOL_FINISHED always has its
        result in ``results``. Single-threaded trio tasks make the shared dict
        safe without locks."""
        call = plan.call
        ctx.emit(
            Event(
                kind=EventKind.TOOL_STARTED,
                detail={"call": call.id, "tool": call.name, "args": _clip(call.arguments)},
            )
        )
        try:
            answer = await plan.tool.run(plan.arguments)
        except Exception as exc:
            answer = f"(error: {exc})"
        result = str(answer)
        ctx.emit(
            Event(
                kind=EventKind.TOOL_FINISHED,
                detail={"call": call.id, "tool": call.name, "result": _clip(result, _RESULT_CLIP)},
            )
        )
        results[call.id] = result

    async def _resolve(self, ctx: Context, call: ToolCall, tools: Sequence[Tool]) -> str | _Plan:
        """One call through policy and gate, without running anything -- the
        serial phase of a batch. Every refusal -- unknown name, bad arguments,
        deny, ``ask`` with no gate, the operator's no -- comes back as the
        final result text; a call that passes returns the plan the execution
        phase runs. Gate asks happen here, strictly one call at a time."""
        tool = next((t for t in tools if t.name == call.name), None)
        if tool is None:
            return f"(unknown tool: {call.name})"
        try:
            arguments = json.loads(call.arguments)
        except ValueError as exc:
            return f"(invalid arguments: {exc})"
        if not isinstance(arguments, dict):
            return "(invalid arguments: the arguments must be a JSON object)"
        policy = self._permissions.get(call.name)
        if policy is None:
            policy = "allow" if tool.read_only else "ask"
        if policy == "deny":
            return f"(denied: {call.name})"
        if policy == "ask":
            gate = ctx.try_select(Gate)
            if gate is None:
                return f"(denied: {call.name} needs approval and no UI is attached)"
            if not await gate.ask(call.name, _clip(f"{call.name} {call.arguments}")):
                return "(denied by operator)"
        return _Plan(call=call, tool=tool, arguments=arguments)

    def _repair(self, session: Session, batch: _Batch) -> None:
        """The interrupted turn's ledger pass: land whatever the in-flight
        batch finished -- completed-but-unappended results, in call order --
        then fill the still-missing calls with the reason. A batch that was
        delivered emptied itself on the way out, so on the normal path this
        touches nothing but the fill's unanswered scan, which also finds
        nothing."""
        for call in batch.calls:
            if call.id in batch.results:
                session.append(
                    msgspec.structs.replace(
                        Message.tool(call.id, batch.results[call.id]), timestamp=time.time()
                    )
                )
        self._fill(session, "(turn interrupted)")

    def _fill(self, session: Session, reason: str) -> None:
        """Answer every still-unanswered tool call with ``reason``.

        Walking in order means an earlier round's unanswered calls fill first,
        keeping the ledger in conversation order.
        """
        answered = {m.tool_call_id for m in session.messages if m.role == "tool"}
        for message in list(session.messages):
            for call in message.tool_calls:
                if call.id not in answered:
                    session.append(
                        msgspec.structs.replace(
                            Message.tool(call.id, reason), timestamp=time.time()
                        )
                    )
                    answered.add(call.id)
