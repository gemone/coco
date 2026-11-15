"""The agent loop: one turn from the user's message to the assistant's reply."""

import contextlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import msgspec
from dataclasses import dataclass
from typing import Any

import anyio

from coco.agent.capabilities import Gate, Loop
from coco.api import tracing
from coco.api.context import Context
from coco.api.errors import RATE_LIMITED, ProviderError
from coco.api.hooks import ToolVerdict
from coco.api.models import Event, EventKind, Message, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import DeltaCoalescer, Model, ModelSpec
from coco.api.tools import Tool

#: Subscriber payloads -- event details and gate previews -- are clipped to
#: this many characters; the model always sees the full text. A tool result
#: keeps more: the transcript is where a human checks what the tool actually
#: returned, while arguments and previews only need enough to identify the call.
_CLIP = 200
_RESULT_CLIP = 4000

#: The round-budget capilogue: when the budget is spent and the reply still
#: carries tool calls, the hanging calls get their limit marker and the model
#: gets one last call with no tools, asked to land the turn in plain text.
_CAPILOGUE_PROMPT = (
    "Round budget exhausted. Do not call tools; reply now with the final "
    "answer, or a one-line statement of what is unfinished."
)

#: The truncated-reply nudge: a reply that came back empty with
#: ``finish_reason="length"`` produced nothing usable, so the model gets one
#: corrective turn to call a tool or answer in one line.
_TRUNCATED_NUDGE = (
    "Your reply was cut off mid-generation. Continue: call a tool, or give "
    "the final answer in one short line."
)


def _clip(text: str, limit: int = _CLIP) -> str:
    """``text``, head-clipped for subscriber payloads when it runs long."""
    if len(text) <= limit:
        return text
    return text[:limit] + "…(clipped)"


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
    of one turn (default 40), and ``permissions`` maps a tool name to
    ``"allow"``, ``"ask"`` or ``"deny"`` -- a tool with no entry behaves as
    ``"allow"`` when ``read_only``, as ``"ask"`` otherwise. When a
    ``review_tool`` implementation is assembled, every non-read-only call is
    reviewed before the gate: an ``allow`` verdict is the approval, so the
    operator prompt is skipped; a ``deny`` verdict becomes the call's result
    text; an ``ask`` verdict re-consults the operator with the reviewer's
    reason, whatever the policy -- no gate attached, the call refuses; no
    verdict at all (no reviewer, a declining one) falls through to the normal
    gate, and a failed review reports and falls through the same way --
    review is fail-open, it never approves for the operator.
    """

    provides = ((Loop, "simple"),)

    def __init__(self) -> None:
        self._max_rounds = 40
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
        call handed to it -- both are per-turn, never stored. The provider
        sees the spec carrying the turn's system prompt, joined from the
        ``system_context`` contributors; the driver's spec is left untouched
        when they contribute nothing.

        The turn exits with a balanced ledger -- every assistant tool_calls
        segment has its tool replies -- so the next provider call never sees
        dangling tool_use. A round's tool messages land in call order even
        though approved calls execute concurrently. The round limit answers
        the hanging calls with ``(round limit reached)`` and then runs one
        capilogue round -- a corrective prompt and a final tool-less call
        whose reply is the turn's; an interrupted turn repairs the ledger with
        ``(turn interrupted)``, keeping whatever completed before the break.
        However the turn leaves -- plain reply, capilogue, failure, cancel --
        it closes with ``TURN_FINISHED``, so the front's ribbon never keeps a
        clock running for a turn that is already over.

        The ledger is the committed conversation; the events are the full
        audit. The loop's scaffolding runs as transactions: the truncated-empty
        retry and the capilogue stage their corrective prompt as a
        call-time-only message (``base = session.fork()`` supplies the
        committed history), so the prompt never lands, and a reply the ledger
        must not keep -- the truncated one, an empty capilogue -- is discarded.
        The trace keeps the scaffolding as ``CORRECTION``/``RETRY``/
        ``ROLLBACK`` events, so what a front shows and what the transcript
        keeps are two views of one turn.

        Every model call streams: its thinking arrives as
        ``ASSISTANT_REASONING`` events and its body text as
        ``ASSISTANT_DELTA`` events, coalesced per kind by the sink, and the
        call closes with one ``ASSISTANT_FINISHED`` carrying the authoritative
        ``reply.text``. The reply that lands carries the call's thinking in
        ``reply.reasoning`` -- the sink's full accumulation, ``None`` when none
        streamed -- so the transcript keeps what the model thought. A call that
        raises or is cancelled flushes what it streamed, emits the finish with
        an empty reply so the front can close its live block, and re-raises.
        """
        turn = sum(1 for m in session.messages if m.role == "user") + 1
        token = tracing.push(tracing.Trace(f"turn-{turn}", "agent.loop"))
        batch = _Batch()
        finished = False
        try:
            # The system prompt is the turn's, like the spec it rides on:
            # rebuilt from the contributors now, so a file edited between
            # turns is seen. Inside the try: a contributor that raises must
            # still pop the trace.
            spec = self._system(ctx, session, spec)
            ctx.emit(Event(kind=EventKind.TURN_STARTED))
            rounds = 0
            # The turn's one truncated-empty retry; the capilogue reply's text
            # once the round budget is spent.
            resumed = False
            capilogue = ""
            while True:
                tools = self._toolset(ctx)
                sink = DeltaCoalescer(ctx)
                try:
                    reply = await model.complete(
                        list(session.messages), spec=spec, tools=tools, on_delta=sink.feed
                    )
                    sink.flush()
                    # The truncated-empty guard: a reply that came back empty
                    # with finish_reason "length" produced nothing usable --
                    # neither a body to show nor a call to run. A transaction:
                    # the corrective prompt is a call-time-only message and
                    # the truncated reply never lands, so the ledger keeps
                    # only the retry's reply (or, when that is cut off too,
                    # its explicit failure marker). One retry per turn, with
                    # the toolset as usual; a tool call, or a None/"stop"
                    # finish, never retries.
                    if (
                        not reply.text
                        and not reply.tool_calls
                        and reply.finish_reason == "length"
                        and not resumed
                    ):
                        resumed = True
                        base = session.fork()
                        correction = Message.human(_TRUNCATED_NUDGE)
                        ctx.emit(
                            Event(
                                kind=EventKind.CORRECTION,
                                detail={"text": _TRUNCATED_NUDGE, "reason": "truncated_empty"},
                            )
                        )
                        ctx.emit(
                            Event(
                                kind=EventKind.RETRY,
                                detail={"reason": "truncated_empty", "attempt": "1"},
                            )
                        )
                        reply = await model.complete(
                            [*base.messages, correction],
                            spec=spec,
                            tools=tools,
                            on_delta=sink.feed,
                        )
                        sink.flush()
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
                # The reply's clock: when it joined the conversation, so the
                # transcript can order by time later. Providers never send the
                # field; the loop owns the stamp. The call's thinking rides on
                # the same stamp: the coalescer holds every reasoning fragment
                # whole, so the reply lands carrying it for the transcript.
                reply = msgspec.structs.replace(
                    reply, reasoning=sink.reasoning or None, timestamp=time.time()
                )
                session.append(reply)
                ctx.emit(
                    Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": reply.text})
                )
                if not reply.tool_calls:
                    break
                if rounds >= self._max_rounds:
                    # The budget is spent on a reply that still wants tools.
                    # The hanging calls get their marker first -- the ledger
                    # stays balanced and wire-shaped, tool replies directly
                    # after their calls -- then one capilogue round with no
                    # tools lands the turn; an empty capilogue reply falls
                    # back to the marker as the turn's reply, so the drop is
                    # explicit, never silent empty narration.
                    self._fill(session, "(round limit reached)")
                    base = session.fork()
                    capilogue = await self._capilogue(ctx, session, model, spec, base=base)
                    if not capilogue:
                        capilogue = "(round limit reached)"
                    break
                rounds += 1
                await self._run_batch(ctx, session, reply.tool_calls, tools, batch, model, spec)
            reply_text = capilogue or next(
                (m.text for m in reversed(session.messages) if m.role == "assistant"), ""
            )
            ctx.emit(Event(kind=EventKind.TURN_FINISHED, detail={"reply": reply_text}))
            finished = True
        except ProviderError as exc:
            # A provider failure aborts the turn: there is no retry and no
            # corrective call. The failure keeps its own ERROR line with the
            # provider's full message -- a console line may clip it -- and the
            # turn closes with its category, so a failed turn is never
            # mistaken for a normal empty reply. ``finished`` suppresses the
            # generic close in the finally. ``QuotaExceeded`` needs nothing
            # more: it is the abort, never a retry.
            category = exc.reason or "provider"
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.ERROR,
                        detail={
                            "category": category,
                            "text": str(exc),
                            **({"status": str(exc.status)} if exc.status else {}),
                        },
                    )
                )
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.TURN_FINISHED,
                        detail={"reply": "", "error": category},
                    )
                )
            finished = True
            raise
        finally:
            self._repair(session, batch)
            if not finished:
                # Best-effort like the failure path above: the front must
                # leave its live state even when the turn was cancelled, and a
                # bus that refuses the event must not mask the unwinding
                # exception.
                with contextlib.suppress(Exception):
                    ctx.emit(Event(kind=EventKind.TURN_FINISHED, detail={"reply": ""}))
            tracing.pop(token)

    async def _capilogue(
        self, ctx: Context, session: Session, model: Model, spec: ModelSpec, *, base: Session
    ) -> str:
        """The round budget's capilogue round: one last call with no tools.

        A transaction, like the truncated-empty retry: ``base`` is the ledger
        before the round, the corrective prompt is call-time-only, and only a
        non-empty reply is committed. The budget was spent on a reply that
        still carries tool calls, and the hanging calls already carry
        ``(round limit reached)`` -- the caller filled them first, so the
        ledger stays balanced and wire-shaped. A reply with no text is
        discarded (``ROLLBACK``) and the caller falls back to the limit marker,
        so the turn never ends in silent empty narration. A call that raises
        or is cancelled flushes what it streamed, emits the finish with an
        empty reply, and re-raises, like the loop's own calls.
        """
        correction = Message.human(_CAPILOGUE_PROMPT)
        ctx.emit(
            Event(
                kind=EventKind.CORRECTION,
                detail={"text": _CAPILOGUE_PROMPT, "reason": "round_limit"},
            )
        )
        sink = DeltaCoalescer(ctx)
        try:
            reply = await model.complete(
                [*base.messages, correction], spec=spec, tools=(), on_delta=sink.feed
            )
        except BaseException:
            with contextlib.suppress(Exception):
                sink.flush()
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""})
                )
            raise
        sink.flush()
        reply = msgspec.structs.replace(
            reply, reasoning=sink.reasoning or None, timestamp=time.time()
        )
        ctx.emit(
            Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": reply.text})
        )
        if not reply.text:
            ctx.emit(Event(kind=EventKind.ROLLBACK, detail={"reason": "empty_capilogue"}))
            return ""
        session.append(reply)
        return reply.text

    def _system(self, ctx: Context, session: Session, spec: ModelSpec) -> ModelSpec:
        """The turn's spec, carrying the joined system prompt.

        Every ``system_context`` implementation contributes one fragment; the
        non-``None`` fragments join with a blank line, in the order pluggy
        delivers them. The spec is frozen, so a contributing turn gets a copy
        and a turn with no contributors keeps the driver's spec untouched --
        the loop stores neither, exactly as it stores no other per-turn state.
        The working directory is the turn's root: the process runs in the
        directory the driver was launched from.
        """
        caller = getattr(ctx.hook, "system_context", None)
        if caller is None:
            return spec
        fragments = [fragment for fragment in caller(root=Path.cwd(), session=session) if fragment]
        if not fragments:
            return spec
        return msgspec.structs.replace(spec, system="\n\n".join(fragments))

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
        model: Model,
        spec: ModelSpec,
    ) -> None:
        """One tool round, in two phases: resolve every call in order -- policy,
        arguments, gate, review -- then run the approved ones together.

        Phase 1 is strictly serial, so approvals and reviews never overlap:
        each refusal lands in the batch ledger right away, each approval yields
        a plan. Phase 2 runs the plans as task-group children; every child
        emits its own started/finished events and lands its result keyed by
        call id, and the group closes only once every child has stopped. When
        it does, the batch lands in call order -- refusals and results
        interleaved by the call's position, whoever finished first -- and the
        batch state empties, so the turn's repair pass later finds nothing in
        flight.
        """
        batch.calls = tuple(calls)
        batch.results = {}
        plans: list[_Plan] = []
        for call in batch.calls:
            resolved = await self._resolve(ctx, call, tools, model, spec)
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

    async def _resolve(
        self, ctx: Context, call: ToolCall, tools: Sequence[Tool], model: Model, spec: ModelSpec
    ) -> str | _Plan:
        """One call through policy, review and gate, without running anything
        -- the serial phase of a batch. Every refusal -- unknown name, bad
        arguments, policy deny, ``ask`` with no gate, the operator's no, a
        ``deny`` review, an ``ask`` review refused or escalated with no gate
        -- comes back as the final result text. A reviewer's pass is the
        approval: it short-circuits the gate, so an ``ask``-policy call runs
        with no operator prompt. Anything short of a pass -- no reviewer, a
        failing one -- falls through to the gate. A call that passes
        everything returns the plan the execution phase runs. Reviews and
        gate asks happen here, strictly one call at a time."""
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
        # Review comes before the gate: a reviewer that clears the call is the
        # approval, so no operator prompt follows. Anything short of a clear
        # -- no verdict, an unavailable reviewer -- falls back to the normal
        # approval path below; only the reviewer's own ask consults the gate
        # itself, carrying its reason.
        if not tool.read_only:
            cleared = await self._review(ctx, call, tool, arguments, model, spec)
            if isinstance(cleared, str):
                return cleared
            if cleared:
                return _Plan(call=call, tool=tool, arguments=arguments)
        if policy == "ask":
            gate = ctx.try_select(Gate)
            if gate is None:
                denial = f"(denied: {call.name} needs approval and no UI is attached)"
                self._report_review(ctx, call, denial)
                return denial
            question = _clip(f"{call.name} {call.arguments}")
            self._report_review(ctx, call, f"approval required: {question}")
            if not await gate.ask(call.name, question):
                self._report_review(ctx, call, "(denied by operator)")
                return "(denied by operator)"
        return _Plan(call=call, tool=tool, arguments=arguments)

    def _report_review(self, ctx: Context, call: ToolCall, text: str) -> None:
        """One REVIEW line about a call, clipped like every subscriber payload.

        The gate path has one too: a consultation carries its reason and a
        refusal its denial text, so the trace shows why a call paused and why
        it was refused. Best-effort -- a poisoned bus must not turn a report
        into the exception that replaces the decision it describes.
        """
        with contextlib.suppress(Exception):
            ctx.emit(
                Event(kind=EventKind.REVIEW, detail={"call": call.id, "text": _clip(text)})
            )

    async def _review(
        self,
        ctx: Context,
        call: ToolCall,
        tool: Tool,
        arguments: dict[str, Any],
        model: Model,
        spec: ModelSpec,
    ) -> str | bool | None:
        """One call through the review extension point, before the gate --
        fail-open by contract.

        No plugin registered the ``review_tool`` hookspec: nothing is reviewed
        and this answers ``None`` -- the normal approval path decides.
        Otherwise the coroutines pluggy delivers are awaited one by one, in
        delivery order, and the first non-``None`` verdict wins: ``deny`` is
        the denial text that becomes the call's result; ``ask`` re-consults
        the operator through the gate, whatever the call's original approval
        path -- the reviewer's reason rides the question, a yes answers
        ``True`` (the gate was consulted, nothing re-asks), a no or a no-UI
        escalation refuses the call; ``allow`` -- or anything else -- answers
        ``True`` and leaves one ``REVIEW`` line, the pass's only visible
        trace, since a judged call and an unreviewed one would otherwise look
        alike. ``None`` declines silently, no event. A failure -- a provider
        error, an unparsable verdict -- emits one ``REVIEW`` report naming the
        call and answers ``None``: a broken reviewer reports and gets out of
        the way, it never stops the agent and never approves for it.
        """
        caller = getattr(ctx.hook, "review_tool", None)
        if caller is None:
            return None
        # One coroutine per implementation, in pluggy's delivery order; the
        # while pops off what it awaits, so the finally closes whatever a
        # failure leaves behind -- a coroutine nobody awaits warns on
        # collection. Cancellation at the await is the turn watcher's, and the
        # finally runs on its way out too.
        answers = list(caller(call=call, tool=tool, arguments=arguments, model=model, spec=spec))
        verdict: ToolVerdict | None = None
        try:
            while answers:
                verdict = await answers.pop(0)
                if verdict is not None:
                    break
        except Exception as exc:
            # Best-effort: on an already-fatal bus the emit itself raises, and
            # the report must never replace the proceed the contract ends in.
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.REVIEW,
                        detail={"call": call.id, "text": _clip(f"(auto-review unavailable: {exc})")},
                    )
                )
            return None
        finally:
            for leftover in answers:
                leftover.close()
        if verdict is None:
            return None
        if verdict.verdict == "deny":
            return f"(auto-review denied: {verdict.reason or 'no reason given'})"
        if verdict.verdict == "ask":
            # The reviewer is suspicious but not certain: a human decides.
            # Whatever approval path brought the call here, the gate asks
            # again -- and an escalation with no UI must not silently pass.
            gate = ctx.try_select(Gate)
            if gate is None:
                denial = f"(auto-review escalated: {tool.name} needs approval and no UI is attached)"
                self._report_review(ctx, call, denial)
                return denial
            question = _clip(
                f"{tool.name} {call.arguments} — auto-review: "
                f"{verdict.reason or 'reviewer wants a human confirm'}"
            )
            # The gate path leaves a trail too: the consultation carries the
            # reviewer's reason, and a refusal lands its own line.
            self._report_review(
                ctx,
                call,
                f"approval required: {verdict.reason or 'reviewer wants a human confirm'}",
            )
            if not await gate.ask(tool.name, question):
                self._report_review(ctx, call, "(denied by operator)")
                return "(denied by operator)"
            # The gate was consulted here; the caller must not ask again.
            return True
        # A pass is the approval: the call runs without the operator prompt.
        # One REVIEW line records it -- the pass leaves no other trace, so
        # without it a judged call and an unreviewed one would look alike.
        with contextlib.suppress(Exception):
            ctx.emit(
                Event(
                    kind=EventKind.REVIEW,
                    detail={
                        "call": call.id,
                        "text": _clip(
                            f"auto-review allowed {tool.name}"
                            + (f" — {verdict.reason}" if verdict.reason else "")
                        ),
                    },
                )
            )
        return True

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
