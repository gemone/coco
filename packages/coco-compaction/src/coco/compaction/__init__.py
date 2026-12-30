"""Compaction: the shipped session-context strategy.

The contract -- ``coco.api.hooks.SessionSpec.session_context`` -- is context
modification, not any one strategy: the drive offers the conversation's full
message list plus the session's model and resolved spec, and takes the first
non-``None`` answer as the replacement list. This plugin is one implementation
whose strategy is compaction: a model-written summary stands in for the old
turns, followed by the recent turns verbatim.

The hook is ``async``: it awaits the summarizing call directly, so the fold
streams -- fragments reach the bus as ``ASSISTANT_DELTA`` events while the
summary is being written -- and a failure raises instead of masquerading as a
decline. ``None`` is the answer only for a conversation too short to be worth
folding, a reply too empty to summarize, or an automatic fold ``auto`` turns
off.

Automatic folds are opt-in: ``auto`` (default false) enables the ``pressure``
and ``overflow`` triggers and publishes ``reserve_tokens`` through
``session_reserve`` so the loop knows when pressure begins. With a budget
handed in (pressure, or overflow with a known window) the fold is
budget-aware: when keeping ``keep_turns`` turns would still leave the summary
plus the tail over the budget, the fold drops additional turns until the
result fits. A repeated fold feeds the earlier ``[conversation summary]``
back in, so accumulated state survives.
"""

from __future__ import annotations

import contextlib
import time
from typing import Annotated, TYPE_CHECKING

import msgspec

from coco.api import tracing
from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import CONTEXT_OVERFLOW, ProviderError
from coco.api.hooks import (
    TRIGGER_MANUAL,
    TRIGGER_OVERFLOW,
    TRIGGER_PRESSURE,
    SessionSpec,
    hookimpl,
)
from coco.api.models import Event, EventKind, Message, Provenance, estimate_prompt_tokens
from coco.api.plugin import Plugin
from coco.api.provider import DeltaCoalescer, complete_with_policy

if TYPE_CHECKING:
    from coco.api.provider import Model, ModelSpec

#: The summary rides as a user-role message under this prefix, so the model
#: reading the folded context treats it as conversation input.
_SUMMARY_PREFIX = "[conversation summary]\n"

#: The one instruction sent with the old turns; the summary is a plain model
#: call, not a scripted one.
_INSTRUCTION = (
    "Summarize the conversation above so an agent can continue the work from "
    "this summary alone. Keep the task state, the key decisions, the file "
    "paths, and the open questions. Be concise; no greetings."
)

#: The fold is a semantic operation the user is waiting on, so a rate limit is
#: worth waiting out: two doubling waits, starting at two seconds.
_FOLD_RETRIES = 2
_FOLD_BASE_SECONDS = 2.0

#: On an overflow the refused prompt's estimate is the only evidence of the
#: provider's real limit: the summarizing prompt starts at a quarter of it so
#: the first chunk fits even when a declared window is optimistic.
_OVERFLOW_PROMPT_DIVISOR = 4

#: Context-overflow shrinks of the summarizing ceiling before giving up: a
#: provider limit below the first guess halves the ceiling and retries.
_FOLD_SHRINK_ATTEMPTS = 3


class CompactionConfig(Section, frozen=True):
    """The ``compaction`` section.

    ``keep_turns`` is the number of user turns kept verbatim after the
    summary (at least 0; default 2). A turn begins at a user message with
    human provenance and runs up to the next; registered context messages and
    earlier summaries are not turns. A conversation holding at most
    ``keep_turns`` turns is never folded by a manual ``/compact``, and ``0``
    folds the whole conversation, so the summary alone precedes the reply.

    ``auto`` (default false) enables automatic folding: the loop's pre-call
    ``pressure`` trigger and its ``overflow`` recovery both ask this strategy,
    and it declines them while ``auto`` is off; a manual ``/compact`` always
    folds. ``reserve_tokens`` (at least 0; default 8192) is the headroom kept
    free below the model's context window while ``auto`` is on: the loop
    triggers when the estimated prompt tokens cross
    ``context_window - reserve_tokens`` and passes that ceiling as the fold
    budget, so the summary plus the kept tail fit it.
    """

    keep_turns: Annotated[int, msgspec.Meta(ge=0)] = 2
    auto: bool = False
    reserve_tokens: Annotated[int, msgspec.Meta(ge=0)] = 8192


class Compaction(Plugin):
    """Provides the shipped compaction strategy for ``session_context``.

    Provides no capability: it contributes the ``session_context`` and
    ``session_reserve`` hook implementations and reads its options --
    ``keep_turns``, ``auto`` and ``reserve_tokens``.
    """

    config_spec = CompactionConfig

    def __init__(self) -> None:
        self._cfg = CompactionConfig()
        self._ctx: Context | None = None

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        section; the spec comes first or the core refuses the implementation."""
        self._ctx = ctx
        ctx.register_hookspecs(SessionSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(CompactionConfig)

    @hookimpl
    def session_reserve(self) -> int | None:
        """The headroom this strategy asks the loop to keep below the window.

        ``None`` while ``auto`` is off: automatic folding is disabled, so the
        loop gets no pressure threshold from this strategy (the hook declines
        pressure and overflow too). With ``auto`` on the configured
        ``reserve_tokens`` applies.
        """
        return self._cfg.reserve_tokens if self._cfg.auto else None

    @hookimpl
    async def session_context(
        self,
        messages: list[Message],
        model: Model,
        spec: ModelSpec,
        trigger: str,
        budget: int | None,
        anchor_from: int,
    ) -> list[Message] | None:
        """Fold old turns into one summary, budget-aware for automatic folds.

        A turn begins at a user message with human provenance and runs up to
        the next; registered context messages and earlier summaries are not
        turns. For the ``manual`` trigger (``/compact``) the fold keeps the
        last ``keep_turns`` turns verbatim, ignores ``budget``, and declines
        when the conversation holds at most ``keep_turns`` turns -- the
        behavior the hook has always had.

        The ``pressure`` and ``overflow`` triggers fold only while ``auto`` is
        on. With a ``budget`` -- the prompt-token ceiling the folded list must
        fit, the model's context window minus the reserve -- the fold is
        budget-aware: it starts by keeping up to the last ``keep_turns`` turns
        and, when the summary plus that tail still estimates over the budget,
        folds the whole conversation so only the summary remains. A
        ``pressure`` call whose conversation already estimates within the
        budget declines, using the session's ``usage_anchor_from`` boundary so
        pre-fold usage does not anchor the estimate; an ``overflow`` call
        always folds (the estimate was wrong or the provider's limit is lower
        than declared), still honoring a budget when one is given. Without a budget an ``overflow`` call
        folds the whole conversation when it holds at most ``keep_turns``
        turns; the other triggers apply the standard ``keep_turns`` fold.

        Each fold folds the old turns plus one instruction into one summary
        message: user role, ``[conversation summary]`` prefix, stamped with
        the fold time, carrying the fold's thinking in ``reasoning``. A fold
        after an earlier fold feeds the earlier summary in as conversation
        input, so accumulated state survives repeated folds. The trailing
        turns are the very same ``Message`` structs, verbatim; the caller
        excludes them from anchoring a prompt estimate because their usage
        describes the pre-fold prompt.

        The summarizing call is awaited directly -- the hook's own task, no
        worker thread -- with the coalescing sink as ``on_delta``: the summary
        streams to the bus while it is being written. The sink flushes when
        the call returns; each summarizing call ends with one empty-reply
        ``ASSISTANT_FINISHED`` however it lands -- decline, failure, success
        -- so the front closes its live block. A provider failure propagates:
        the caller reports it and the conversation stays as it was. ``None``
        is the answer when there is nothing to fold, the reply is too empty to
        summarize, or ``auto`` is off for an automatic trigger.
        """
        if trigger != TRIGGER_MANUAL and not self._cfg.auto:
            return None
        token = tracing.push(tracing.Trace("compact", "agent.compaction"))
        try:
            return await self._apply(
                messages, model, spec, trigger, budget, anchor_from
            )
        finally:
            tracing.pop(token)

    async def _apply(
        self,
        messages: list[Message],
        model: Model,
        spec: ModelSpec,
        trigger: str,
        budget: int | None,
        anchor_from: int,
    ) -> list[Message] | None:
        # Manual keeps its historical behavior: keep_turns only, no budget.
        limit = budget if trigger != TRIGGER_MANUAL else None
        if (
            trigger == TRIGGER_PRESSURE
            and limit is not None
            and estimate_prompt_tokens(messages, anchor_from=anchor_from) <= limit
        ):
            return None
        ceiling = self._summarize_ceiling(messages, trigger, limit)
        keep = self._cfg.keep_turns
        starts = [
            i
            for i, m in enumerate(messages)
            if m.role == "user" and m.provenance is Provenance.HUMAN
        ]
        if limit is None:
            if len(starts) <= keep:
                if trigger != TRIGGER_OVERFLOW:
                    return None
                # Without a budget an overflow fold only has the whole
                # conversation as its prefix.
                cut = len(messages)
            else:
                # keep_turns 0 means fold everything: every user turn is old.
                cut = starts[-keep] if keep else len(messages)
            return await self._fold(messages, cut, model, spec, ceiling)
        if not starts:
            return None
        # Budget-aware: the cut is settled before the model is called. When
        # the kept tail alone estimates at or over the budget, no summary can
        # make the standard cut fit, so fold the whole conversation in one
        # call; otherwise one call at the standard cut is all the fold pays
        # for (a second call over a larger input cannot improve the result).
        kept = min(keep, len(starts) - 1)
        if kept and estimate_prompt_tokens(
            messages[starts[-kept] :], anchored=False
        ) < limit:
            cut = starts[-kept]
        else:
            cut = len(messages)
        summary = await self._summarize(messages[:cut], model, spec, ceiling)
        if summary is None:
            return None
        return [summary, *messages[cut:]]

    def _summarize_ceiling(
        self,
        messages: list[Message],
        trigger: str,
        budget: int | None,
    ) -> int | None:
        """The estimated prompt ceiling for the summarizing call(s).

        A budget (pressure, or overflow with a declared window) bounds the
        summarizing prompt as the folded list must fit it. On overflow the
        refused prompt proves the provider's real limit is below its estimate,
        so the ceiling is also capped at a fraction of it: a declared window
        may be optimistic and cannot be trusted over the refusal. Manual has no
        ceiling, keeping its historical single call over the prefix.
        """
        if trigger == TRIGGER_MANUAL:
            return None
        if trigger != TRIGGER_OVERFLOW:
            return budget
        refused = estimate_prompt_tokens(messages, anchored=False)
        evidence = refused // _OVERFLOW_PROMPT_DIVISOR
        return evidence if budget is None else min(budget, evidence)

    async def _fold(
        self,
        messages: list[Message],
        cut: int,
        model: Model,
        spec: ModelSpec,
        ceiling: int | None,
    ) -> list[Message] | None:
        """The standard fold: summarize everything before ``cut``."""
        summary = await self._summarize(messages[:cut], model, spec, ceiling)
        if summary is None:
            return None
        return [summary, *messages[cut:]]

    async def _summarize(
        self,
        old: list[Message],
        model: Model,
        spec: ModelSpec,
        ceiling: int | None,
    ) -> Message | None:
        """Summarize ``old`` into one summary message within ``ceiling``.

        Without a ceiling, when the prompt fits it, or when the ceiling cannot
        hold even the instruction, one call over ``old`` runs. A larger prefix
        is packed into chunks whose prompt fits the ceiling and summarized into
        partial summaries folded together (map-reduce), so no summarizing
        prompt exceeds the ceiling while the content survives. A provider
        ``context_overflow`` on a chunk halves the ceiling and retries the
        chunked fold, bounded.
        """
        instruction = Message(
            role="user", content=_INSTRUCTION, provenance=Provenance.AGENT
        )
        instruction_tokens = estimate_prompt_tokens([instruction], anchored=False)
        if (
            ceiling is None
            or ceiling < instruction_tokens
            or estimate_prompt_tokens([*old, instruction], anchored=False) <= ceiling
        ):
            return await self._summarize_call(old, model, spec)
        cap = ceiling
        attempts = _FOLD_SHRINK_ATTEMPTS
        while True:
            chunks = _chunk_messages(old, cap, instruction)
            if len(chunks) == 1:
                return await self._summarize_call(old, model, spec)
            try:
                return await self._summarize_chunks(chunks, model, spec, cap, instruction)
            except ProviderError as exc:
                if exc.reason != CONTEXT_OVERFLOW or attempts <= 0:
                    raise
                attempts -= 1
                cap //= 2
                if cap < instruction_tokens:
                    raise

    async def _summarize_chunks(
        self,
        chunks: list[list[Message]],
        model: Model,
        spec: ModelSpec,
        ceiling: int,
        instruction: Message,
    ) -> Message | None:
        """Map-reduce the chunk prompts into one summary message."""
        partials: list[Message] = []
        for chunk in chunks:
            partial = await self._summarize_call(chunk, model, spec)
            if partial is None:
                return None
            partials.append(partial)
        while len(partials) > 1:
            groups = _chunk_messages(partials, ceiling, instruction)
            if len(groups) >= len(partials):
                # Partial summaries alone exceed the ceiling: merge pairwise
                # so the fold still converges to one summary.
                groups = [partials[i : i + 2] for i in range(0, len(partials), 2)]
            folded: list[Message] = []
            for group in groups:
                partial = await self._summarize_call(group, model, spec)
                if partial is None:
                    return None
                folded.append(partial)
            partials = folded
        return partials[0]

    async def _summarize_call(
        self,
        old: list[Message],
        model: Model,
        spec: ModelSpec,
    ) -> Message | None:
        """One summarizing model call over ``old``; ``None`` on an empty reply.

        ``old`` is the conversation to summarize, the earlier summary included
        when one is present. The instruction rides as the trailing user
        message. The call streams through the bus and closes with one
        empty-reply ``ASSISTANT_FINISHED``; a provider failure propagates.
        """
        prompt = [
            *old,
            Message(role="user", content=_INSTRUCTION, provenance=Provenance.AGENT),
        ]
        ctx = self._ctx
        assert ctx is not None, "the fold runs after setup held the context"
        sink = DeltaCoalescer(ctx)

        def announce(waits: int) -> None:
            # Best-effort like the failure path: an event the bus refuses
            # must never replace the call's own outcome.
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.RETRY,
                        detail={"reason": "rate_limited", "attempt": str(waits)},
                    )
                )

        try:
            reply = await complete_with_policy(
                model,
                prompt,
                spec=spec,
                on_delta=sink.feed,
                retries=_FOLD_RETRIES,
                base_seconds=_FOLD_BASE_SECONDS,
                # A rate-limited attempt's streamed reasoning must not ride
                # into the retry's committed summary: reset before every
                # attempt so the sink holds only the answering call's thinking.
                on_attempt=sink.reset,
                on_wait=announce,
            )
        except BaseException:
            # Best-effort: events the bus refuses must never replace
            # the exception being unwound.
            with contextlib.suppress(Exception):
                sink.flush()
            with contextlib.suppress(Exception):
                ctx.emit(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}))
            raise
        sink.flush()
        # The fold is over however it lands: the front's live block closes
        # even when the answer declines.
        ctx.emit(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}))
        if not reply.text.strip():
            return None
        return Message(
            role="user",
            content=_SUMMARY_PREFIX + reply.text,
            provenance=Provenance.AGENT,
            reasoning=sink.reasoning or None,
            timestamp=time.time(),
        )


def _chunk_messages(
    messages: list[Message], ceiling: int, instruction: Message
) -> list[list[Message]]:
    """Pack consecutive messages into chunks whose prompt estimates fit
    ``ceiling``; a single message over the ceiling forms its own chunk."""
    chunks: list[list[Message]] = []
    current: list[Message] = []
    for message in messages:
        candidate = [*current, message]
        if current and (
            estimate_prompt_tokens([*candidate, instruction], anchored=False) > ceiling
        ):
            chunks.append(current)
            current = [message]
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks
