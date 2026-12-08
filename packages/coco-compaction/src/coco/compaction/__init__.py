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
folding, or a reply too empty to summarize.
"""

from __future__ import annotations

import contextlib
import time
from typing import Annotated, TYPE_CHECKING

import msgspec

from coco.api import tracing
from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import SessionSpec, hookimpl
from coco.api.models import Event, EventKind, Message, Provenance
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


class CompactionConfig(Section, frozen=True):
    """The ``compaction`` section.

    ``keep_turns`` is the number of user turns kept verbatim after the
    summary (at least 0; default 2). A turn is every message from one user
    message up to the next; a conversation holding at most ``keep_turns``
    turns is never folded, and ``0`` folds the whole conversation, so the
    summary alone precedes the reply.
    """

    keep_turns: Annotated[int, msgspec.Meta(ge=0)] = 2


class Compaction(Plugin):
    """Provides the shipped compaction strategy for ``session_context``.

    Provides no capability: it contributes one ``@hookimpl`` and reads its one
    option, ``keep_turns`` -- the user turns kept verbatim after the summary.
    """

    config_spec = CompactionConfig

    def __init__(self) -> None:
        self._cfg = CompactionConfig()
        self._ctx: Context | None = None

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        one option; the spec comes first or the core refuses the implementation."""
        self._ctx = ctx
        ctx.register_hookspecs(SessionSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(CompactionConfig)

    @hookimpl
    async def session_context(
        self,
        messages: list[Message],
        model: Model,
        spec: ModelSpec,
    ) -> list[Message] | None:
        """Fold all but the last ``keep_turns`` user turns into one summary.

        A turn is every message from one user message up to the next. When the
        conversation holds at most ``keep_turns`` turns there is nothing to
        fold and the hook declines. Otherwise the old turns plus one
        instruction go to the model exactly once, and the answer becomes the
        summary message: user role, ``[conversation summary]`` prefix, stamped
        with the fold time, carrying the fold's thinking in ``reasoning`` --
        the sink's full accumulation, exactly as the loop stamps a turn's
        reply. The summary rides as user role so the provider and
        the loop treat it as conversation input; provenance ``AGENT`` says an
        agent authored it, not the human whose name it speaks with -- an audit
        reading the transcript can tell the two apart. The trailing turns are
        the very same ``Message`` structs, verbatim.

        The call is awaited directly -- the hook's own task, no worker thread
        -- with the coalescing sink as ``on_delta``: the summary streams to
        the bus while it is being written. The sink flushes when the call
        returns; the fold ends with one empty-reply ``ASSISTANT_FINISHED``
        however it lands -- decline, failure, success -- so the front closes
        its live block. A provider failure propagates: the caller reports it
        and the conversation stays as it was. ``None`` is the answer only when
        there is nothing to fold or the reply is too empty to summarize.
        """
        # One causal chain for the fold's events: the bus keys delivery tasks
        # by trace, so without a shared chain the streamed deltas and the
        # closing finish race to the front.
        token = tracing.push(tracing.Trace("compact", "agent.compaction"))
        try:
            keep = self._cfg.keep_turns
            starts = [i for i, m in enumerate(messages) if m.role == "user"]
            if len(starts) <= keep:
                return None
            # keep_turns 0 means fold everything: every user turn is old.
            cut = starts[-keep] if keep else len(messages)
            prompt = [
                *messages[:cut],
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
            summary = Message(
                role="user",
                content=_SUMMARY_PREFIX + reply.text,
                provenance=Provenance.AGENT,
                reasoning=sink.reasoning or None,
                timestamp=time.time(),
            )
            return [summary, *messages[cut:]]
        finally:
            tracing.pop(token)
