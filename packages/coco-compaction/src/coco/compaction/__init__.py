"""Compaction: the shipped session-context strategy.

The contract -- ``coco.api.hooks.SessionSpec.session_context`` -- is context
modification, not any one strategy: the drive offers the conversation's full
message list plus the session's model and resolved spec, and takes the first
non-``None`` answer as the replacement list. This plugin is one implementation
whose strategy is compaction: a model-written summary stands in for the old
turns, followed by the recent turns verbatim.

Everything that can fail declines: the hook returns ``None``, and the
conversation continues unmodified. ``None`` is also the answer for a
conversation too short to be worth folding.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING

import anyio

from coco.api.context import Context
from coco.api.hooks import SessionSpec, hookimpl
from coco.api.models import Message, Provenance
from coco.api.plugin import Plugin

if TYPE_CHECKING:
    from coco.api.provider import Model, ModelSpec

#: User turns kept verbatim after the summary, when the config section says
#: nothing. One turn is every message from one user message up to the next.
_DEFAULT_KEEP_TURNS = 2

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

#: The summarizing call is a worker of its own; name it for diagnostics.
_THREAD_NAME = "coco-compaction"


class Compaction(Plugin):
    """Provides the shipped compaction strategy for ``session_context``.

    Provides no capability: it contributes one ``@hookimpl`` and reads its one
    option, ``keep_turns`` -- the user turns kept verbatim after the summary.
    Junk (non-numeric, negative) falls back to the default, like ``keep`` in
    the session store: a misconfigured fold must not block the assembly.
    """

    def __init__(self) -> None:
        self._keep_turns = _DEFAULT_KEEP_TURNS

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        one option; the spec comes first or the core refuses the implementation."""
        ctx.register_hookspecs(SessionSpec)
        ctx.register_hooks(self)
        section = ctx.config()
        try:
            keep = int(section.get("keep_turns", _DEFAULT_KEEP_TURNS))
        except (TypeError, ValueError):
            keep = _DEFAULT_KEEP_TURNS
        self._keep_turns = keep if keep >= 0 else _DEFAULT_KEEP_TURNS

    @hookimpl
    def session_context(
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
        with the fold time. The summary rides as user role so the provider and
        the loop treat it as conversation input; provenance ``AGENT`` says an
        agent authored it, not the human whose name it speaks with -- an audit
        reading the transcript can tell the two apart. The trailing turns are
        the very same ``Message`` structs, verbatim.

        The hook is synchronous by contract and the model is asynchronous by
        contract. The summarizing call runs on its own worker thread under
        ``anyio.run`` and the join blocks the caller for the length of one
        summarization: acceptable for a manual ``/compact``, which is the only
        caller.

        Any failure -- a provider error, an empty reply -- declines: ``None``,
        leaving the context as it was.
        """
        try:
            starts = [i for i, m in enumerate(messages) if m.role == "user"]
            if len(starts) <= self._keep_turns:
                return None
            # keep_turns 0 means fold everything: every user turn is old.
            cut = starts[-self._keep_turns] if self._keep_turns else len(messages)
            prompt = [
                *messages[:cut],
                Message(role="user", content=_INSTRUCTION, provenance=Provenance.AGENT),
            ]
            reply = self._summarize(prompt, model, spec)
            if not reply.content.strip():
                return None
            summary = Message(
                role="user",
                content=_SUMMARY_PREFIX + reply.content,
                provenance=Provenance.AGENT,
                timestamp=time.time(),
            )
            return [summary, *messages[cut:]]
        except Exception:
            return None

    def _summarize(self, prompt: list[Message], model: Model, spec: ModelSpec) -> Message:
        """One model call, completed from the synchronous hook thread.

        The worker thread gets a fresh event loop via ``anyio.run`` -- the
        caller's loop, suspended mid-callback, is never re-entered -- and the
        executor's ``with`` is the blocking join. A ``Future.result()`` re-raises
        whatever the call raised, so the caller sees a provider failure as an
        exception and declines on it.
        """
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix=_THREAD_NAME) as pool:
            return pool.submit(
                anyio.run, partial(model.complete, prompt, spec=spec), backend="trio"
            ).result()
