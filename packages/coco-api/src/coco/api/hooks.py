"""Extension-point markers.

A capability is "exactly one, pick which"; an extension point is "many
contributors, layered". Keeping the two apart is what lets ``select`` stay
validatable: capabilities are declared, extension points are accumulated.

The core ships the mechanism and no hooks. A layer that wants an extension point
declares a class of ``@hookspec`` methods and registers it through
``ctx.register_hookspecs``; contributors then register objects of ``@hookimpl``
methods through ``ctx.register_hooks``.

Every hook is synchronous. pluggy calls implementations and gathers results on
the synchronous path; a hookimpl returning an awaitable would hand the caller a
pile of coroutines. Discovery that must await finishes in ``setup`` and is
cached, leaving the hook to read that cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pluggy

if TYPE_CHECKING:
    from coco.api.models import Message
    from coco.api.provider import Model, ModelSpec

#: The pluggy project name. The markers and the plugin manager must agree on
#: this string or nothing is ever recognised as a hook implementation.
PLUGGY_PROJECT = "coco"

hookspec = pluggy.HookspecMarker(PLUGGY_PROJECT)
hookimpl = pluggy.HookimplMarker(PLUGGY_PROJECT)


class SessionSpec:
    """Extension point: modify a session's context.

    The contract is context modification, not any one strategy: the drive
    offers the conversation's full message list plus the model and resolved
    spec of the session's current selection, and takes the first non-None
    answer as the replacement list. firstresult: the first plugin that
    answers wins, so a deployment swaps strategies by registering an earlier
    implementation. ``None`` declines; a hook with no implementations means
    nothing modifies the context. The shipped strategy is compaction -- a
    summary standing in for the old turns -- but it is only one
    implementation.
    """

    @hookspec(firstresult=True)
    def session_context(
        self,
        messages: list[Message],
        model: Model,
        spec: ModelSpec,
    ) -> list[Message] | None:
        ...
