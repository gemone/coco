"""Extension-point markers.

A capability is "exactly one, pick which"; an extension point is "many
contributors, layered". Keeping the two apart is what lets ``select`` stay
validatable: capabilities are declared, extension points are accumulated.

The core ships the mechanism and no hooks. A layer that wants an extension point
declares a class of ``@hookspec`` methods and registers it through
``ctx.register_hookspecs``; contributors then register objects of ``@hookimpl``
methods through ``ctx.register_hooks``.

Hooks are synchronous unless their spec is an ``async def``: pluggy calls
implementations and gathers results on the synchronous path, so an async
implementation against a synchronous spec would hand the caller an awaitable
nobody awaits -- the core's registration guard enforces the pairing. The one
async hook is ``SessionSpec.session_context``: pluggy hands the caller one
coroutine per implementation, and the caller awaits them one by one, taking
the first non-``None`` as the answer. Discovery that must await finishes in
``setup`` and is cached, leaving the hook to read that cache.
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
    spec of the session's current selection. The spec is an ``async def`` --
    that is how the core's registration guard knows the implementations may
    await. pluggy hands the caller one coroutine per implementation, and the
    caller awaits them one by one in the order pluggy delivers them -- the
    order ``firstresult`` used to judge -- taking the first non-``None`` as
    the replacement list. ``None`` declines: the context stays as it was. A
    failure raises: the caller reports a ``ProviderError`` in-band; anything
    else unwinds like any turn failure. Failure and decline are different
    outcomes, so a broken fold never masquerades as a quiet one. A
    hook with no implementations means nothing modifies the context. The
    shipped strategy is compaction -- a summary standing in for the old
    turns -- but it is only one implementation.
    """

    @hookspec
    async def session_context(
        self,
        messages: list[Message],
        model: Model,
        spec: ModelSpec,
    ) -> list[Message] | None:
        ...
