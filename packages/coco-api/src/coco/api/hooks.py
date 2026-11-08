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
nobody awaits -- the core's registration guard enforces the pairing. The
async hooks are ``SessionSpec.session_context`` and
``ToolReviewSpec.review_tool``: pluggy hands the caller one coroutine per
implementation, and the caller awaits them one by one, taking the first
non-``None`` as the answer. Discovery that must await finishes in ``setup``
and is cached, leaving the hook to read that cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pluggy

if TYPE_CHECKING:
    from pathlib import Path

    from coco.api.models import Message, Session, ToolCall
    from coco.api.provider import Model, ModelSpec
    from coco.api.tools import Tool

#: The pluggy project name. The markers and the plugin manager must agree on
#: this string or nothing is ever recognised as a hook implementation.
PLUGGY_PROJECT = "coco"

hookspec = pluggy.HookspecMarker(PLUGGY_PROJECT)
hookimpl = pluggy.HookimplMarker(PLUGGY_PROJECT)


class SystemSpec:
    """Extension point: contribute to the turn's system prompt.

    The contract is composition, not any one source: each implementation
    returns one fragment -- base instructions, a project file's contents, a
    deployment's house rules -- and the loop joins every non-``None`` fragment
    with a blank line between them, in the order pluggy delivers them, and
    hands the result to the model call as ``ModelSpec.system``. ``None``
    contributes nothing: that is how an implementation declines without an
    error. The hook is synchronous because fragments are local material --
    files and configuration; an implementation that needs slower I/O should
    read it once in ``setup`` and serve the hook from that cache.

    ``root`` is the working directory the turn runs in, passed explicitly so
    discovery is a stated input rather than an assumption about process
    state. ``session`` is the conversation the prompt is for, so a
    contributor may specialize on its history. A failure raises, like
    ``session_context``'s: failure and decline are different outcomes, so a
    broken contributor is loud, never a quiet omission. A hook with no
    implementations means the request carries no system prompt.
    """

    @hookspec
    def system_context(self, root: Path, session: Session) -> str | None:
        ...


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


@dataclass(frozen=True)
class ToolVerdict:
    """One reviewer's answer: allow, deny or ask, with the reason behind it."""

    #: The literal ``"allow"``, ``"deny"`` or ``"ask"``: exact ``"deny"`` denies
    #: (the reason becomes the result text), exact ``"ask"`` re-consults the
    #: operator (the reason rides the question), any other non-``None`` value
    #: proceeds as allow, and ``None`` -- no verdict -- falls through to the
    #: next implementation.
    verdict: str
    reason: str = ""


class ToolReviewSpec:
    """Extension point: inspect a tool call before it executes.

    The scope is every non-read-only call, whatever its approval path -- a
    permissions-config ``allow``, the default policy, or a gate prompt it
    would otherwise have shown: review runs before the gate, so a reviewer's
    ``allow`` is the approval and no operator prompt follows. Read-only tools
    skip review entirely. The spec is an ``async def`` -- that is how the
    core's registration guard knows the implementations may await (the
    reviewer calls a model). pluggy hands the caller one coroutine per
    implementation, and the caller awaits them one by one in the order pluggy
    delivers them, taking the first non-``None`` as the verdict. ``None``
    declines: the call falls through to that implementation's silence and,
    when every implementation declines, to the normal approval path.
    Only the exact string ``"deny"`` denies -- its reason becomes the call's
    result text. Only the exact string ``"ask"`` escalates:
    the caller re-runs the gate with the reviewer's reason riding the
    question, whatever the call's original approval path, and a no-UI
    escalation refuses the call -- an escalation that cannot reach a human
    must not silently pass. ``"allow"``, or any other non-``None`` verdict,
    is the approval and runs the call. No later implementation is consulted
    after the first verdict lands. A failure unwinds, and the caller reports
    it in-band as a ``REVIEW`` event and falls through to the normal
    approval path -- review is a safety net, fail-open by contract: a broken
    reviewer must not stop the agent, and it never approves in the agent's
    place. A hook with no implementations means nothing is reviewed.
    """

    @hookspec
    async def review_tool(
        self,
        call: ToolCall,
        tool: Tool,
        arguments: dict,
        model: Model,
        spec: ModelSpec,
    ) -> ToolVerdict | None:
        ...
