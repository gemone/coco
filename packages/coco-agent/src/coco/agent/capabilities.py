"""The agent application's own capabilities.

The provider facade (``Model``) and the session-store contract (``Sessions``,
``SessionInfo``) live in ``coco.api``: they are contracts other distributions
adapt to, and they must not depend on this application to get them. ``Loop``
is the application's own protocol: only this distribution's loop provides it,
and only its driver selects it. ``Toolset`` is the loop's own view of the
tools a turn may call: the aggregation with the profile's exclusions applied.
``Gate`` is the approval seam: the loop
consults it when the permission policy says ``ask``; implementations come from
a UI plugin, driver-injected. ``Console`` is the driver's front door: one line
in, cancellation, out-of-band reports; like ``Gate``, implementations come
from a UI plugin, driver-injected, and the drive loop is mode-agnostic against
this interface.
"""

from typing import Protocol

from coco.api.context import Context
from coco.api.models import Session
from coco.api.provider import Model, ModelSpec
from coco.api.tools import Tool
from coco.api.ui import Console, Gate

__all__ = ["Console", "Gate", "Loop", "Toolset"]


class Loop(Protocol):
    """One turn of the agent loop.

    The turn emits its events on one causal chain, calls the given ``Model``
    with the caller-resolved ``spec`` and appends the reply to the session.
    Every model call must stream ``ASSISTANT_DELTA`` events for the reply body
    -- coalesced fragments -- and end with one ``ASSISTANT_FINISHED`` carrying
    the authoritative reply, empty when the call failed or was cancelled.
    ``ASSISTANT_REASONING`` events carry the model's thinking when it streams
    any; they are display-only. These events are the front's rendering
    contract: the shipped front draws the reply from them, so
    ``TURN_FINISHED`` alone no longer renders anything. The driver owns which
    implementation and which model spec a turn uses; I/O -- reading the user,
    printing -- belongs to the driver, not here.
    """

    async def run_turn(
        self, ctx: Context, session: Session, *, model: Model, spec: ModelSpec
    ) -> None: ...


class Toolset(Protocol):
    """The tools a turn's model may call.

    The loop owns the effective toolset: it aggregates what the tool plugins
    contribute and drops what the profile excludes, so a listing of the tools
    shows what the model can actually call. ``ctx`` is the assembly the tools
    are read from, ``session`` the conversation and ``spec`` the resolved
    model -- the same three the tool hook itself takes.
    """

    def tools(
        self, ctx: Context, session: Session, spec: ModelSpec
    ) -> tuple[Tool, ...]: ...
