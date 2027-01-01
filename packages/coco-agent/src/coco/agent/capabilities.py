"""The agent application's own capabilities.

The provider facade (``Model``) and the session-store contract (``Sessions``,
``SessionInfo``) live in ``coco.api``: they are contracts other distributions
adapt to, and they must not depend on this application to get them. ``Loop``
is the application's own protocol: only this distribution's loop provides it,
and only its driver selects it. ``Toolset`` is the loop's own view of the
tools a turn may call: the aggregation with the profile's exclusions applied.
``DriverChannel`` is the agent's own internal driver front: one line in,
cancellation, out-of-band reports and status updates, implemented by a front
host. ``ApprovalSeat`` is the internal approval seam used by line mode and
headless assemblies; interactive resource fronts decide approvals through the
``Approval`` resource instead.
"""

from typing import Protocol

from coco.api.context import Context
from coco.api.front import ApprovalReply
from coco.api.models import Session
from coco.api.provider import Model, ModelSpec
from coco.api.tools import Tool

__all__ = [
    "ApprovalSeat",
    "DriverChannel",
    "Loop",
    "ResourceFront",
    "Toolset",
]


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


class ResourceFront(Protocol):
    """Marker capability: a front that consumes the resource layer.

    Provided under the name ``"ui"`` by a front that renders resource
    definitions, list-watch data and projected views. The catalog projections
    (``Model``, ``Provider``, ``Profile``, ``Command``) wait for it so a
    headless assembly creates no display-only resources.
    """


class DriverChannel(Protocol):
    """The driver's internal front door in this application.

    A front host implements ``receive``, cancellation, out-of-band reports
    and status updates for the drive loop; the drive is mode-agnostic against
    this interface. It is internal to ``coco-agent`` and no longer part of the
    shared presentation contract.
    """

    interactive: bool

    async def receive(self) -> str | None: ...

    def request_cancel(self) -> None: ...

    async def wait_cancel(self) -> None: ...

    def report(self, text: str) -> None: ...

    def set_model(self, selection: str | None) -> None: ...

    def set_review(self, enabled: bool) -> None: ...

    def refresh_models(self) -> None: ...


class ApprovalSeat(Protocol):
    """The internal approval seam for line mode and headless assemblies.

    Interactive resource fronts answer through the ``Approval`` resource's
    status and actions; a non-resource front (or a test double) provides this
    seat instead. The reply carries the decision and, on a denial, the
    operator's optional note.
    """

    async def ask(self, tool: str, preview: str) -> ApprovalReply: ...
