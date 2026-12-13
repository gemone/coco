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


class Gate(Protocol):
    """One approval: may the agent run this tool?

    The application's approval seam: the loop consults it when the permission
    policy says ``ask``. Implementations come from a UI plugin,
    driver-injected, so a headless assembly with none attached denies rather
    than prompts.
    """

    async def ask(self, tool: str, preview: str) -> bool: ...


class Console(Protocol):
    """The driver's front door: one line in, cancellation, out-of-band reports.

    Provided by the UI plugin; the drive loop is mode-agnostic against this
    interface.
    """

    async def receive(self) -> str | None:
        """The next line, or None when the frontend is done (EOF / window closed)."""
        ...

    def request_cancel(self) -> None:
        """Cancel the in-flight turn if one is running; harmless when idle."""
        ...

    async def wait_cancel(self) -> None:
        """Block until request_cancel fires. (Drives the per-turn watcher.)"""
        ...

    def report(self, text: str) -> None:
        """Out-of-band line (errors, notices) -- rendering is the frontend's."""
        ...

    def set_model(self, selection: str | None) -> None:
        """The driver reports the active ``provider/model`` selection (None =
        no selection) so the front can show it; rendering is the frontend's
        business."""
        ...

    def set_review(self, enabled: bool) -> None:
        """The driver reports whether tool-call review is in effect, so a front
        with a status row can show it; rendering is the frontend's business."""
        ...

    def refresh_models(self) -> None:
        """The provider configuration changed: re-read the catalogue for the
        menu and repaint. Line mode has no panel and does nothing."""
        ...
