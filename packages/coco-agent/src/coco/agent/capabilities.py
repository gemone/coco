"""The agent application's own capabilities.

The provider facade (``Model``) lives in ``coco.api`` -- it is the contract
provider packages adapt to, and they must not depend on this application to
get it. ``Loop`` is the application's own protocol: only this distribution's
loop provides it, and only its driver selects it. ``Gate`` is the
approval seam: the loop consults it when the permission policy says ``ask``;
implementations come from a UI plugin, driver-injected. ``Console`` is the
driver's front door: one line in, cancellation, out-of-band reports; like
``Gate``, implementations come from a UI plugin, driver-injected, and the
drive loop is mode-agnostic against this interface. ``Sessions`` is the chat
session store: the drive owns the session and asks the store to persist it;
like ``Gate`` and ``Console`` it is optional -- a profile without the store
plugin simply runs without persistence.
"""

from dataclasses import dataclass
from typing import Protocol

from coco.api.context import Context
from coco.api.models import Session
from coco.api.provider import Model, ModelSpec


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

    def refresh_models(self) -> None:
        """The provider configuration changed: re-read the catalogue for the
        menu and repaint. Line mode has no panel and does nothing."""
        ...

    def open_menu(self) -> None:
        """Front-only action: open the front's menu. The frontend decides how;
        the line front explains that the menu is terminal-only."""
        ...


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """One stored session, as the picker shows it.

    ``updated`` is the store's formatted last-write time, kept a string so it
    sorts and renders without a date round-trip; ``turns`` counts the session's
    user messages, the same number the loop uses to name the turn in progress.
    """

    id: str
    title: str
    updated: str
    turns: int


class Sessions(Protocol):
    """The chat session store: conversations persist across restarts.

    Provided by the ``sessions`` plugin; a profile without it simply runs
    without persistence, and the drive degrades silently. The drive owns the
    ``Session`` and hands it over: ``begin`` names a new session, ``turn_done``
    lands it on disk once per turn, the load side rebuilds a fresh ``Session``
    from the file. File layout and naming are the store's own business.
    """

    def begin(self, session: Session) -> None:
        """Name the session: a placeholder id gets a timestamp id, and a
        resumed session keeps the id it arrived with."""
        ...

    def turn_done(self, session: Session) -> None:
        """Land the session after one turn: atomically rewritten whole, with
        ``created`` kept from the previous write."""
        ...

    def list_sessions(self) -> tuple[SessionInfo, ...]:
        """Every stored session, newest first; corrupt files are skipped."""
        ...

    def load(self, id_prefix: str) -> Session:
        """The one session whose id starts with the prefix.

        Zero matches or several raise ``ValueError`` -- a prefix that is not
        unique is a question for the caller, not a guess for the store.
        """
        ...

    def latest(self) -> Session | None:
        """The most recently stored session, or ``None`` when nothing is stored."""
        ...
