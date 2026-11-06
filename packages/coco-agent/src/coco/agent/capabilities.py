"""The agent application's own capabilities.

The provider facade (``Model``) lives in ``coco.api`` -- it is the contract
provider packages adapt to, and they must not depend on this application to
get it. ``Loop`` is the application's own protocol: only this distribution's
loop provides it, and only its driver selects it. ``Gate`` is the approval
seam: the loop consults it when the permission policy says ``ask``;
implementations come from a UI plugin, driver-injected. ``Console`` is the
driver's front door: one line in, cancellation, out-of-band reports; like
``Gate``, implementations come from a UI plugin, driver-injected, and the
drive loop is mode-agnostic against this interface.
"""

from typing import Protocol

from coco.api.context import Context
from coco.api.models import Session


class Loop(Protocol):
    """One turn of the agent loop.

    The turn emits its events on one causal chain, calls a ``Model`` and
    appends the reply to the session. ``model`` names one of the provider's
    configurations for this turn; ``None`` reaches the provider as-is, and
    only an implementation that needs no configuration accepts it. I/O --
    reading the user, printing -- belongs to the driver, not here.
    """

    async def run_turn(
        self, ctx: Context, session: Session, *, model: str | None = None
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

    def set_model(self, name: str | None) -> None:
        """The driver reports the active named model config (None = no
        selection) so the front can show it; rendering is the frontend's
        business."""
        ...

    def open_menu(self) -> None:
        """Front-only action: open the front's menu. The frontend decides how;
        the line front explains that the menu is terminal-only."""
        ...
