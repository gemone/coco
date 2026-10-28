"""The agent application's own capability.

The provider facade (``Model``) lives in ``coco.api`` -- it is the contract
provider packages adapt to, and they must not depend on this application to
get it. ``Loop`` is the application's own protocol: only this distribution's
loop provides it, and only its driver selects it.
"""

from typing import Protocol

from coco.api.context import Context
from coco.api.models import Session


class Loop(Protocol):
    """One turn of the agent loop.

    The turn emits its events on one causal chain, calls a ``Model`` and
    appends the reply to the session. ``model`` names one of the provider's
    configurations for this turn; ``None`` uses the provider's default. I/O
    -- reading the user, printing -- belongs to the driver, not here.
    """

    async def run_turn(
        self, ctx: Context, session: Session, *, model: str | None = None
    ) -> None: ...
