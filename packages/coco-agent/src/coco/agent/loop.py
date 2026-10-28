"""The agent loop: one turn from the user's message to the assistant's reply."""

from coco.agent.capabilities import Loop
from coco.api import tracing
from coco.api.context import Context
from coco.api.models import Event, EventKind, Session
from coco.api.plugin import Plugin
from coco.api.provider import Model


class AgentLoop(Plugin, Loop):
    """Provides ``Loop`` as ``"simple"``: events, model call, message ledger.

    The turn is one causal chain: the trace pushed around the body makes both
    events -- and anything the provider emits -- join one flow. The loop does
    no I/O; reading the user and printing replies belong to the driver.

    ``model`` names one of the provider's configurations for this turn;
    ``None`` uses the provider's default.
    """

    provides = ((Loop, "simple"),)
    requires = (Model,)

    def __init__(self) -> None:
        self._model: Model | None = None
        self._turns = 0

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Loop, "simple", self)
        self._model = ctx.select(Model)

    async def run_turn(
        self, ctx: Context, session: Session, *, model: str | None = None
    ) -> None:
        selected = self._model
        if selected is None:
            raise RuntimeError("the loop has not been set up; no model is selected")
        self._turns += 1
        token = tracing.push(tracing.Trace(f"turn-{self._turns}", "agent.loop"))
        try:
            ctx.emit(Event(kind=EventKind.TURN_STARTED))
            reply = await selected.complete(list(session.messages), model=model)
            session.append(reply)
            ctx.emit(Event(kind=EventKind.TURN_FINISHED))
        finally:
            tracing.pop(token)
