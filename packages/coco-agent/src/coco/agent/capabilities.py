"""The application capabilities: what an agent loop needs from a provider.

Protocols live in the layer that needs them -- the core defines none. Anything
implementing them registers as a plugin providing the capability under its own
name, and the profile's ``[select]`` says which one runs.
"""

from typing import Protocol

from coco.api.context import Context
from coco.api.models import Message, Session


class Model(Protocol):
    """The provider facade: every model backend, one shape.

    ``complete`` receives the conversation so far and answers with one
    assistant message; appending it to the session is the loop's job.
    """

    async def complete(self, messages: list[Message]) -> Message: ...


class Loop(Protocol):
    """One turn of the agent loop.

    The turn emits its events on one causal chain, calls the selected ``Model``
    and appends the reply to the session. I/O -- reading the user, printing --
    belongs to the driver, not here.
    """

    async def run_turn(self, ctx: Context, session: Session) -> None: ...
