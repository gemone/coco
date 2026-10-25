"""The bus's idle signal and poison state.

``EventBus._busy`` decides whether work is left, by asking the intake and the
router; this object holds what that decision needs from here: how many handlers
are running, the flag that says a bound was hit, and the event ``drain`` waits
on. ``settle`` is called by whoever can first observe idleness -- the dispatcher
after a pass, and each actor's exit -- and an idle observation is what starts
the next settling round.
"""

import anyio
from coco.api.errors import BusOverflow


class Liveness:
    """The bus's idle signal, its handler accounting, and its poison state.

    ``routed`` counts dispatches since the bus last settled, which is what the
    dispatch budget spends. It resets in ``settle`` -- on an idle observation,
    wherever that comes from: the dispatcher or an actor exit. The dispatcher
    alone cannot reset it, because between producers' batches the loop is
    parked and never reaches its own reset.
    """

    __slots__ = ("budget", "fatal", "handlers", "idle", "routed")

    def __init__(self, budget: int) -> None:
        self.idle = anyio.Event()
        self.idle.set()
        #: Events one settling round may route; a round runs from busy to idle.
        self.budget = budget
        #: Events routed since the bus last settled.
        self.routed = 0
        #: Handlers currently executing, across all actors.
        self.handlers = 0
        #: Set once a bound was hit. A poisoned bus is never busy again: there is
        #: no work left that will be done, so `drain` must not wait for it.
        self.fatal: BusOverflow | None = None

    def enter(self) -> None:
        self.handlers += 1

    def leave(self) -> None:
        self.handlers -= 1

    def poison(self, exc: BusOverflow) -> None:
        """Record the first failure; later ones are consequences of it."""
        if self.fatal is None:
            self.fatal = exc

    def settle(self, busy: bool) -> None:
        """Recompute the idle event; an idle observation starts a fresh round."""
        if busy:
            if self.idle.is_set():
                self.idle = anyio.Event()
            return
        self.routed = 0
        if not self.idle.is_set():
            self.idle.set()
