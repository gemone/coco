"""The event bus: a small actor runtime keyed by trace.

    emit(e)  →  [intake]  →  dispatch
                              │
                     one actor per (trace, subscriber)
                     ├→ actor(t1, audit)     mailbox → task → handler
                     ├→ actor(t1, renderer)  mailbox → task → handler
                     └→ actor(t2, audit)     mailbox → task → handler

An actor owns one trace for one subscriber, and handles one event at a time.
That is the property the design exists for: events belonging to one flow are
never handled concurrently, so a flow's log is a sequence rather than an
interleaving. Different traces are different actors and run concurrently; that
is what keeps one slow flow from stalling the rest.

Three properties, kept true together:

**Producers never wait, and may be on any thread.** ``emit`` appends under a lock
and schedules a wake onto the loop when called from off it; it never runs handler
code. It is safe inside a handler, in another task, or in a worker thread.

**Subscribers do not wait for each other.** Two subscribers handling the same
trace are two actors: a slow one accumulates in its own mailbox and nothing else
notices.

**One actor, one event at a time.** A mailbox is drained in priority order, then
arrival order; no two events of that trace are ever in the handler together.
Across actors there is no ordering guarantee, by design.

The one cycle in the call graph is a handler that emits. That is allowed, and
Rule 1 below is what keeps it from recursing.

**Rule 1 -- delivery is never inline.** A handler's ``emit`` appends to the
intake; it does not re-enter dispatch. The new event is routed after the current
one, so stack depth is constant no matter how far a cascade runs.

**Rule 2 -- the loop is bounded twice.** A cascade that never converges has to
fail rather than run forever, and it has two shapes, so one bound is not enough:

- *Net-zero growth* -- A emits B, B emits A. Each dispatch pops one and routes
  one, so the intake length never moves and a capacity limit never fires. Caught
  by the **dispatch budget**, counted within one settling round.
- *Burst* -- one producer emits many events at once. The intake really does grow.
  Caught by the **intake capacity**.

Both raise ``BusOverflow``. A full *actor mailbox* is discovered by the
dispatcher, which records it and re-raises on the next ``emit`` or ``drain``
rather than throwing from inside a background task.

This class is the facade: it owns no queue, no mailbox and no task of its own.
Four collaborators hold the state -- :class:`Intake`, :class:`Router`,
:class:`Liveness`, :class:`Host` -- and ``EventBus`` decides when to move between
them.
"""

from collections.abc import Callable, Iterable
from contextlib import suppress
from types import TracebackType
from typing import Self

import anyio
from coco.api import tracing
from coco.api.context import EventHandler
from coco.api.errors import BusClosed, BusOverflow
from coco.api.models import Event, EventKind
from coco.core.bus.host import Host
from coco.core.bus.intake import Intake
from coco.core.bus.liveness import Liveness
from coco.core.bus.mailbox import Subscription
from coco.core.bus.queue import PriorityQueue
from coco.core.bus.router import ActorKey, Router
from coco.core.constants import CLOSE_GRACE, DEFAULT_BUDGET, DEFAULT_CAPACITY

#: Called when a handler raises a plain exception. A ``BusOverflow`` is a bus
#: bound, not a handler bug: it poisons the bus instead of reaching the sink.
#: A sink that itself raises is contained -- the bus outlives its own reporter.
ErrorSink = Callable[[Event, BaseException], None]


class EventBus:
    def __init__(
        self,
        *,
        capacity: int = DEFAULT_CAPACITY,
        budget: int = DEFAULT_BUDGET,
        on_error: ErrorSink | None = None,
    ) -> None:
        """``capacity`` bounds the intake against a burst, ``budget`` one
        settling round against a cascade; the constants module holds the
        defaults. ``on_error`` receives handler exceptions other than
        ``BusOverflow``, which poisons the bus instead."""
        self._intake = Intake(capacity)
        self._host = Host()
        self._liveness = Liveness(budget)
        self._router = Router(self._host, self._run_actor)
        self._on_error = on_error

    # --- lifecycle ----------------------------------------------------------

    async def __aenter__(self) -> Self:
        if self._host.running:
            raise RuntimeError("the bus is already running; one EventBus hosts one session")
        await self._host.open(self._dispatch)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        try:
            # Give in-flight deliveries a chance to finish, but never let them
            # hold shutdown open. _settle, not drain: a nested bus closed from
            # inside a handler runs with that handler's trace bound, and the
            # public drain refuses what it cannot distinguish from waiting for
            # itself.
            with anyio.move_on_after(CLOSE_GRACE):
                await self._settle()
        except BusOverflow:
            pass  # already surfaced through emit() or drain() inside the block
        for sub in self._router.subscriptions:
            sub.cancel()
        await self._host.close(exc_type, exc_val, exc_tb)
        return False

    # --- registration -------------------------------------------------------

    def subscribe(
        self,
        handler: EventHandler,
        *,
        kinds: Iterable[EventKind] | None = None,
        capacity: int | None = None,
        name: str = "",
        namespace: str = "",
    ) -> Subscription:
        """Attach a handler. The subscription starts when the bus is running.

        ``kinds`` filters at routing, so a subscriber that only cares about one
        event type does not pay for the rest. A mailbox that fills is a loud
        failure naming the subscriber: a consumer that cannot keep up should be
        visible, not silently lossy.
        """
        return self._router.subscribe(
            handler,
            kinds=kinds,
            capacity=capacity,
            name=name,
            namespace=namespace,
        )

    # --- producers ----------------------------------------------------------

    def emit(self, event: Event) -> None:
        """Enqueue. Synchronous, never blocks, safe from any thread.

        The trace is inherited: an event emitted inside a handler joins the chain
        of the event being handled. At the top level a new chain starts, named
        after the sequence number of its first event.
        """
        if self._liveness.fatal is not None:
            raise self._liveness.fatal
        if not self._host.running:
            raise BusClosed()
        self._intake.put(event)
        self._host.wake()

    # --- dispatch -----------------------------------------------------------

    def _busy(self, pending: bool) -> bool:
        """True while anything is left to deliver. A poisoned bus is not busy.

        ``pending`` is passed in because the dispatcher has just observed the
        intake: it must settle on the same observation it is about to act on.
        """
        live = self._liveness
        return (
            live.fatal is None
            and (live.handlers > 0 or self._router.has_backlog() or pending)
        )

    def _busy_now(self) -> bool:
        """``_busy`` on a fresh observation of the intake."""
        return self._busy(self._intake.has_pending())

    async def _dispatch(self) -> None:
        while True:
            while self._liveness.fatal is None:
                event = self._intake.pop()
                if event is None:
                    break
                if self._liveness.routed >= self._liveness.budget:
                    self._liveness.poison(
                        BusOverflow(
                            f"dispatch budget exhausted ({self._liveness.budget} events in "
                            f"one settling round); a handler is emitting in a cycle"
                        )
                    )
                    break
                overflow = self._router.route(event)
                if overflow is not None:
                    self._liveness.poison(overflow)
                    break
                self._liveness.routed += 1
            # One observation per pass: the settle and the park decision must
            # agree, and taking the producers' lock twice buys nothing.
            pending = self._intake.has_pending()
            self._liveness.settle(self._busy(pending))
            if self._liveness.fatal is not None:
                # Stop dispatching. The intake is left as it is on purpose: the
                # bus is poisoned, and draining it would keep feeding the cycle.
                return
            if pending:
                continue
            await self._host.park()

    # --- one actor ----------------------------------------------------------

    async def _run_actor(
        self, key: ActorKey, actor: PriorityQueue, sub: Subscription
    ) -> None:
        """Drain one actor's mailbox: one event at a time, priority then arrival.

        Draining is what makes the actor single-threaded: the router starts one
        task per actor, and the ``finally`` below is where the actor stops
        existing.
        """
        try:
            while not sub.cancelled:
                event = actor.get()
                if event is None:
                    return
                self._liveness.enter()
                token = tracing.push(tracing.Trace(event.trace_id, sub.stream))
                try:
                    await sub.handler(event)
                except BusOverflow as exc:
                    # This came from emit(): the bus rejected an event its own
                    # handler produced. Record it and stop; emit()/drain() report
                    # it, so propagating here would only turn a loud failure into
                    # an exception group on the way out of the context manager.
                    self._liveness.poison(exc)
                    return
                except Exception as exc:
                    if self._on_error is not None:
                        # The sink is the end of the reporting chain: its own
                        # failure has nowhere deeper to go, and it must not take
                        # the whole session down for it.
                        with suppress(Exception):
                            self._on_error(event, exc)
                finally:
                    tracing.pop(token)
                    self._liveness.leave()
        finally:
            # One settle per actor exit, not per event: while this actor still
            # has work, "busy" cannot change for any other reason, and the scan
            # would only repeat what the last settle already said.
            self._router.finish(key)
            self._liveness.settle(self._busy_now())

    # --- idleness -----------------------------------------------------------

    async def drain(self) -> None:
        """Wait until the intake, every actor and every in-flight handler is done.

        If a bound was hit, this raises instead of waiting: a poisoned bus is
        reported idle, so the wait is skipped and the check below reports. Events
        emitted after this returns are not covered -- that is inherent. Calling
        it from inside a handler would wait for that very handler, so it raises;
        closing a nested bus from inside a handler is fine -- that is what
        ``__aexit__`` does, through :meth:`_settle`.
        """
        if tracing.current() is not None:
            raise RuntimeError("drain() from inside a handler would wait for itself")
        await self._settle()

    async def _settle(self) -> None:
        """The wait itself, without the handler guard: ``__aexit__`` uses it."""
        while self._busy_now():
            # Event.wait checkpoints even on an already-set event, so every
            # pass of this loop yields: a caller stuck here stays cancellable.
            await self._liveness.idle.wait()
        if self._liveness.fatal is not None:
            raise self._liveness.fatal
