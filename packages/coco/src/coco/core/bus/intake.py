"""The intake: one thread-safe priority queue in front of the dispatcher.

Producers on any thread append here; the dispatcher pops. Sequence numbers and
default trace ids are stamped at this boundary, which is what makes every
downstream consumer see the same ordering key.
"""

import threading

import msgspec
from coco.api import tracing
from coco.api.errors import BusOverflow
from coco.api.models import Event
from coco.core.bus.queue import PriorityQueue


def inherited_trace() -> str:
    """The trace of the event currently being handled, if any."""
    trace = tracing.current()
    return trace.trace_id if trace is not None else ""


class Intake:
    """The queue producers share, plus sequence and trace stamping."""

    __slots__ = ("_capacity", "_lock", "_queue", "_seq")

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._queue = PriorityQueue(capacity)
        self._lock = threading.Lock()
        self._seq = 0

    def put(self, event: Event) -> None:
        """Stamp and enqueue. Safe from any thread; raises when the queue is full.

        The trace is inherited from the handler that is emitting, if there is
        one: that is what keeps a cascade one chain. Otherwise an explicit id
        survives, and failing both, the sequence number names a new chain.
        """
        # Outside the lock: the ContextVar read needs no coordination with other
        # producers and would otherwise lengthen the critical section.
        inherited = inherited_trace() or event.trace_id
        with self._lock:
            self._seq += 1
            seq = self._seq
            if not self._queue.put(
                msgspec.structs.replace(
                    event, seq=seq, trace_id=inherited or f"t{seq}"
                )
            ):
                raise BusOverflow(
                    f"the intake is full ({self._capacity} events); {event.kind} "
                    f"could not be enqueued; a producer is emitting in a burst"
                )

    def pop(self) -> Event | None:
        """Highest-priority event waiting, or None when the intake is empty."""
        with self._lock:
            return self._queue.get()

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._queue)
