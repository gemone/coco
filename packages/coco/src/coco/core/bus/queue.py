"""The one ordering rule: highest priority first, arrival order within a level.

Both the intake and every mailbox are this type. One implementation means the
guarantee cannot drift between the two levels, and there is no second encoding of
``Priority`` to keep in step.
"""

import heapq

from coco.api.models import Event


class PriorityQueue:
    __slots__ = ("_capacity", "_items")

    def __init__(self, capacity: int | None = None) -> None:
        #: None means unbounded. A bounded queue reports fullness from ``put``.
        self._capacity = capacity
        #: (-priority, seq, event). seq is unique, so events are never compared.
        self._items: list[tuple[int, int, Event]] = []

    def __len__(self) -> int:
        return len(self._items)

    def put(self, event: Event) -> bool:
        """Enqueue. False means full -- the caller names the queue and reports it."""
        if self._capacity is not None and len(self._items) >= self._capacity:
            return False
        heapq.heappush(self._items, (-event.priority, event.seq, event))
        return True

    def get(self) -> Event | None:
        """Next event, or None when empty."""
        return heapq.heappop(self._items)[2] if self._items else None
