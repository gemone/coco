"""What a subscriber owns: its handle and its mailbox.

A subscription is a handle plus an identity. The identity is an opaque number,
not the display name: two subscriptions may legitimately share a name, and the
actor key must still tell them apart.
"""

from coco.api.context import EventHandler
from coco.api.models import Event, EventKind


class Subscription:
    """A handle on one subscriber. Cancel it to stop delivery."""

    __slots__ = ("cancelled", "capacity", "handler", "id", "kinds", "name", "stream")

    def __init__(
        self,
        sub_id: int,
        handler: EventHandler,
        name: str,
        kinds: frozenset[EventKind] | None,
        capacity: int,
        stream: str,
    ) -> None:
        #: Unique for the life of the bus. Actor keys use this, never the name.
        self.id = sub_id
        self.handler = handler
        self.name = name
        self.kinds = kinds
        self.capacity = capacity
        #: Which flow of one plugin a line came from, independently of the trace
        #: passing through.
        self.stream = stream
        self.cancelled = False

    def wants(self, event: Event) -> bool:
        return not self.cancelled and (self.kinds is None or event.kind in self.kinds)

    def cancel(self) -> None:
        """Stop delivery. The actor for this subscriber exits after its current event."""
        self.cancelled = True

