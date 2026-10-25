"""Routing: which subscriber, which actor, and who starts it.

The router owns the subscriptions and the actors it has created. "Is a task
already draining this actor" is not stored: an actor exists in ``_actors``
exactly while a task holds it -- ``finish`` drops both together -- so a fresh
actor is the one and only signal to start a task.
"""

import itertools
from collections.abc import Callable, Coroutine, Iterable

from coco.api.context import EventHandler
from coco.api.errors import BusOverflow
from coco.api.models import Event, EventKind
from coco.core.bus.host import Host
from coco.core.bus.mailbox import Subscription
from coco.core.bus.queue import PriorityQueue
from coco.core.constants import DEFAULT_MAILBOX

#: (trace, subscription id) -> the actor's identity.
ActorKey = tuple[str, int]
#: Drain one actor. Supplied by the bus.
Drain = Callable[[ActorKey, PriorityQueue, Subscription], Coroutine[object, object, None]]


class Router:
    """Subscriptions, their actors, and the fan-out between them."""

    __slots__ = ("_actors", "_by_kind", "_host", "_ids", "_run", "_subs", "_wildcard")

    def __init__(self, host: Host, run: Drain) -> None:
        self._host = host
        self._run = run
        self._subs: list[Subscription] = []
        #: Subscribers with no ``kinds`` filter: they want everything.
        self._wildcard: list[Subscription] = []
        #: Subscribers filtered to a kind, indexed by it: routing touches only
        #: who could possibly want the event, not every subscriber there is.
        self._by_kind: dict[EventKind, list[Subscription]] = {}
        self._actors: dict[ActorKey, PriorityQueue] = {}
        self._ids = itertools.count(1)

    def subscribe(
        self,
        handler: EventHandler,
        *,
        kinds: Iterable[EventKind] | None = None,
        capacity: int | None = None,
        name: str = "",
        namespace: str = "",
    ) -> Subscription:
        """Attach a handler. It starts receiving once the bus is running.

        The display name is resolved here and nowhere else; ``namespace`` prefixes
        it to form the stream id, so the two can never disagree.
        """
        label = name or getattr(handler, "__name__", "subscriber")
        stream = f"{namespace}:{label}" if namespace else label
        sub = Subscription(
            next(self._ids),
            handler=handler,
            name=label,
            kinds=frozenset(kinds) if kinds is not None else None,
            capacity=DEFAULT_MAILBOX if capacity is None else capacity,
            stream=stream,
        )
        self._subs.append(sub)
        if sub.kinds is None:
            self._wildcard.append(sub)
        else:
            for kind in sub.kinds:
                self._by_kind.setdefault(kind, []).append(sub)
        return sub

    def route(self, event: Event) -> BusOverflow | None:
        """Deliver to every interested actor, starting any that were idle.

        Returns the overflow instead of recording it: what to do with a full
        mailbox is the bus's decision, not the router's.
        """
        for sub in self._wildcard:
            overflow = self._deliver(sub, event)
            if overflow is not None:
                return overflow
        for sub in self._by_kind.get(event.kind, ()):
            overflow = self._deliver(sub, event)
            if overflow is not None:
                return overflow
        return None

    def _deliver(self, sub: Subscription, event: Event) -> BusOverflow | None:
        """Hand one event to one subscriber's actor, starting it if it is new.

        ``wants`` stays the gate even though the index already matched the kind:
        it is where cancellation lives, and it is one check, not a scan.
        """
        if not sub.wants(event):
            return None
        key = (event.trace_id, sub.id)
        actor = self._actors.get(key)
        if actor is None:
            actor = self._actors[key] = PriorityQueue(sub.capacity)
            fresh = True
        else:
            fresh = False
        if not actor.put(event):
            return BusOverflow(
                f"subscriber {sub.name!r} mailbox is full ({len(actor)} events) "
                f"for trace {event.trace_id!r}; it is not keeping up; "
                f"give it a larger capacity"
            )
        if fresh:
            self._host.start_soon(self._run, key, actor, sub)
        return None

    def finish(self, key: ActorKey) -> None:
        """An actor's task has exited: drop its mailbox.

        The mailbox is dropped whatever it holds. A cancelled subscription leaves
        events nobody will read, and keeping them would make ``has_backlog``
        claim work remains -- ``drain`` would then wait forever for a queue whose
        consumer is gone.
        """
        self._actors.pop(key, None)

    @property
    def subscriptions(self) -> list[Subscription]:
        return self._subs

    def has_backlog(self) -> bool:
        return any(self._actors.values())
