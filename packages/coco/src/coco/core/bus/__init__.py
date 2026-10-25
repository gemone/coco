"""The event bus, split by responsibility.

- ``bus``       -- the facade: sequences the collaborators
- ``intake``    -- the producers' priority queue, sequence and trace stamping
- ``router``    -- subscriptions and the per-(trace, subscriber) actors
- ``liveness``  -- busy/idle accounting, settling rounds, the poison flag
- ``host``      -- the task group actors run in, and the cross-thread waker
- ``queue``     -- the one priority-ordering implementation both levels use

Only the facade is public; the rest are this package's internals, and the bus
errors live in ``coco.api.errors`` with every other contract error.
"""

from coco.core.bus.bus import EventBus

__all__ = ["EventBus"]
