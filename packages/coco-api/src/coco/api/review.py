"""The review-guard capability: a front-facing view of tool-call review.

The review contract itself lives on ``ToolReviewSpec``; this capability only
answers whether a reviewer is in effect. A reviewer plugin provides it, the
drive probes it once after assembly, and the front renders the state. A
deployment without a reviewer has no implementation, which reads as "off".
"""

from typing import Protocol


class ReviewGuard(Protocol):
    """Whether tool-call review is effectively enabled.

    ``enabled`` reflects the reviewer's configuration read at setup time. A
    plugin present but disabled still provides the guard -- the front shows
    nothing, and the hook declines every call without a model round-trip.
    """

    enabled: bool
