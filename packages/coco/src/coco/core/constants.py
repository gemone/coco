"""Tunables and policy constants, in one place.

Values that decide a bound or a budget live here rather than next to the code
that reads them: they are policy, and they need to be comparable at a glance.
Values that are intrinsic to one module -- a dict of section names, a derived
ordering -- stay with that module; they are not knobs anyone would tune.

None of these is currently configurable from a config file. That is deliberate:
a knob with no caller is a knob nobody validated. When one becomes configurable,
this is the place it is read from.
"""

# --- event bus ---------------------------------------------------------------

#: Events the intake may hold before ``emit`` raises a burst overflow.
DEFAULT_CAPACITY = 1024

#: Events one subscriber's mailbox for one trace may hold before it is reported.
DEFAULT_MAILBOX = 256

#: Events one settling round may route. A round runs from busy to idle; a long
#: session crosses many rounds, a cycle never leaves the first one.
DEFAULT_BUDGET = 10_000

#: How long the bus may spend draining before shutdown gives up on it.
CLOSE_GRACE = 5.0

# --- lifecycle ---------------------------------------------------------------

#: How long one plugin's shutdown callbacks may run before they are abandoned.
SHUTDOWN_TIMEOUT = 5.0

#: How long teardown of the whole assembly may take.
SHUTDOWN_GRACE = 10.0

# --- resource runtime --------------------------------------------------------

#: First reconcile retry delay in seconds; doubled per consecutive failure.
RESOURCE_BACKOFF_BASE = 0.5

#: Upper bound on the reconcile retry delay in seconds.
RESOURCE_BACKOFF_CAP = 30.0

#: How often the SQLite backend polls for commits made by another process.
RESOURCE_POLL_INTERVAL = 0.25

#: Committed resource events retained for ``watch(since=...)`` replay. Older
#: events are evicted; cursors below the retained window are rebuilt from the
#: live resource cache.
RESOURCE_HISTORY_LIMIT = 256
