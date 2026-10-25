"""Trace context, for joining logs into one flow.

Two identifiers, deliberately different:

``trace_id``
    The causal chain. Every event emitted at the top level starts one, and every
    event emitted *inside a handler* inherits the chain of the event being
    handled. One user request that fans out across plugins stays one trace.

``stream``
    The subscription's display name -- one per subscription, stable for its
    life. It names *which flow of one plugin* a line came from, independent of
    which trace happened to be passing through it.

Handlers read both through :func:`current` without threading them through
arguments. The bus binds the context for the duration of each handler call.
"""

from contextvars import ContextVar, Token
from typing import NamedTuple


class Trace(NamedTuple):
    trace_id: str
    stream: str


_current: ContextVar[Trace | None] = ContextVar("coco_trace", default=None)


def current() -> Trace | None:
    """The trace in force, or ``None`` outside a handler."""
    return _current.get()


def push(trace: Trace) -> Token[Trace | None]:
    """Bind ``trace`` for the calling scope; pair with :func:`pop`.

    Used by the bus, once per delivered event, as a raw token set/reset: a
    context manager here would cost several times the operation itself.
    """
    return _current.set(trace)


def pop(token: Token[Trace | None]) -> None:
    """Restore what the matching :func:`push` overwrote."""
    _current.reset(token)
