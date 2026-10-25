"""The loop side: the task group actors run in, and waking it from elsewhere.

Both are "how the bus talks to its event loop", so one object owns them. It also
hides the thread rule: an ``anyio.Event`` may only be set on the loop thread, so
a wake from a producer thread is scheduled onto the loop instead. The bus runs
on trio: a wake must be fire-and-forget, and anyio only offers a blocking
``from_thread.run_sync`` across threads -- trio's ``run_sync_soon`` is the
primitive, reached directly rather than through a backend probe.
"""

import threading
from collections.abc import Callable, Coroutine
from types import TracebackType

import anyio
import trio
from coco.api.errors import BusClosed

#: Runs a callback on the loop thread, from anywhere.
Schedule = Callable[[Callable[[], None]], None]


def _make_scheduler() -> Schedule:
    """Capture the running loop's thread-safe callback entry point.

    Called at open time, because the token is only valid while the loop runs.
    """
    return trio.lowlevel.current_trio_token().run_sync_soon


class Host:
    """The task group actors run in, and the wake signal that feeds it."""

    __slots__ = ("_loop_thread", "_schedule", "_tg", "_wake", "running")

    def __init__(self) -> None:
        self._tg: anyio.abc.TaskGroup | None = None
        self._wake = anyio.Event()
        self._loop_thread: int | None = None
        self._schedule: Schedule | None = None
        #: True between ``open`` and ``close``.
        self.running = False

    async def open(self, dispatcher: Callable[[], Coroutine[object, object, None]]) -> None:
        """Bind to this thread and start the dispatch loop."""
        self._loop_thread = threading.get_ident()
        self._schedule = _make_scheduler()
        self._tg = anyio.create_task_group()
        await self._tg.__aenter__()
        self.running = True
        self._tg.start_soon(dispatcher)

    async def close(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.running = False
        if self._tg is not None:
            self._tg.cancel_scope.cancel()
            await self._tg.__aexit__(exc_type, exc_val, exc_tb)

    def start_soon(
        self, func: Callable[..., Coroutine[object, object, None]], *args: object
    ) -> None:
        # Only reachable while the bus is open: emit refuses a closed bus and a
        # second entry is refused, so the task group is always there; the check
        # is for the type checker.
        assert self._tg is not None
        self._tg.start_soon(func, *args)

    async def park(self) -> None:
        """Drop the current wake event and wait for the next one.

        Swapping and awaiting stay together here because ``wake`` from another
        thread re-reads ``_wake`` late: a fresh event created outside this object
        would be invisible to a wake already in flight.
        """
        wake = self._wake = anyio.Event()
        await wake.wait()

    def wake(self) -> None:
        """Wake the dispatcher, from the loop thread or from any other.

        An off-loop callback re-reads ``self._wake`` when it runs, not when it is
        scheduled: a wake racing ``park`` therefore lands on the event the
        dispatcher is about to await instead of the one it has just dropped.
        """
        if threading.get_ident() == self._loop_thread:
            self._wake.set()
            return
        if self._schedule is None:
            raise BusClosed()
        self._schedule(lambda: self._wake.set())
