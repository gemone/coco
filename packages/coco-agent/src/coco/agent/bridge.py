"""The thread-safe handoff between the trio host and the TUI thread.

TUI -> trio: ``send``/``answer``/``cancel``/``intent``/``close`` append under
a lock and wake the trio loop via ``run_sync_soon`` (fire-and-forget, the
bus's own cross-thread rule). trio -> TUI: callables cross on
``app.call_from_thread``, the thread-safe entry textual documents.

The deque is the only shared state; the lock guards it and the closed flag,
never a trio-side await. Waiting trio-side uses register-then-check: each
waiter adds its event to the set, then re-reads the queue, so an arrival
either sets an event the waiter is about to await or is already visible when
the check runs -- a wake can never land between the two.
"""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import anyio
lazy import trio

from coco.api.front import ApprovalReply
from coco.api.resources import IntentReply, ResourceIntent

#: A dead or silent UI resolves an approval this many seconds after the ask.
ASK_TIMEOUT = 300.0


@dataclass(slots=True)
class ResourceCall:
    """One cross-thread resource intent awaiting its reply on the loop side."""

    intent: ResourceIntent
    done: threading.Event = field(default_factory=threading.Event)
    reply: IntentReply | None = None


class Bridge:
    """One direction of the UI in each world: lines, cancels, answers,
    intents, close.

    The TUI thread produces queue items; the trio side waits for the kind it
    wants and pops only that kind -- a waiting resource intent never eats the
    drive's next line, and vice versa. ``receive`` never hands resource
    intents to the drive; the front's resource server pops those through
    ``next_request``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: deque[tuple[str, Any]] = deque()
        self._token: trio.lowlevel.TrioToken | None = None
        self._waiters: set[anyio.Event] = set()
        self._closed = False
        #: Set when the last approval chose "always"; ``take_always`` reads it
        #: once, so the allowance belongs to the call that asked for it.
        self._always_owed = False
        #: Posts an approval question to the app; injected by the UI plugin.
        self.ask_ui: Callable[[str], None] | None = None

    async def start(self) -> None:
        """Bind to the running trio loop; call once, from the trio side."""
        self._token = trio.lowlevel.current_trio_token()

    # -- TUI thread side ----------------------------------------------------

    def send(self, line: str) -> None:
        """Queue one input line for the drive."""
        self._push("line", line)

    def answer(self, ok: bool, note: str = "") -> None:
        """Resolve a pending approval question; ``note`` rides a denial."""
        self._push("answer", (ok, note))

    def always(self) -> None:
        """Approve the pending ask and allow the same tool for the rest of the run."""
        self._push("always", True)

    def take_always(self) -> bool:
        """Whether the last approval was "always"; clears the flag."""
        owed, self._always_owed = self._always_owed, False
        return owed

    def cancel(self) -> None:
        """Cancel the in-flight turn; harmless when none runs."""
        self._push("cancel", None)

    def resource_intent(self, intent: ResourceIntent) -> None:
        """Queue one resource intent for the front's resource server."""
        self._push("resource", intent)

    def call_resource(self, intent: ResourceIntent) -> ResourceCall:
        """Queue one intent whose reply a caller on another thread awaits."""
        call = ResourceCall(intent=intent)
        self._push("resource_call", call)
        return call

    def close(self) -> None:
        """End the session: parked receives drain, then return ``None``."""
        with self._lock:
            self._closed = True
        self._wake_soon()

    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def _push(self, kind: str, value: Any) -> None:
        with self._lock:
            self._pending.append((kind, value))
        self._wake_soon()

    def run_on_loop(self, fn: Callable[[], object]) -> None:
        """Schedule a sync callable on the trio loop's thread.

        ``signal.signal`` is main-thread-only and the main thread is the trio
        one, so the TUI thread forwards its installs through here; a broken
        token means the loop is already shutting down and the install is moot.
        """
        token = self._token
        if token is None:
            raise RuntimeError("the bridge has not started")
        with contextlib.suppress(RuntimeError):
            token.run_sync_soon(fn)

    def _wake_soon(self) -> None:
        token = self._token
        if token is None:
            return
        with contextlib.suppress(RuntimeError):  # a broken token: the loop is gone
            token.run_sync_soon(self._fire)

    # -- trio side ----------------------------------------------------------

    def _fire(self) -> None:
        """Wake every parked waiter; safe on the trio thread or via the token."""
        for event in list(self._waiters):
            event.set()

    async def _wait_until(self, ready: Callable[[], bool]) -> None:
        while True:
            event = anyio.Event()
            self._waiters.add(event)
            try:
                if ready():
                    return
                await event.wait()
            finally:
                self._waiters.discard(event)

    def _peek(self, kind: str) -> bool:
        with self._lock:
            return any(k == kind for k, _ in self._pending)

    def _pop(self, kind: str) -> Any:
        """Remove the first ``kind`` item; everything else keeps its place."""
        with self._lock:
            for i, (k, value) in enumerate(self._pending):
                if k == kind:
                    del self._pending[i]
                    return value
        return None

    def _drop(self, kind: str) -> None:
        """Remove every queued item of one kind."""
        with self._lock:
            self._pending = deque(item for item in self._pending if item[0] != kind)

    async def receive(self) -> str | None:
        """The next queued line, or ``None`` once closed and drained of lines.

        A cancel that arrives while no turn runs targets nothing; dropping it
        before and after the wait keeps the idle ctrl+c from killing the next
        turn instead.
        """
        self._drop("cancel")
        await self._wait_until(lambda: self.closed() or self._peek("line"))
        self._drop("cancel")
        return self._pop("line")

    async def wait_cancel(self) -> None:
        """Block until a cancel arrives; consuming it re-arms the next wait."""
        await self._wait_until(lambda: self._peek("cancel"))
        self._pop("cancel")

    def _peek_any(self, kinds: tuple[str, ...]) -> bool:
        with self._lock:
            return any(k in kinds for k, _ in self._pending)

    async def next_request(self) -> ResourceIntent | ResourceCall | None:
        """The next queued front request: a resource intent or a reply call.

        Requests queued before close still come out, so a submission the user
        made as the front left is not lost to the order of the two.
        """
        kinds = ("resource", "resource_call")
        await self._wait_until(lambda: self.closed() or self._peek_any(kinds))
        with self._lock:
            for index, (kind, value) in enumerate(self._pending):
                if kind in kinds:
                    del self._pending[index]
                    return value
        return None

    async def ask(self, question: str) -> ApprovalReply:
        """One approval: post the question, await the TUI's answer.

        Close or a silent UI resolves a denial after ``ASK_TIMEOUT`` -- a dead
        front must not park the loop's approval phase forever. An ``always``
        answer resolves ``allow`` with the ``always`` flag left for
        ``take_always``, so the caller that asked can remember the tool. A
        denial carries the operator's optional note.
        """
        self._drop("answer")  # a stale answer from a timed-out ask approves nothing
        self._drop("always")
        if self.ask_ui is not None:
            try:
                self.ask_ui(question)
            except Exception:  # the app is gone; refuse rather than hang
                return ApprovalReply("deny")
        with anyio.move_on_after(ASK_TIMEOUT):
            await self._wait_until(
                lambda: self.closed() or self._peek("answer") or self._peek("always")
            )
            if self._peek("always"):
                self._pop("always")
                self._always_owed = True
                return ApprovalReply("allow")
            answer = self._pop("answer")
            if answer is None:
                return ApprovalReply("deny")
            ok, note = answer
            if ok:
                return ApprovalReply("allow")
            return ApprovalReply("deny", str(note or ""))
        return ApprovalReply("deny")
