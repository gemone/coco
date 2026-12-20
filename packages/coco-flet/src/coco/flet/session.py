"""The live session shared by the Flet page and the agent drive thread.

The page runs on the main thread's asyncio loop; the drive runs in a
background anyio/trio thread. :class:`FletSession` owns the ``Bridge`` and
schedules callbacks onto the page loop, so the front kernel's ``_to_app``
works unchanged with the thread direction reversed from the TUI.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from typing import Any

from coco.agent.bridge import Bridge
from coco.api.errors import CocoError

_active: FletSession | None = None
_active_lock = threading.Lock()
logger = logging.getLogger("coco.flet")


class FletSession:
    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge
        self.app: Any = None
        self.loop: Any = None
        self.thread: threading.Thread | None = None
        self.restart: tuple[str, str | None] | None = None
        self.error: str | None = None
        self.finished = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._pending_ui: list[tuple[Callable[..., Any], tuple[Any, ...]]] = []

    def bind(self, app: Any, loop: Any) -> None:
        """Attach the page adapter and its loop; flush early scheduled calls."""
        self.app = app
        self.loop = loop
        pending, self._pending_ui = self._pending_ui, []
        for method, args in pending:
            self._schedule(method, *args)

    def _schedule(self, method: Callable[..., Any], *args: Any) -> None:
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._deliver, method, args)

    def _deliver(self, method: Callable[..., Any], args: tuple[Any, ...]) -> None:
        if self._closed:
            return
        try:
            method(*args)
        except Exception:
            # The display layer fails open; a broken view never stops the drive.
            logger.exception("front delivery failed")

    def schedule(self, method: Callable[..., Any], *args: Any) -> None:
        """Call a page method on the UI thread (safe from the drive thread)."""
        if self._closed:
            return
        with self._lock:
            if self.loop is None:
                self._pending_ui.append((method, args))
                return
        self._schedule(method, *args)

    def close_from_ui(self) -> None:
        """The window is closing: stop any in-flight turn and end the drive wait."""
        self._closed = True
        if not self.bridge.closed():
            self.bridge.cancel()
            self.bridge.close()

    def closed(self) -> bool:
        return self._closed


def activate(session: FletSession) -> None:
    global _active
    with _active_lock:
        _active = session


def deactivate(session: FletSession) -> None:
    global _active
    with _active_lock:
        if _active is session:
            _active = None


def current_session() -> FletSession:
    with _active_lock:
        session = _active
    if session is None:
        raise CocoError("the Flet front is not started; run `coco gui`")
    return session


__all__ = ["FletSession", "activate", "current_session", "deactivate"]
