"""The prompt-history plugin: each session's input ring, on the events.

History is its own distribution: the agent consumes the ``PromptHistory``
capability, and the plugin itself keys on the session lifecycle events the
sessions store emits -- ``SESSION_BEGUN``/``SESSION_LOADED`` name the active
session, so no drive has to tell it. With no session events at all (no
sessions plugin, an ephemeral run) the ring stays process-local and never
persists.

The rings live in the core's storage grant, ``<state home>/history/history/``,
and the plugin writes nowhere else unless its ``path`` field relocates the
file.
"""

import contextlib
import threading
from pathlib import Path
from typing import Any

from coco.api.config import Section
from coco.api.context import Context
from coco.api.files import atomic_write
from coco.api.history import PromptHistory
from coco.api.models import Event
from coco.api.plugin import Plugin, StoreSlot
from coco.api.yaml import YAMLTextError, dumps, loads

#: The producer-side names this plugin consumes: the sessions store's own
#: vocabulary, namespaced by its entry-point key (documented there). They
#: name the active session, which is what the rings key on.
SESSION_BEGUN = "sessions.begun"
SESSION_LOADED = "sessions.loaded"

#: This plugin's own record of its writes, same convention.
HISTORY_APPENDED = "history.appended"

#: The ring's bounds per session, the longest line worth storing -- a pasted
#: document stays in the session's ring but never lands in the file -- and
#: how many sessions' rings the file keeps: rings not written lately drop
#: out, oldest first.
_MAX_HISTORY = 100
_MAX_ENTRY = 2_000
_MAX_SESSIONS = 16

#: The store's mailbox bound: a burst of session events waits here, and a
#: full mailbox is the bus's overflow story, not the plugin's.
_CAPACITY = 256

#: The ring file's name inside the granted slot.
_FILE_NAME = "history.yaml"


def _carry_over(granted: Path, legacy: Path) -> Path:
    """The granted ring file, holding the rings that predate the grant.

    Before the plugin rode the core's grant, its rings lived at the state
    home's own ``history.yaml`` -- the file the front's own state module kept
    before the plugin existed. On the first setup after the move that file is
    renamed into the granted directory, once and only when the granted file
    does not exist yet, so rings written since are never overwritten; a file
    that cannot move stays where it is. The format and the keying are the
    same either way.
    """
    if not granted.exists() and legacy.is_file():
        with contextlib.suppress(OSError):
            legacy.replace(granted)
    return granted


class HistoryConfig(Section, frozen=True):
    """The ``history`` section.

    ``path`` relocates the ring file (default "" -- ``history.yaml`` under the
    plugin's granted storage slot, ``<state home>/history/history/``, which
    ``COCO_STATE_HOME`` relocates): ``~`` expands, a relative path walks from
    the working directory, and the file's parent directories are created on
    the first write.
    """

    path: str = ""


class History(Plugin):
    """Provides ``PromptHistory`` as ``history``: per-session input rings.

    The active session is whatever the store's lifecycle events last named.
    ``current`` reads that session's ring; ``append`` adds one submitted line
    with the adjacent-dupe collapse and the caps. Persistence is keyed on the
    session id and best-effort: a file that cannot be written never loses the
    line the user just submitted.
    """

    provides = ((PromptHistory, "history"),)
    config_spec = HistoryConfig
    stores = (StoreSlot("history"),)

    def __init__(self) -> None:
        self._ctx: Context | None = None
        #: The session whose ring ``current``/``append`` address; None means
        #: the plugin has seen no session lifecycle yet and the ring is the
        #: process's own.
        self._active: str | None = None
        #: The active session's ring in memory -- the pull-through cache for
        #: ``current``, loaded on the lifecycle events, mutated by ``append``.
        self._ring: list[str] = []
        #: Writers from the front thread, events from bus actors: one at a time.
        self._lock = threading.Lock()

    async def setup(self, ctx: Context) -> None:
        self._ctx = ctx
        ctx.provide(PromptHistory, "history", self)
        cfg = ctx.config(HistoryConfig)
        if cfg.path:
            self._file = Path(cfg.path).expanduser()
        else:
            self._file = _carry_over(
                ctx.store("history") / _FILE_NAME, ctx.state_home() / _FILE_NAME
            )
        ctx.subscribe(
            self._on_session,
            kinds=(SESSION_BEGUN, SESSION_LOADED),
            capacity=_CAPACITY,
            name="history",
        )

    async def _on_session(self, event: Event) -> None:
        """The store's lifecycle events name the active session."""
        raw = (event.detail or {}).get("id")
        if isinstance(raw, str):
            with self._lock:
                self._active = raw
                self._ring = self._read(raw)

    def current(self) -> list[str]:
        """The active session's ring, oldest first; empty when none is stored."""
        with self._lock:
            return list(self._ring)

    def append(self, line: str) -> None:
        """One submitted line into the active session's ring, with the
        adjacent-dupe collapse and the caps. One read-modify-write under the
        lock: the event that names a session could land mid-append, and the
        write must not file the line under the other id. The event's session
        and count are read under the same lock, so the report names the
        session the line was actually filed under."""
        with self._lock:
            ring = self._ring
            if not line or (ring and line == ring[-1]):
                return
            ring = ring[-(_MAX_HISTORY - 1):]
            ring.append(line)
            self._ring = ring
            if self._active is None:
                return
            self._write(self._active, ring)
            active, lines = self._active, len(ring)
        if self._ctx is not None:
            self._ctx.try_emit(
                Event(kind=HISTORY_APPENDED, detail={"session": active, "lines": str(lines)})
            )

    def _read(self, session_id: str) -> list[str]:
        """One session's ring from the file, filtered to lines."""
        ring = self._read_file().get(session_id)
        return [str(line) for line in ring if line] if isinstance(ring, list) else []

    def _read_file(self) -> dict[str, Any]:
        """The rings' mapping, or an empty one when it cannot be read."""
        try:
            raw = loads(self._file.read_text(encoding="utf-8"))
        except (OSError, YAMLTextError, UnicodeDecodeError):
            # A hand-edited history.yaml saved in another encoding reads as
            # no rings; the next append rewrites a valid file.
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, session_id: str, ring: list[str]) -> None:
        """Persist one session's ring, preserving the other sessions' rings.

        The caps hold on the whole mapping: rings not written lately drop
        out past the session bound, oldest first (the mapping keeps write
        recency order). Best-effort: an unwritable file costs the
        persistence, not the submission.
        """
        kept = [line for line in ring if line and len(line) <= _MAX_ENTRY][-_MAX_HISTORY:]
        raw = self._read_file()
        raw.pop(session_id, None)
        raw[session_id] = kept
        while len(raw) > _MAX_SESSIONS:
            raw.pop(next(iter(raw)))
        text = dumps(raw)
        with contextlib.suppress(OSError):
            atomic_write(self._file, text)
