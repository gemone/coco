"""The prompt-history plugin: each session's input ring, on the events.

History is its own distribution: the agent consumes the ``PromptHistory``
capability, and the plugin itself keys on the session lifecycle events the
sessions store emits -- ``SESSION_BEGUN``/``SESSION_LOADED`` name the active
session, so no drive has to tell it. With no session events at all (no
sessions plugin, an ephemeral run) the ring stays process-local and never
persists.
"""

import tempfile
import threading
from pathlib import Path
from typing import Any

import yaml
from coco.api.config import Section
from coco.api.context import Context
from coco.api.history import PromptHistory
from coco.api.models import Event
from coco.api.plugin import Plugin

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


def _history_file(home: Path, override: str) -> Path:
    """The ring store: the state home's ``history.yaml`` -- the same file, in
    the same shape, the front's own state module kept before the plugin
    existed, so existing rings carry over untouched. The state-home levers
    are the context's (``state_home``); the section's ``path`` wins over
    them."""
    if override:
        return Path(override).expanduser()
    return Path(home) / "history.yaml"


class HistoryConfig(Section, frozen=True):
    """The ``history`` section.

    ``path`` relocates the ring file (default "" -- the state home's
    ``history.yaml``): ``~`` expands, a relative path walks from the working
    directory, and the file's parent directories are created on the first
    write.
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
        self._file = _history_file(ctx.state_home(), cfg.path)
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
        write must not file the line under the other id."""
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
        if self._ctx is not None:
            self._ctx.try_emit(
                Event(kind=HISTORY_APPENDED, detail={"session": self._active, "lines": str(len(ring))})
            )

    def _read(self, session_id: str) -> list[str]:
        """One session's ring from the file, filtered to lines."""
        ring = self._read_file().get(session_id)
        return [str(line) for line in ring if line] if isinstance(ring, list) else []

    def _read_file(self) -> dict[str, Any]:
        """The rings' mapping, or an empty one when it cannot be read."""
        try:
            raw = yaml.safe_load(self._file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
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
        text = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, default_style='"')
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self._file.parent, delete=False
            ) as handle:
                handle.write(text)
                staged = handle.name
            Path(staged).replace(self._file)
        except OSError:
            pass
