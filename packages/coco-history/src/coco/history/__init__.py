"""The prompt-history plugin: each session's input ring, on the events.

History is its own distribution: the agent consumes the ``PromptHistory``
capability, and the plugin itself keys on the session lifecycle events the
sessions store emits -- ``SESSION_BEGUN``/``SESSION_LOADED`` name the active
session, so no drive has to tell it. With no session events at all (no
sessions plugin, an ephemeral run) the ring stays process-local and never
persists.
"""

import contextlib
import os
import threading
from pathlib import Path
from platformdirs import PlatformDirs
from typing import Any

import yaml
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


def _history_file(override: str = "") -> Path:
    """The ring store: the state home's ``history.yaml`` -- the same file, in
    the same shape, the front's own state module kept before the plugin
    existed, so existing rings carry over untouched.

    The state-home levers are the core's: ``COCO_STATE_HOME`` relocates it,
    an explicit ``COCO_CONFIG_HOME`` keeps the file beside the configuration
    (which is what keeps a hermetic run off the real user's state), and bare
    ``platformdirs`` is the last resort. The section's ``path`` wins over
    all three."""
    if override:
        return Path(override).expanduser()
    env_state = os.environ.get("COCO_STATE_HOME")
    if env_state:
        return Path(env_state).expanduser() / "history.yaml"
    env_config = os.environ.get("COCO_CONFIG_HOME")
    if env_config:
        return Path(env_config).expanduser() / "history.yaml"
    return Path(PlatformDirs(appname="coco", appauthor=False).user_state_dir) / "history.yaml"


class History(Plugin):
    """Provides ``PromptHistory`` as ``history``: per-session input rings.

    The active session is whatever the store's lifecycle events last named.
    ``current`` reads that session's ring; ``append`` adds one submitted line
    with the adjacent-dupe collapse and the caps. Persistence is keyed on the
    session id and best-effort: a file that cannot be written never loses the
    line the user just submitted.
    """

    provides = ((PromptHistory, "history"),)

    def __init__(self) -> None:
        self._ctx: Context | None = None
        #: The session whose ring ``current``/``append`` address; None means
        #: the plugin has seen no session lifecycle yet and the ring is the
        #: process's own.
        self._active: str | None = None
        #: The process-local ring for the no-session-events case.
        self._local: list[str] = []
        #: Writers from the front thread, events from bus actors: one at a time.
        self._lock = threading.Lock()
        self._file = _history_file()

    async def setup(self, ctx: Context) -> None:
        self._ctx = ctx
        ctx.provide(PromptHistory, "history", self)
        self._file = _history_file(str(ctx.config().get("path", "")))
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

    def current(self) -> list[str]:
        """The active session's ring, oldest first; empty when none is stored."""
        with self._lock:
            if self._active is None:
                return list(self._local)
            return self._read(self._active)

    def append(self, line: str) -> None:
        """One submitted line into the active session's ring, with the
        adjacent-dupe collapse and the caps."""
        with self._lock:
            ring = self._local if self._active is None else self._read(self._active)
            if not line or (ring and line == ring[-1]):
                return
            ring = ring[-(_MAX_HISTORY - 1):]
            ring.append(line)
            if self._active is None:
                self._local = ring
                return
            session_id = self._active
        self._write(session_id, ring)
        self._emit_appended(session_id, len(ring))

    def _emit_appended(self, session_id: str, lines: int) -> None:
        """The append as an event, best-effort: a bus that refuses must not
        disturb the submission."""
        if self._ctx is None:
            return
        with contextlib.suppress(Exception):
            self._ctx.emit(
                Event(
                    kind=HISTORY_APPENDED,
                    detail={"session": session_id, "lines": str(lines)},
                )
            )

    def _read(self, session_id: str) -> list[str]:
        """One session's ring from the file, filtered to lines."""
        ring = self._read_file().get(session_id)
        return [line for line in ring if isinstance(line, str)] if isinstance(ring, list) else []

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
        with self._lock:
            raw = self._read_file()
            raw.pop(session_id, None)
            raw[session_id] = kept
            while len(raw) > _MAX_SESSIONS:
                raw.pop(next(iter(raw)))
            try:
                self._file.parent.mkdir(parents=True, exist_ok=True)
                self._file.write_text(
                    yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
                )
            except OSError:
                pass
