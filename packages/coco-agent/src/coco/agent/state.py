"""The chat session's remembered model selection and prompt history.

State is not configuration: ``state.yaml`` records what the user last chose
and typed, and nothing in the config layer reads it. A missing, unreadable or
malformed file simply means nothing is remembered -- the menu opens and the
user chooses, the history starts empty.
"""

import threading
from collections.abc import Sequence
from typing import Any

from coco.api.errors import CocoError
from coco.core.paths import config_home, history_file, state_file
from coco.core.yaml import read_yaml, write_yaml

_SECTION = "chat"
_KEY = "model"

#: The prompt ring's bounds per session, and the longest line worth storing: a
#: pasted document stays in the session's ring but never lands in the file.
#: The file keeps a bounded set of sessions' rings; rings not written lately
#: drop out, oldest first.
_MAX_HISTORY = 100
_MAX_ENTRY = 2_000
_MAX_SESSIONS = 16

#: Writers run on different threads -- the front appends a prompt while the
#: drive remembers a model switch -- so one read-modify-write at a time keeps
#: them from dropping each other's section.
_lock = threading.Lock()


def _read() -> dict[str, Any]:
    """The state file's content, or an empty mapping when it cannot be read."""
    _migrate()
    try:
        return read_yaml(state_file(), what="state")
    except (CocoError, OSError):
        return {}


def _migrate() -> None:
    """Move a pre-state-home state file into the state home, once.

    ``state.yaml`` used to live beside the configuration; the first read
    after this change relocates it, selection and history intact. The move
    is best effort: a file that cannot be copied or removed stays where it
    is, and the front keeps reading it until a write lands in the new home.
    """
    new = state_file()
    old = config_home() / "state.yaml"
    if old == new or new.exists() or not old.exists():
        return
    try:
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_bytes(old.read_bytes())
        old.unlink()
    except OSError:
        pass


def _section(raw: dict[str, Any]) -> dict[str, Any]:
    """The ``chat`` section, created in ``raw`` when absent or malformed."""
    section = raw.get(_SECTION)
    if not isinstance(section, dict):
        section = {}
        raw[_SECTION] = section
    return section


def read_selection() -> str | None:
    """The remembered ``provider/model`` selection, or ``None``."""
    section = _read().get(_SECTION)
    if not isinstance(section, dict):
        return None
    value = section.get(_KEY)
    return value if isinstance(value, str) and value else None


def write_selection(selection: str | None) -> None:
    """Remember one selection, preserving sections this module does not own.

    File errors reach the caller: a switch that cannot be remembered still
    happened, and the caller decides how loudly to say so. The legacy
    ``chat.history`` key goes with the write: the prompt rings moved to their
    own file, keyed by session.
    """
    with _lock:
        raw = _read()
        section = _section(raw)
        section.pop("history", None)  # the legacy key; rings live in history.yaml now
        if selection is None:
            section.pop(_KEY, None)
        else:
            section[_KEY] = selection
        write_yaml(state_file(), raw)


def _read_history_file() -> dict[str, Any]:
    """The per-session rings' mapping, or an empty one when it cannot be read."""
    try:
        raw = read_yaml(history_file(), what="prompt history")
    except (CocoError, OSError):
        return {}
    return {key: value for key, value in raw.items() if isinstance(value, list)}


def read_session_history(session_id: str) -> list[str]:
    """One session's prompt ring, oldest first; empty when none is stored."""
    ring = _read_history_file().get(session_id)
    if not isinstance(ring, list):
        return []
    return [line for line in ring if isinstance(line, str)]


def write_session_history(session_id: str, lines: Sequence[str]) -> None:
    """Persist one session's ring, preserving the other sessions' rings.

    The last ``_MAX_HISTORY`` limits each ring and a line longer than
    ``_MAX_ENTRY`` is dropped -- pasted documents do not belong in the file.
    Past the session bound the rings not written lately drop out, oldest
    first. File errors reach the caller, which treats persistence as
    best-effort.
    """
    kept = [line for line in lines if line and len(line) <= _MAX_ENTRY][-_MAX_HISTORY:]
    with _lock:
        raw = _read_history_file()
        raw.pop(session_id, None)
        raw[session_id] = kept  # re-inserted last: the file keeps write recency order
        while len(raw) > _MAX_SESSIONS:
            raw.pop(next(iter(raw)))
        write_yaml(history_file(), raw)
