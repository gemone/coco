"""The chat session's remembered model selection.

State is not configuration: ``state.yaml`` records what the user last chose,
and nothing in the config layer reads it. A missing, unreadable or malformed
file simply means nothing is remembered -- the menu opens and the user
chooses.
"""

import threading
from typing import Any

from coco.api.errors import CocoError
from coco.core.paths import config_home, state_file
from coco.core.yaml import read_yaml, write_yaml

_SECTION = "chat"
_KEY = "model"
_THEME_KEY = "theme"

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
    ``chat.history`` key goes with the write: the prompt rings are the history
    plugin's file now.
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


def read_theme() -> str | None:
    """The remembered terminal theme name, or ``None``."""
    section = _read().get(_SECTION)
    if not isinstance(section, dict):
        return None
    value = section.get(_THEME_KEY)
    return value if isinstance(value, str) and value else None


def write_theme(name: str | None) -> None:
    """Remember the terminal theme name, preserving ``chat.model`` and ``gui``.

    File errors reach the caller: a theme that cannot be remembered still
    applies for the running session, and the caller decides how loudly to say so.
    """
    with _lock:
        raw = _read()
        section = _section(raw)
        if name is None:
            section.pop(_THEME_KEY, None)
        else:
            section[_THEME_KEY] = name
        write_yaml(state_file(), raw)


def read_gui() -> dict[str, Any]:
    """The ``gui`` preference section (theme, window geometry), or an empty
    mapping when absent or malformed. Interface state lives beside the chat
    selection without overwriting it."""
    section = _read().get("gui")
    return dict(section) if isinstance(section, dict) else {}


def write_gui(values: dict[str, Any]) -> None:
    """Persist the ``gui`` preference section, preserving the chat section."""
    with _lock:
        raw = _read()
        if values:
            raw["gui"] = dict(values)
        else:
            raw.pop("gui", None)
        write_yaml(state_file(), raw)
