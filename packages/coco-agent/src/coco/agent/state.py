"""The chat session's remembered model selection.

State is not configuration: ``state.yaml`` records what the user last chose,
and nothing in the config layer reads it. A missing, unreadable or malformed
file simply means no remembered selection -- the menu opens and the user
chooses.
"""

from coco.api.errors import CocoError
from coco.core.paths import state_file
from coco.core.yaml import read_yaml, write_yaml

_SECTION = "chat"
_KEY = "model"


def read_selection() -> str | None:
    """The remembered ``provider/model`` selection, or ``None``."""
    try:
        raw = read_yaml(state_file(), what="state")
    except (CocoError, OSError):
        return None
    section = raw.get(_SECTION)
    if not isinstance(section, dict):
        return None
    value = section.get(_KEY)
    return value if isinstance(value, str) and value else None


def write_selection(selection: str | None) -> None:
    """Remember one selection, preserving sections this module does not own.

    File errors reach the caller: a switch that cannot be remembered still
    happened, and the caller decides how loudly to say so.
    """
    try:
        raw = read_yaml(state_file(), what="state")
    except (CocoError, OSError):
        raw = {}
    section = raw.get(_SECTION)
    if not isinstance(section, dict):
        section = {}
        raw[_SECTION] = section
    if selection is None:
        section.pop(_KEY, None)
    else:
        section[_KEY] = selection
    write_yaml(state_file(), raw)
