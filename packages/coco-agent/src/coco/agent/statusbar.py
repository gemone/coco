"""The terminal front's status-bar layout: defaults, and ``status.yaml`` overrides.

The bar composes named segments; the file names which ride each side and in
what order. Like ``keymap.yaml``: the file absent means the defaults, and a
malformed or unknown entry is reported and ignored rather than keeping the
front from starting.
"""

from collections.abc import Mapping
from pathlib import Path

from coco.api.errors import CocoError
from coco.core.paths import status_file
from coco.core.yaml import read_yaml

#: The segment catalogue. ``model`` is the provider/model label, ``review``
#: the auto-review badge, ``ctx`` the last call's input tokens (the context
#: size), ``state`` the turn state.
SEGMENTS = ("model", "review", "ctx", "tok", "state")

#: The shipped layout: identity and review on the left, context size, the
#: session's token total and the turn state on the right.
DEFAULTS: tuple[tuple[str, ...], tuple[str, ...]] = (
    ("model", "review"),
    ("ctx", "tok", "state"),
)

#: The file's two sides; a side absent from the file keeps its default.
SIDES = ("left", "right")


def read(
    path: Path | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Both sides' segment lists and the problems found in ``status.yaml``.

    A missing file is the defaults. An unreadable or malformed file is one
    problem and the defaults; an unknown segment name costs its entry, not
    the front.
    """
    path = path or status_file()
    try:
        raw = read_yaml(path, what="status")
    except (CocoError, OSError) as exc:
        return *DEFAULTS, (f"cannot read {path}: {exc}",)
    left, right, problems = parse(raw)
    return left, right, problems


def parse(
    raw: object,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Validate the file's mapping, answering the layout and the problems."""
    if raw is None:
        return *DEFAULTS, ()
    if not isinstance(raw, Mapping):
        return *DEFAULTS, ("status: the file must be a table of left/right -> segments",)
    problems: list[str] = []
    left = _side(raw.get("left"), "left", problems)
    right = _side(raw.get("right"), "right", problems)
    return left, right, tuple(problems)


def _side(
    value: object, name: str, problems: list[str]
) -> tuple[str, ...]:
    """One side's segments: default when the file omits the key."""
    default = DEFAULTS[0 if name == "left" else 1]
    if value is None:
        return default
    if not isinstance(value, (list, tuple)):
        problems.append(f"status: {name} must be a list of segment names")
        return default
    kept = []
    for item in value:
        if not isinstance(item, str) or item.strip() not in SEGMENTS:
            problems.append(f"status: unknown segment {item!r}")
            continue
        kept.append(item.strip())
    return tuple(kept)
