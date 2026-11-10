"""The clock plugin: the current local time as a system-context fragment.

The model has no clock of its own, and a conversation outlives any one call:
turns span tool rounds and sessions resume days later. This plugin contributes
one fragment per turn -- the system prompt is rebuilt each turn, so the time is
read then, never cached at startup. The fragment enters ``ModelSpec.system``
only: it is not a session message and nothing persists it.
"""

from datetime import datetime
from pathlib import Path

from coco.api.context import Context
from coco.api.hooks import SystemSpec, hookimpl
from coco.api.models import Session
from coco.api.plugin import Plugin

#: Locale-independent weekday names: the prompt is English, and ``%A`` varies
#: with the process locale.
_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _now() -> datetime:
    """The local clock, timezone-aware; a function so tests can pin it."""
    return datetime.now().astimezone()


class Clock(Plugin):
    """Provides the current local time as a ``system_context`` fragment.

    No configuration and no state: the clock is the machine's, and the hook
    reads it per turn. Profiles list it as ``clock``, ahead of ``context`` so
    the base prompt is delivered first and the time follows.
    """

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, spec first."""
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)

    @hookimpl
    def system_context(self, root: Path, session: Session) -> str:
        """The turn's fragment: the local time, ISO 8601, with its weekday.

        ``root`` and ``session`` are the hook's shared inputs; the clock needs
        neither. The time is read here, not in ``setup``, so every turn sees
        the moment it begins.
        """
        now = _now()
        return (
            f"Current local time: {now.isoformat(timespec='seconds')} "
            f"({_WEEKDAYS[now.weekday()]})."
        )
