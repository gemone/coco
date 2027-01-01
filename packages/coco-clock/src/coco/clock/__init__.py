"""The clock plugin: the current local time as a call-time note.

The model has no clock of its own, and a conversation outlives any one call:
turns span tool rounds and sessions resume days later. This plugin delivers
the time through ``TurnNotesSpec.turn_notes``: the loop consults it before
every model call of a turn and stages the returned text on that call alone as
a user-role message. The system prompt stays byte-identical across turns and
tool rounds, so a prompt cache keeps its prefix, while the model still sees
the time it is acting at.

A reading is delivered only when it differs from the last one delivered to
that session: the first call of a turn carries the time, and repeated calls in
the same second return ``None``. The reading is taken in the hook, never cached
in ``setup``, so every delivered time reflects the call it is attached to. The
note never reaches the ledger or the session store.
"""

from collections.abc import Sequence
from datetime import datetime

from coco.api.context import Context
from coco.api.hooks import RoundCall, TurnNotesSpec, hookimpl
from coco.api.models import Session
from coco.api.plugin import Plugin
from coco.api.provider import ModelSpec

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
    """Provides the current local time as a ``turn_notes`` note.

    No configuration. The only state is, per session, the reading last
    delivered, so the same reading is not sent on consecutive calls. Profiles
    list it as ``clock``; the hook is consulted before every model call.
    """

    def __init__(self) -> None:
        self._delivered: dict[str, str] = {}

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, spec first."""
        ctx.register_hookspecs(TurnNotesSpec)
        ctx.register_hooks(self)

    @hookimpl
    def turn_notes(
        self, session: Session, spec: ModelSpec, calls: Sequence[RoundCall]
    ) -> str | None:
        """The call's note: the local time, ISO 8601, with its weekday.

        ``spec`` and ``calls`` are the hook's shared inputs; the clock needs
        neither. The time is read here, not in ``setup``, so every delivered
        reading reflects the call it is attached to. ``None`` when the reading
        matches the last one delivered to this session.
        """
        now = _now()
        reading = (
            f"Current local time: {now.isoformat(timespec='seconds')} "
            f"({_WEEKDAYS[now.weekday()]})."
        )
        if self._delivered.get(session.id) == reading:
            return None
        self._delivered[session.id] = reading
        return reading
