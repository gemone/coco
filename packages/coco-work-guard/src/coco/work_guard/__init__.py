"""The work-guard plugin: the shipped ``turn_guard`` strategy.

A turn can stall without failing: the model repeats one tool call, a tool
returns the same output round after round, or the turn spends its whole budget
without converging. This plugin reads the loop's ``TurnSnapshot`` and answers
with the most useful verdict -- a nudge while there is still room to change
course, a stop once the same signal has survived the nudge.

Every rule reads the snapshot handed to the hook; the plugin holds only its
configuration, read once in ``setup``. It is therefore stateless across turns
and two turns never see each other's history.
"""

from __future__ import annotations

import math

from coco.api.context import Context
from coco.api.hooks import TurnSnapshot, TurnSpec, TurnVerdict, hookimpl
from coco.api.plugin import Plugin

#: Configuration defaults. Junk values fall back to these: a misconfigured
#: guard must not block the assembly, and the shipped rule set is the safe
#: answer when the section cannot be trusted.
_DEFAULT_ENABLED = True
_DEFAULT_NO_PROGRESS_NUDGE = 2
_DEFAULT_NO_PROGRESS_STOP = 3
_DEFAULT_REPEAT_NUDGE = 3
_DEFAULT_REPEAT_STOP = 5
_DEFAULT_SOFT_ROUND_RATIO = 0.8
_DEFAULT_WALL_NUDGE_SECONDS = 600.0
_DEFAULT_WALL_STOP_SECONDS = 900.0

#: One corrective message covers every trigger: the point is to change course,
#: not to explain which counter crossed its line.
_NUDGE_TEXT = (
    "You are repeating yourself or running out of budget. Change the tool, "
    "the arguments, or answer from the evidence you already have."
)


def _flag(value: object, default: bool) -> bool:
    """A boolean option; anything that is not a bool keeps the default."""
    return value if isinstance(value, bool) else default


def _count(value: object, default: int) -> int:
    """A positive whole-number option; junk keeps the default."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return default


def _seconds(value: object, default: float) -> float:
    """A finite, non-negative number; junk keeps the default."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number >= 0:
            return number
    return default


def _ratio(value: object, default: float) -> float:
    """A finite ratio in ``(0, 1]``; junk keeps the default."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and 0 < number <= 1:
            return number
    return default


class WorkGuard(Plugin):
    """Nudges a stalled turn once, then stops it if the stall persists.

    Its ``work-guard`` config section: ``enabled`` turns the whole guard off;
    ``no_progress_nudge`` and ``no_progress_stop`` bound the consecutive
    no-progress rounds; ``repeat_nudge`` and ``repeat_stop`` bound the largest
    repeat count of one ``(tool, args)`` pair; ``soft_round_ratio`` is the
    fraction of ``max_rounds`` that triggers a nudge; ``wall_nudge_seconds``
    and ``wall_stop_seconds`` bound the turn's elapsed time. Every stop rule
    fires only after a nudge, so the model always gets one chance to change
    course first.
    """

    def __init__(self) -> None:
        self._enabled = _DEFAULT_ENABLED
        self._no_progress_nudge = _DEFAULT_NO_PROGRESS_NUDGE
        self._no_progress_stop = _DEFAULT_NO_PROGRESS_STOP
        self._repeat_nudge = _DEFAULT_REPEAT_NUDGE
        self._repeat_stop = _DEFAULT_REPEAT_STOP
        self._soft_round_ratio = _DEFAULT_SOFT_ROUND_RATIO
        self._wall_nudge_seconds = _DEFAULT_WALL_NUDGE_SECONDS
        self._wall_stop_seconds = _DEFAULT_WALL_STOP_SECONDS

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        one section. The spec comes first, or the core refuses the
        implementation; the loop registers the same spec, and a repeated
        declaration is one declaration."""
        ctx.register_hookspecs(TurnSpec)
        ctx.register_hooks(self)
        section = ctx.config()
        self._enabled = _flag(section.get("enabled"), _DEFAULT_ENABLED)
        self._no_progress_nudge = _count(
            section.get("no_progress_nudge"), _DEFAULT_NO_PROGRESS_NUDGE
        )
        self._no_progress_stop = _count(
            section.get("no_progress_stop"), _DEFAULT_NO_PROGRESS_STOP
        )
        self._repeat_nudge = _count(section.get("repeat_nudge"), _DEFAULT_REPEAT_NUDGE)
        self._repeat_stop = _count(section.get("repeat_stop"), _DEFAULT_REPEAT_STOP)
        self._soft_round_ratio = _ratio(
            section.get("soft_round_ratio"), _DEFAULT_SOFT_ROUND_RATIO
        )
        self._wall_nudge_seconds = _seconds(
            section.get("wall_nudge_seconds"), _DEFAULT_WALL_NUDGE_SECONDS
        )
        self._wall_stop_seconds = _seconds(
            section.get("wall_stop_seconds"), _DEFAULT_WALL_STOP_SECONDS
        )

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """The verdict for this snapshot, or ``None`` to decline.

        Before a nudge, any stall signal asks the model to change course.
        After a nudge, the higher stop thresholds end the turn, and the
        wall-clock stop only counts when the turn also has a no-progress
        streak: time passing alone is not evidence of being stuck.
        """
        if not self._enabled:
            return None
        if snapshot.nudged:
            return self._after_nudge(snapshot)
        return self._before_nudge(snapshot)

    def _before_nudge(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """Nudge on the first stall signal; ``None`` while the turn is healthy."""
        if snapshot.no_progress_streak >= self._no_progress_nudge:
            return TurnVerdict("nudge", "no_progress", _NUDGE_TEXT)
        if snapshot.max_repeat >= self._repeat_nudge:
            return TurnVerdict("nudge", "repeat", _NUDGE_TEXT)
        if snapshot.elapsed_seconds >= self._wall_nudge_seconds and (
            snapshot.background_running == 0
        ):
            return TurnVerdict("nudge", "wall_clock", _NUDGE_TEXT)
        if snapshot.rounds >= math.ceil(snapshot.max_rounds * self._soft_round_ratio):
            return TurnVerdict("nudge", "round_budget", _NUDGE_TEXT)
        return None

    def _after_nudge(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """Stop on the higher thresholds; ``None`` when the nudge worked."""
        if snapshot.no_progress_streak >= self._no_progress_stop:
            return TurnVerdict("stop", "no_progress_stop")
        if snapshot.max_repeat >= self._repeat_stop:
            return TurnVerdict("stop", "repeat_stop")
        if snapshot.elapsed_seconds >= self._wall_stop_seconds and snapshot.no_progress_streak >= 1:
            return TurnVerdict("stop", "wall_clock_stop")
        return None
