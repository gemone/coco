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
import re
from typing import Annotated

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import TurnSnapshot, TurnSpec, TurnVerdict, hookimpl
from coco.api.plugin import Plugin
from coco.api.resources import ResourceIntent

#: One corrective message covers every trigger: the point is to change course,
#: not to explain which counter crossed its line.
_NUDGE_TEXT = (
    "You are repeating yourself or running out of budget. Change the tool, "
    "the arguments, or answer from the evidence you already have."
)

#: What the verification-loop nudge asks for: checking is work, re-checking is
#: not.
_VERIFY_NUDGE = (
    "You have spent consecutive rounds running verification commands. If the "
    "checks pass, stop verifying and report the result; if they fail, fix the "
    "cause instead of running the same checks again."
)

#: Commands that check work rather than produce it. A round counts as a
#: verification round only when every call in it is one of these.
_VERIFY = re.compile(
    r"\b(?:pytest|ruff|pyright|lint-imports|mypy|tsc|eslint|xmllint|"
    r"node\s+--check|node\s+-e|python3?\s+-c|"
    r"grep\s+-[a-z]*c|grep\s+.*?(?:canvas|requestAnimationFrame|</html>)|"
    r"wc\s+-c|file\s+\S+\.(?:html|svg)|test\s+\S+)\b",
    re.IGNORECASE,
)


class WorkGuardConfig(Section, frozen=True):
    """The ``work-guard`` section: when a stalled turn is nudged, then stopped.

    ``enabled`` (default true) turns the whole guard off. ``no_progress_nudge``
    and ``no_progress_stop`` bound the consecutive no-progress rounds (each
    at least 1; defaults 2 and 3); ``repeat_nudge`` and ``repeat_stop`` bound
    the largest repeat count of one ``(tool, args)`` pair (each at least 1;
    defaults 3 and 5). ``verify_nudge`` and ``verify_stop`` bound consecutive
    rounds whose every call is a verification command -- tests, linters, type
    checks, parse/check greps and the like (each at least 1; defaults 4 and
    8): checking once is work, checking round after round is a loop.
    ``soft_round_ratio`` is the fraction of the turn's
    ``max_rounds`` that triggers a nudge (greater than 0 and at most 1;
    default 0.8). ``wall_nudge_seconds`` and ``wall_stop_seconds`` bound the
    turn's elapsed time in seconds (each at least 0; defaults 600 and 900).
    ``min_stop_seconds`` and ``min_stop_rounds`` (each at least 0; defaults
    300 and 12) are the floor a stall stop waits for: a turn with fewer
    rounds or less elapsed time gets the nudge only, so an exploring model
    is never ended before it has had room to change course. ``0`` disables
    a bound. The repeat stop is not gated: the same call repeated is
    deterministic evidence, not exploration.

    Every stop rule fires only after a nudge, so the model always gets one
    chance to change course first; the wall-clock stop also needs a
    no-progress streak, and a background job running suppresses the
    wall-clock nudge.
    """

    enabled: bool = True
    no_progress_nudge: Annotated[int, msgspec.Meta(ge=1)] = 2
    no_progress_stop: Annotated[int, msgspec.Meta(ge=1)] = 3
    repeat_nudge: Annotated[int, msgspec.Meta(ge=1)] = 3
    repeat_stop: Annotated[int, msgspec.Meta(ge=1)] = 5
    verify_nudge: Annotated[int, msgspec.Meta(ge=1)] = 4
    verify_stop: Annotated[int, msgspec.Meta(ge=1)] = 8
    soft_round_ratio: Annotated[float, msgspec.Meta(gt=0, le=1)] = 0.8
    wall_nudge_seconds: Annotated[float, msgspec.Meta(ge=0)] = 600.0
    wall_stop_seconds: Annotated[float, msgspec.Meta(ge=0)] = 900.0
    min_stop_seconds: Annotated[float, msgspec.Meta(ge=0)] = 300.0
    min_stop_rounds: Annotated[int, msgspec.Meta(ge=0)] = 12


_STATUS_ID = "work-guard"


async def _publish_status(ctx: Context, enabled: bool) -> None:
    """Contribute the guard's status as a generic status item."""
    apply = getattr(ctx, "apply_resource_intent", None)
    if apply is None:
        return
    spec = {
        "id": _STATUS_ID,
        "label": "work-guard",
        "value": "on" if enabled else "off",
        "tone": "accent" if enabled else "muted",
        "slot": "badge",
        "order": 11,
    }
    try:
        reply = await apply(
            ResourceIntent(
                op="create", kind="core/StatusItem", name=_STATUS_ID, spec=spec
            )
        )
        if reply.ok:
            return
        api = getattr(ctx, "resources", None)
        current = api.get("core/StatusItem", "", _STATUS_ID) if api is not None else None
        if current is not None and dict(current.spec) != spec:
            await apply(
                ResourceIntent(
                    op="patch",
                    kind="core/StatusItem",
                    name=_STATUS_ID,
                    spec=spec,
                    resource_version=current.metadata.resource_version,
                )
            )
    except Exception:
        return


class WorkGuard(Plugin):
    """Nudges a stalled turn once, then stops it if the stall persists.

    Its ``work-guard`` config section is ``WorkGuardConfig``, whose docstring
    says what each threshold does. Bare construction keeps the struct's
    defaults, so the guard answers before setup exactly as it does after.
    """

    config_spec = WorkGuardConfig

    def __init__(self) -> None:
        self._cfg = WorkGuardConfig()
        #: Consecutive rounds that were nothing but verification commands.
        self._verify_streak = 0

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        one section. The spec comes first, or the core refuses the
        implementation; the loop registers the same spec, and a repeated
        declaration is one declaration."""
        ctx.register_hookspecs(TurnSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(WorkGuardConfig)
        await _publish_status(ctx, self._cfg.enabled)

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """The verdict for this snapshot, or ``None`` to decline.

        Before a nudge, any stall signal asks the model to change course.
        After a nudge, the higher stop thresholds end the turn, and the
        wall-clock stop only counts when the turn also has a no-progress
        streak: time passing alone is not evidence of being stuck.
        """
        if not self._cfg.enabled:
            return None
        self._track_verification(snapshot)
        if snapshot.nudged:
            return self._after_nudge(snapshot)
        return self._before_nudge(snapshot)

    def _track_verification(self, snapshot: TurnSnapshot) -> None:
        """Advance the consecutive verification-round streak.

        A round counts when it has observations and every one is a
        ``run_command`` whose command reads as a check. A new turn's first
        round resets the streak, and a producing round breaks it.
        """
        if snapshot.rounds <= 1:
            self._verify_streak = 0
        verifying = bool(snapshot.observations) and all(
            observation.tool == "run_command" and _VERIFY.search(observation.command)
            for observation in snapshot.observations
        )
        self._verify_streak = self._verify_streak + 1 if verifying else 0

    def _before_nudge(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """Nudge on the first stall signal; ``None`` while the turn is healthy."""
        if snapshot.no_progress_streak >= self._cfg.no_progress_nudge:
            return TurnVerdict("nudge", "no_progress", _NUDGE_TEXT)
        if snapshot.max_repeat >= self._cfg.repeat_nudge:
            return TurnVerdict("nudge", "repeat", _NUDGE_TEXT)
        if self._verify_streak >= self._cfg.verify_nudge:
            return TurnVerdict("nudge", "verify_loop", _VERIFY_NUDGE)
        if self._cfg.wall_nudge_seconds > 0 and (
            snapshot.elapsed_seconds >= self._cfg.wall_nudge_seconds
        ) and (
            snapshot.background_running == 0
        ):
            return TurnVerdict("nudge", "wall_clock", _NUDGE_TEXT)
        if snapshot.rounds >= math.ceil(snapshot.max_rounds * self._cfg.soft_round_ratio):
            return TurnVerdict("nudge", "round_budget", _NUDGE_TEXT)
        return None

    def _after_nudge(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """Stop on the higher thresholds; ``None`` when the nudge worked.

        The exploration stops -- no progress and a verification loop -- wait
        for the floor: below ``min_stop_rounds`` or ``min_stop_seconds`` the
        turn keeps the nudge alone, giving a slow model room to change
        course. The repeat stop and the wall-clock stop carry their own
        evidence and are not gated.
        """
        floor = (
            snapshot.rounds >= self._cfg.min_stop_rounds
            and snapshot.elapsed_seconds >= self._cfg.min_stop_seconds
        )
        if floor and snapshot.no_progress_streak >= self._cfg.no_progress_stop:
            return TurnVerdict("stop", "no_progress_stop")
        if snapshot.max_repeat >= self._cfg.repeat_stop:
            return TurnVerdict("stop", "repeat_stop")
        if floor and self._verify_streak >= self._cfg.verify_stop:
            return TurnVerdict("stop", "verify_loop_stop")
        if (
            self._cfg.wall_stop_seconds > 0
            and snapshot.elapsed_seconds >= self._cfg.wall_stop_seconds
            and snapshot.no_progress_streak >= 1
        ):
            return TurnVerdict("stop", "wall_clock_stop")
        return None
