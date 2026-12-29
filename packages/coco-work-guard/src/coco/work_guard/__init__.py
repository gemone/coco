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
import shlex
from typing import Annotated

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import TurnSnapshot, TurnSpec, TurnVerdict, hookimpl
from coco.api.notices import publish_status
from coco.api.plugin import Plugin
from coco.api.shells import segments, shell_name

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

#: Programs that check work rather than produce it. A round counts as a
#: verification round only when every segment runs one of these (or changes
#: directory) and at least one runs a check.
_CHECK_PROGRAMS = frozenset(
    {"pytest", "ruff", "mypy", "pyright", "lint-imports", "eslint", "tsc", "xmllint"}
)
_NAVIGATION = frozenset({"cd", "pushd", "popd"})
_PYTHON = re.compile(r"python(?:\d+(?:\.\d+)*)?")
_CHECK_MODULES = frozenset({"pytest", "ruff", "mypy", "pyright"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")

#: Prefix options that take the following word as their value.
_ENV_VALUED = frozenset({"-u", "--unset", "-C", "--chdir"})
_SUDO_VALUED = frozenset(
    {
        "-u",
        "--user",
        "-g",
        "--group",
        "-C",
        "--chdir",
        "-p",
        "--prompt",
        "-r",
        "--role",
        "-t",
        "--type",
        "-U",
        "--other-user",
        "-T",
        "--command-timeout",
        "-D",
        "-h",
        "--host",
    }
)
_UV_RUN_VALUED = frozenset(
    {
        "--with",
        "--with-editable",
        "--with-requirements",
        "--extra",
        "--group",
        "--python",
        "-p",
        "--directory",
        "--project",
        "--package",
        "--env-file",
        "--index",
        "--default-index",
        "--index-url",
        "--extra-index-url",
        "--find-links",
        "-f",
        "--index-strategy",
        "--keyring-provider",
        "--resolution",
        "--prerelease",
        "--exclude-newer",
        "--backend",
        "--link-mode",
        "--config-file",
    }
)


def _program(word: str) -> str:
    """The executable a word names: basename, ``.exe`` dropped, casefolded."""
    return word.replace("\\", "/").rsplit("/", 1)[-1].casefold().removesuffix(".exe")


def _skip_options(
    words: list[str], index: int, valued: frozenset[str], *, assignments: bool = False
) -> int:
    """The index of the first word after leading options, ``--``, and (with
    ``assignments``) ``NAME=value`` assignments; a valued option takes the
    next word with it."""
    while index < len(words):
        word = words[index]
        if word == "--":
            return index + 1
        if assignments and _ASSIGNMENT.match(word):
            index += 1
            continue
        if not word.startswith("-") or word == "-":
            return index
        index += 1
        if "=" not in word and word in valued and index < len(words):
            index += 1
    return index


def _command_words(words: list[str]) -> list[str]:
    """``words`` from the wrapped command word on, with leading assignments
    and ``env``, ``sudo`` and ``uv run`` prefixes (and their options) removed."""
    index = 0
    while index < len(words):
        word = words[index]
        if _ASSIGNMENT.match(word):
            index += 1
        elif _program(word) == "env":
            index = _skip_options(words, index + 1, _ENV_VALUED, assignments=True)
        elif _program(word) == "sudo":
            index = _skip_options(words, index + 1, _SUDO_VALUED, assignments=True)
        elif (
            _program(word) == "uv"
            and index + 1 < len(words)
            and words[index + 1] == "run"
        ):
            index = _skip_options(words, index + 2, _UV_RUN_VALUED)
        else:
            return words[index:]
    return []


def _python_check(words: list[str]) -> bool:
    """Whether a python invocation's options select a check module via ``-m``."""
    for index, word in enumerate(words):
        if word == "-m":
            return index + 1 < len(words) and words[index + 1] in _CHECK_MODULES
        if word == "-c" or (
            word.startswith("-") and not word.startswith("--") and "c" in word[1:]
        ):
            return False
    return False


def _words(text: str) -> list[str]:
    """``text`` split into words; a truncated or unbalanced quote falls back
    to whitespace words so a long check still reads its program position."""
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _segment_kind(text: str) -> str:
    """``"check"`` for a segment that runs a checker, ``"navigation"`` for a
    directory change, and ``"other"`` for everything else."""
    words = _command_words(_words(text))
    if not words:
        return "other"
    program = _program(words[0])
    if program in _NAVIGATION:
        return "navigation"
    if program in _CHECK_PROGRAMS:
        return "check"
    if _PYTHON.fullmatch(program):
        return "check" if _python_check(words[1:]) else "other"
    if program == "node":
        return "check" if "--check" in words[1:] else "other"
    return "other"


def _verifies(command: str) -> bool:
    """Whether a command line is verification only: every segment runs a
    checker or changes directory, and at least one runs a checker."""
    kinds = [
        _segment_kind(segment.text)
        for segment in segments(command, shell=shell_name())
    ]
    return "check" in kinds and all(kind in ("check", "navigation") for kind in kinds)


class WorkGuardConfig(Section, frozen=True):
    """The ``work-guard`` section: when a stalled turn is nudged, then stopped.

    ``enabled`` (default true) turns the whole guard off. ``no_progress_nudge``
    and ``no_progress_stop`` bound the consecutive no-progress rounds (each
    at least 1; defaults 2 and 3); ``repeat_nudge`` and ``repeat_stop`` bound
    the largest repeat count of one ``(tool, args)`` pair (each at least 1;
    defaults 3 and 5). ``verify_nudge`` and ``verify_stop`` bound consecutive
    rounds whose every call is a verification command -- tests, linters, type
    checks and the like (each at least 1; defaults 4 and 8): checking once is
    work, checking round after round is a loop.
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
    """Contribute the guard's status as a generic status item, best effort."""
    try:
        await publish_status(ctx, _STATUS_ID, enabled)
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
            observation.tool == "run_command" and _verifies(observation.command)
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
