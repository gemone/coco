"""The work-guard plugin: the shipped turn guard, over synthetic snapshots.

Every rule reads the snapshot only, so most tests call the hook directly with a
hand-built ``TurnSnapshot``. The setup-time configuration is exercised through
the real machinery -- a RealContext and the pluggy relay -- because that is
where the config section is read and the extension point is declared.
"""

from typing import Any

import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.hooks import ToolObservation, TurnSnapshot, TurnVerdict
from coco.work_guard import WorkGuard

from conftest import assembly, plan_of, real_ctx


def snapshot(**overrides: Any) -> TurnSnapshot:
    """A healthy snapshot; each test names only the fields its rule reads."""
    values: dict[str, Any] = {
        "rounds": 1,
        "model_calls": 2,
        "tool_calls": 1,
        "max_rounds": 100,
        "elapsed_seconds": 0.0,
        "nudged": False,
        "no_progress_streak": 0,
        "max_repeat": 1,
        "background_running": 0,
        "observations": (),
    }
    values.update(overrides)
    return TurnSnapshot(**values)


def observation(**overrides: Any) -> ToolObservation:
    """One executed tool call, healthy unless a test says otherwise."""
    values: dict[str, Any] = {
        "tool": "run_command",
        "args_digest": "args-1",
        "result_digest": "result-1",
        "result_head": "ok",
        "repeat": False,
        "duplicate_result": False,
        "no_info": False,
        "ok": True,
    }
    values.update(overrides)
    return ToolObservation(**values)


def verdict(snap: TurnSnapshot) -> TurnVerdict | None:
    """The default guard's verdict: shipped thresholds, no configuration."""
    return WorkGuard().turn_guard(snap)


async def configured(snap: TurnSnapshot, **section: object) -> TurnVerdict | None:
    """One verdict from the real plugin over one config section."""
    app = AppConfig(plugin_config={"WorkGuard": dict(section)})
    async with assembly(plan_of(WorkGuard, config=app), config=app) as (ctx, asm):
        await asm.setup_all()
        results = ctx.hook.turn_guard(snapshot=snap)
    return results[0] if results else None


def test_verification_rounds_nudge_after_the_threshold():
    """Consecutive rounds that do nothing but check work trip the verify rule,
    which the ordinary repeat rule cannot see (the commands differ)."""
    guard = WorkGuard()
    verifying = (observation(command="pytest -q"),)
    for rounds in range(1, 4):
        assert guard.turn_guard(snapshot(rounds=rounds, observations=verifying)) is None
    result = guard.turn_guard(snapshot(rounds=4, observations=verifying))

    assert result is not None
    assert (result.action, result.reason) == ("nudge", "verify_loop")
    assert "verification" in result.text


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("python3 -c \"open('out1.txt','w').write('data')\"", None),
        ("sed -i 's/a/b/' pytest.ini", None),
        ("cat mypy.ini", None),
        ("git commit -m 'fix pytest config'", None),
        ("echo 'ruff check passed' > status.txt", None),
        ("wc -c data.bin", None),
        ("file logo.svg", None),
        ("test -f index.html && echo present", None),
        ("pytest -q", ("nudge", "verify_loop")),
        ("uv run pytest -q", ("nudge", "verify_loop")),
        ("env PYTHONPATH=. pytest -q", ("nudge", "verify_loop")),
        ("sudo pytest -q", ("nudge", "verify_loop")),
        ("cd packages && pytest -q", ("nudge", "verify_loop")),
        ("python3 -m pytest -q", ("nudge", "verify_loop")),
        ("ruff check packages tests", ("nudge", "verify_loop")),
        ("node --check index.html", ("nudge", "verify_loop")),
    ],
)
def test_verify_loop_reads_the_program_position(command: str, expected: tuple[str, str] | None):
    """Producing commands named like checks stay out of the streak; genuine
    checks and their wrappers still trip the verification nudge."""
    guard = WorkGuard()
    result = None
    for count in range(1, 6):
        result = guard.turn_guard(
            snapshot(rounds=count, observations=(observation(command=command),))
        )
        if count < 4:
            assert result is None
    if expected is None:
        assert result is None
        return
    assert result is not None
    assert (result.action, result.reason) == expected


def test_verification_rounds_stop_after_the_nudge():
    guard = WorkGuard()
    verifying = (observation(command="node --check index.html"),)
    for rounds in range(1, 8):
        guard.turn_guard(snapshot(rounds=rounds, observations=verifying))
    result = guard.turn_guard(
        snapshot(
            rounds=12,
            nudged=True,
            elapsed_seconds=300.0,
            observations=verifying,
        )
    )

    assert result is not None
    assert (result.action, result.reason) == ("stop", "verify_loop_stop")


def test_a_producing_round_resets_the_verification_streak():
    """A round that produces work breaks the streak, so a later check starts
    counting from one again."""
    guard = WorkGuard()
    verifying = (observation(command="pytest -q"),)
    for rounds in range(1, 4):
        guard.turn_guard(snapshot(rounds=rounds, observations=verifying))
    producing = (observation(tool="write_file", command=""),)

    assert guard.turn_guard(snapshot(rounds=4, observations=producing)) is None
    assert guard.turn_guard(snapshot(rounds=5, observations=verifying)) is None


def test_a_healthy_turn_gets_no_verdict():
    assert verdict(snapshot()) is None


def test_no_progress_reaches_the_nudge_threshold():
    result = verdict(snapshot(no_progress_streak=2))

    assert result is not None
    assert (result.action, result.reason) == ("nudge", "no_progress")
    assert "Change the tool" in result.text
    assert "evidence" in result.text


def test_repeats_reach_the_nudge_threshold():
    result = verdict(snapshot(max_repeat=3))

    assert result is not None
    assert (result.action, result.reason) == ("nudge", "repeat")


def test_wall_clock_reaches_the_nudge_threshold():
    result = verdict(snapshot(elapsed_seconds=600.0))

    assert result is not None
    assert (result.action, result.reason) == ("nudge", "wall_clock")


def test_a_running_background_job_suppresses_the_wall_clock_nudge():
    """Waiting on a background job is work, not stalling."""
    assert verdict(snapshot(elapsed_seconds=600.0, background_running=1)) is None


def test_the_round_budget_nudges_at_the_soft_limit():
    """Ten rounds at the 0.8 default means a nudge at round eight, not before."""
    result = verdict(snapshot(max_rounds=10, rounds=8))

    assert result is not None
    assert (result.action, result.reason) == ("nudge", "round_budget")
    assert verdict(snapshot(max_rounds=10, rounds=7)) is None


def test_an_existing_nudge_suppresses_the_nudge_rules():
    """Every nudge signal is present, but the turn was already nudged: the
    guard waits for the higher stop thresholds."""
    snap = snapshot(
        nudged=True, no_progress_streak=2, max_repeat=4, elapsed_seconds=700.0
    )

    assert verdict(snap) is None


def test_no_progress_stop_after_the_nudge():
    result = verdict(
        snapshot(nudged=True, no_progress_streak=3, rounds=12, elapsed_seconds=300.0)
    )

    assert result is not None
    assert (result.action, result.reason) == ("stop", "no_progress_stop")


def test_the_exploration_stops_wait_for_the_floor():
    """A stall signal before the floor asks the model to change course; the
    stop lands only once the turn has had room to explore."""
    below = snapshot(nudged=True, no_progress_streak=3, rounds=5, elapsed_seconds=100.0)
    at_rounds = snapshot(
        nudged=True, no_progress_streak=3, rounds=12, elapsed_seconds=100.0
    )

    assert verdict(below) is None
    assert verdict(at_rounds) is None, "time and rounds are both part of the floor"


def test_repeat_stop_after_the_nudge():
    result = verdict(snapshot(nudged=True, max_repeat=5))

    assert result is not None
    assert (result.action, result.reason) == ("stop", "repeat_stop")


def test_wall_clock_stop_needs_a_no_progress_streak():
    """Time past the stop bound alone does not end the turn; a turn making
    progress may run long."""
    assert verdict(snapshot(nudged=True, elapsed_seconds=1_000.0)) is None


def test_wall_clock_stop_after_the_nudge():
    result = verdict(snapshot(nudged=True, elapsed_seconds=900.0, no_progress_streak=1))

    assert result is not None
    assert (result.action, result.reason) == ("stop", "wall_clock_stop")


def test_observations_do_not_change_the_verdict():
    """The rules are counters; the observation payload may be empty or full."""
    observations = (
        observation(),
        observation(repeat=True, duplicate_result=True, no_info=True, ok=False),
    )

    assert verdict(snapshot(observations=observations)) is None
    result = verdict(snapshot(observations=observations, no_progress_streak=2))
    assert result is not None
    assert result.reason == "no_progress"


@pytest.mark.anyio
async def test_disabled_config_declines_every_snapshot():
    assert await configured(snapshot(no_progress_streak=10), enabled=False) is None


@pytest.mark.anyio
async def test_a_configured_threshold_replaces_the_default():
    result = await configured(snapshot(no_progress_streak=2), no_progress_nudge=5)

    assert result is None


@pytest.mark.anyio
async def test_zero_wall_bounds_disable_the_wall_rules():
    """``0`` disables a bound: no nudge and no stop however long the turn runs."""
    section = {"wall_nudge_seconds": 0, "wall_stop_seconds": 0}
    assert await configured(snapshot(elapsed_seconds=1_000_000.0), **section) is None
    stalled = snapshot(nudged=True, elapsed_seconds=1_000_000.0, no_progress_streak=1)
    assert await configured(stalled, **section) is None


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"no_progress_nudge": "lots"}, "$.no_progress_nudge"),
        ({"no_progress_nudge": 0}, "$.no_progress_nudge"),
        ({"repeat_stop": True}, "$.repeat_stop"),
        ({"enabled": "yes"}, "$.enabled"),
        ({"soft_round_ratio": 1.5}, "$.soft_round_ratio"),
        ({"soft_round_ratio": 0}, "$.soft_round_ratio"),
        ({"wall_stop_seconds": -1}, "$.wall_stop_seconds"),
    ],
    ids=[
        "threshold-as-word",
        "threshold-under-one",
        "bool-as-number",
        "switch-as-word",
        "ratio-above-one",
        "ratio-zero",
        "negative-seconds",
    ],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``WorkGuardConfig`` before any setup: a
    threshold below 1, a ratio outside (0, 1], a negative time or a value of
    the wrong kind names the plugin and the field -- where the guard used to
    keep its shipped value and assemble anyway."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(WorkGuard, config=AppConfig(plugin_config={"WorkGuard": section}))

    assert "plugin 'WorkGuard' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


@pytest.mark.anyio
async def test_a_numeric_string_lands_in_its_field():
    """A numeric string converts, as in every declared section: the shipped
    thresholds read the same from YAML and from a quoted value."""
    result = await configured(snapshot(no_progress_streak=2), no_progress_nudge="5")

    assert result is None


@pytest.mark.anyio
async def test_setup_registers_the_turn_spec():
    """The hook fires through the relay: the spec was declared before the
    implementation, or registration would have been refused."""
    result = await configured(snapshot(max_repeat=3))

    assert result is not None
    assert (result.action, result.reason) == ("nudge", "repeat")
