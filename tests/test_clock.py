"""The clock plugin: the local time as a call-time note.

The hook is driven through the real machinery -- a RealContext and the pluggy
relay -- so the hookspec/implementation wiring is part of what is checked. The
clock itself is pinned per test; nothing here depends on the wall clock.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.clock import Clock

import coco.clock as clock_module

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio

SPEC = ModelSpec(id="scripted")


async def note(monkeypatch, moment: datetime) -> str | None:
    """One call's note from the real plugin with the clock pinned."""
    monkeypatch.setattr(clock_module, "_now", lambda: moment)
    async with assembly(plan_of(Clock)) as (ctx, asm):
        await asm.setup_all()
        [text] = ctx.hook.turn_notes(session=Session(id="t"), spec=SPEC, calls=())
    return text


async def test_the_note_is_the_current_local_time(monkeypatch):
    """An east-of-UTC clock renders as ISO 8601 with its offset and weekday."""
    moment = datetime(2026, 11, 11, 9, 30, 5, tzinfo=timezone(timedelta(hours=8)))

    assert (
        await note(monkeypatch, moment)
        == "Current local time: 2026-11-11T09:30:05+08:00 (Wednesday)."
    )


async def test_a_negative_offset_keeps_its_iso_offset_and_weekday(monkeypatch):
    """West-of-UTC clocks keep the sign; the weekday comes from the local date."""
    moment = datetime(2026, 11, 11, 21, 5, 0, tzinfo=timezone(timedelta(hours=-5)))

    assert (
        await note(monkeypatch, moment)
        == "Current local time: 2026-11-11T21:05:00-05:00 (Wednesday)."
    )


async def test_a_repeat_reading_in_the_same_second_is_declined(monkeypatch):
    """The first call of a turn delivers the time; the next call seeing the
    same reading returns ``None`` (which the relay drops), so no duplicate
    note rides the call and the system prompt stays untouched."""
    moment = datetime(2026, 11, 11, 9, 30, 5, tzinfo=UTC)
    monkeypatch.setattr(clock_module, "_now", lambda: moment)

    async with assembly(plan_of(Clock)) as (ctx, asm):
        await asm.setup_all()
        session = Session(id="t")
        [one] = ctx.hook.turn_notes(session=session, spec=SPEC, calls=())
        two = ctx.hook.turn_notes(session=session, spec=SPEC, calls=())

    assert one == "Current local time: 2026-11-11T09:30:05+00:00 (Wednesday)."
    assert two == []


async def test_an_advanced_clock_delivers_the_new_reading(monkeypatch):
    """The time is read in the hook, not cached: once the clock advances, the
    next call delivers the new reading."""
    first = datetime(2026, 11, 11, 9, 30, 5, tzinfo=UTC)
    second = datetime(2026, 11, 11, 9, 31, 6, tzinfo=UTC)
    moments = iter([first, second])
    monkeypatch.setattr(clock_module, "_now", lambda: next(moments))

    async with assembly(plan_of(Clock)) as (ctx, asm):
        await asm.setup_all()
        session = Session(id="t")
        [one] = ctx.hook.turn_notes(session=session, spec=SPEC, calls=())
        [two] = ctx.hook.turn_notes(session=session, spec=SPEC, calls=())

    assert "09:30:05" in one
    assert "09:31:06" in two
