"""The clock plugin: the local time as a per-turn system-context fragment.

The hook is driven through the real machinery -- a RealContext and the pluggy
relay -- so the hookspec/implementation wiring is part of what is checked. The
clock itself is pinned per test; nothing here depends on the wall clock.
"""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from coco.api.models import Session
from coco.clock import Clock

import coco.clock as clock_module

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio


async def fragment(monkeypatch, moment: datetime) -> str:
    """One turn's fragment from the real plugin with the clock pinned."""
    monkeypatch.setattr(clock_module, "_now", lambda: moment)
    async with assembly(plan_of(Clock)) as (ctx, asm):
        await asm.setup_all()
        [text] = ctx.hook.system_context(root=Path.cwd(), session=Session(id="t"))
    return text


async def test_the_fragment_is_the_current_local_time(monkeypatch):
    """An east-of-UTC clock renders as ISO 8601 with its offset and weekday."""
    moment = datetime(2026, 11, 11, 9, 30, 5, tzinfo=timezone(timedelta(hours=8)))

    assert (
        await fragment(monkeypatch, moment)
        == "Current local time: 2026-11-11T09:30:05+08:00 (Wednesday)."
    )


async def test_a_negative_offset_keeps_its_iso_offset_and_weekday(monkeypatch):
    """West-of-UTC clocks keep the sign; the weekday comes from the local date."""
    moment = datetime(2026, 11, 11, 21, 5, 0, tzinfo=timezone(timedelta(hours=-5)))

    assert (
        await fragment(monkeypatch, moment)
        == "Current local time: 2026-11-11T21:05:00-05:00 (Wednesday)."
    )


async def test_every_turn_reads_the_clock_again(monkeypatch):
    """The time is read in the hook, not in setup: two turns see two moments."""
    first = datetime(2026, 11, 11, 9, 30, 5, tzinfo=UTC)
    second = datetime(2026, 11, 11, 9, 31, 6, tzinfo=UTC)
    moments = iter([first, second])
    monkeypatch.setattr(clock_module, "_now", lambda: next(moments))

    async with assembly(plan_of(Clock)) as (ctx, asm):
        await asm.setup_all()
        session = Session(id="t")
        [one] = ctx.hook.system_context(root=Path.cwd(), session=session)
        [two] = ctx.hook.system_context(root=Path.cwd(), session=session)

    assert "09:30:05" in one
    assert "09:31:06" in two
