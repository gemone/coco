"""The trace recorder: every bus event, one append-only JSON line each.

The plugin is driven through the real bus and the real context, so what is
checked is the delivery contract -- subscription, ordering per trace, teardown
-- not a hand-called handler. Timestamps are the recorder's own wall clock and
are checked for shape, never pinned.
"""

import json
from datetime import datetime
from pathlib import Path

import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.models import Event, EventKind
from coco.core.bus import EventBus
from coco.trace import Trace

from conftest import assembly, plan_of, real_ctx

pytestmark = pytest.mark.anyio


def _config(path: Path, **extra: object) -> AppConfig:
    """The plugin's section is keyed by its entry-point key, which the test
    plan names after the class."""
    return AppConfig(plugin_config={"Trace": {"path": str(path), **extra}})


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_every_event_lands_as_one_json_line(tmp_path):
    """A turn's events arrive in emission order, with the bus fields and the
    producer's detail passed through unchanged."""
    path = tmp_path / "nested" / "events.jsonl"
    events = [
        Event(kind=EventKind.TURN_STARTED, trace_id="t"),
        Event(
            kind=EventKind.TOOL_STARTED,
            trace_id="t",
            detail={"tool": "read_file", "args": '{"path": "a.py"}'},
        ),
        Event(
            kind=EventKind.TOOL_FINISHED,
            trace_id="t",
            detail={"tool": "read_file", "result": "print(1)"},
        ),
        Event(kind=EventKind.TURN_FINISHED, trace_id="t", detail={"reply": "done"}),
    ]

    bus = EventBus()
    async with assembly(plan_of(Trace, config=_config(path)), bus=bus, config=_config(path)) as (ctx, asm):
        await asm.setup_all()
        for event in events:
            ctx.emit(event)
        await bus.drain()
        await asm.rollback()

    records = _lines(path)
    assert [record["seq"] for record in records] == [1, 2, 3, 4]
    assert [record["kind"] for record in records] == [
        "turn.started",
        "tool.started",
        "tool.finished",
        "turn.finished",
    ]
    assert all(record["trace_id"] == "t" for record in records)
    assert all(
        set(record) == {"ts", "seq", "trace_id", "kind", "detail"} for record in records
    )
    assert records[0]["detail"] is None
    assert records[1]["detail"] == {"tool": "read_file", "args": '{"path": "a.py"}'}
    assert records[3]["detail"] == {"reply": "done"}
    for record in records:
        stamp = datetime.fromisoformat(record["ts"])
        assert stamp.tzinfo is not None, "ts must carry its UTC offset"


async def test_inert_without_a_usable_path():
    """No section, or an empty or blank ``path``, means no subscription and
    no file: a context without a bus would refuse a subscription, so reaching
    the end proves none was made."""
    for section in ({}, {"path": ""}, {"path": "   "}):
        trace = Trace()
        ctx = real_ctx(Trace, config=AppConfig(plugin_config={"Trace": section}))
        with ctx.installing("Trace"):
            await trace.setup(ctx)
        assert trace._path is None
        assert trace._out is None
        await trace.teardown()


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"path": 7}, "$.path"),
        ({"path": "events.jsonl", "enabled": "off"}, "$.enabled"),
    ],
    ids=["path-as-number", "switch-as-word"],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``TraceConfig`` before any setup: a path
    that is not text or a switch that is not a boolean names the plugin and
    the field -- where the recorder used to go inert, or to coerce the
    value, and assemble anyway."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(Trace, config=AppConfig(plugin_config={"Trace": section}))

    assert "plugin 'Trace' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


async def test_a_blank_padded_path_is_stripped(tmp_path):
    """The path is stripped before it becomes a file: the spaces around a
    pasted value are not directory names."""
    path = tmp_path / "events.jsonl"
    trace = Trace()
    config = AppConfig(plugin_config={"Trace": {"path": f"  {path}  "}})

    async with assembly(plan_of(Trace, config=config), bus=EventBus(), config=config) as (ctx, _asm):
        with ctx.installing("Trace"):
            await trace.setup(ctx)
        assert trace._path == path
        await trace.teardown()


async def test_enabled_false_writes_nothing_even_with_a_path(tmp_path):
    """The knob defaults on, but an explicit false wins over a valid path: no
    subscription, no file. A context without a bus would refuse a subscription,
    so reaching the end proves none was made."""
    path = tmp_path / "events.jsonl"
    trace = Trace()
    ctx = real_ctx(Trace, config=_config(path, enabled=False))
    with ctx.installing("Trace"):
        await trace.setup(ctx)
    assert trace._path is None
    assert trace._out is None
    await trace.teardown()
    assert not path.exists()


async def test_reasoning_text_is_kept_verbatim(tmp_path):
    """Full fidelity: a reasoning fragment is recorded character for character,
    newlines and all. Consumers filter; the recorder never trims."""
    path = tmp_path / "events.jsonl"
    text = "line one\nline two:  quota 429 is not a reason to drop this\n" + "x" * 500
    bus = EventBus()
    async with assembly(plan_of(Trace, config=_config(path)), bus=bus, config=_config(path)) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=EventKind.ASSISTANT_REASONING, trace_id="t", detail={"text": text}))
        await bus.drain()
        await asm.rollback()

    (record,) = _lines(path)
    assert record["kind"] == "assistant.reasoning"
    assert record["detail"] == {"text": text}


async def test_teardown_closes_the_stream_and_stays_closed(tmp_path):
    """Closing is idempotent, and an event that arrives after it is dropped
    rather than raising from a closed file."""
    path = tmp_path / "events.jsonl"
    trace = Trace()

    bus = EventBus()
    async with assembly(plan_of(Trace, config=_config(path)), bus=bus, config=_config(path)) as (ctx, _asm):
        with ctx.installing("Trace"):
            await trace.setup(ctx)
        ctx.emit(Event(kind=EventKind.TURN_STARTED, trace_id="t"))
        await bus.drain()

        await trace.teardown()
        assert trace._out is None
        await trace.teardown()  # a second close is a no-op
        await trace._record(Event(kind=EventKind.TURN_FINISHED, trace_id="t"))

    assert len(_lines(path)) == 1, "only the event before teardown was recorded"
