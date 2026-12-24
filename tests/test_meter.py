"""The meter plugin: token accumulation through the facade and its tool.

The facade is exercised through the real assembly -- its section read the way
the plan reads one, its tool aggregated through the pluggy relay -- with a
scripted inner adapter underneath.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, ClassVar

import msgspec
import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError, PluginSetupError
from coco.api.models import Message, Session
from coco.api.provider import DeltaSink, FacadePlugin, Model, ModelSpec
from coco.api.tools import Tool
from coco.meter import MeterModel, UsageCall, UsageSummary

from conftest import assembly, discovered, plan_from

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")


class FakeModel(FacadePlugin):
    """Provides ``Model`` as ``"fake"``: pops one scripted reply per call and
    records the spec it was handed."""

    provides = ((Model, "fake"),)

    replies: ClassVar[list[Message]] = []
    specs: ClassVar[list[ModelSpec]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        type(self).specs.append(spec)
        return type(self).replies.pop(0)


def used(message: Message, *, input_tokens: int, output_tokens: int) -> Message:
    """``message`` carrying the given usage, as a provider reports it."""
    return msgspec.structs.replace(
        message,
        usage={"input_tokens": input_tokens, "output_tokens": output_tokens},
    )


@asynccontextmanager
async def meter(*replies: Message, **section: object) -> AsyncIterator[tuple[Any, Any]]:
    """The assembled meter plugin and its selected facade over one section.

    The plugin is discovered under its production entry-point key, so the
    section is read the way a deployment reads it."""
    FakeModel.replies = list(replies)
    FakeModel.specs = []
    section.setdefault("inner", "fake")
    app = AppConfig(plugin_config={"meter": dict(section)})
    plan = plan_from(discovered(meter=MeterModel, fake=FakeModel), config=app)
    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        yield ctx, ctx.select(Model, "meter")


def tool(ctx: Any) -> Tool:
    """The contributed ``meter`` tool, through the aggregation hook."""
    return {
        entry.name: entry
        for batch in ctx.hook.tools(session=SESSION, spec=SPEC)
        for entry in batch
    }["meter"]


def value(report: str, key: str) -> str:
    """One ``key: value`` line's value."""
    prefix = f"{key}: "
    return next(line[len(prefix) :] for line in report.splitlines() if line.startswith(prefix))


async def test_returned_calls_accumulate_tokens_and_track_the_peak():
    """Every returned call adds its usage; the latest and largest input counts
    ride separately, and the model id names the most recent call."""
    async with meter(
        used(Message.agent("one"), input_tokens=10, output_tokens=3),
        used(Message.agent("two"), input_tokens=25, output_tokens=7),
    ) as (ctx, model):
        first = await model.complete([], spec=ModelSpec(id="m1"))
        second = await model.complete([], spec=ModelSpec(id="m1"))
        report = await tool(ctx).run({})

    assert first.text == "one", "the facade returns the inner reply unchanged"
    assert second.text == "two"
    assert value(report, "calls") == "2"
    assert value(report, "input_tokens") == "35"
    assert value(report, "output_tokens") == "10"
    assert value(report, "last_input_tokens") == "25"
    assert value(report, "peak_input_tokens") == "25"
    assert value(report, "model") == "m1"
    assert float(value(report, "elapsed_seconds")) >= 0


async def test_the_tool_is_read_only():
    """The report is an observation: it never enters the review or gate path."""
    async with meter() as (ctx, _model):
        assert tool(ctx).read_only is True


async def test_a_configured_window_reports_the_headroom():
    """``windows`` maps a model id to its context window; the report gives the
    window and the peak input's headroom against it."""
    async with meter(
        used(Message.agent("one"), input_tokens=40, output_tokens=2),
        windows={"m1": 100},
    ) as (ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        report = await tool(ctx).run({})

    assert value(report, "context_window") == "100"
    assert value(report, "headroom_tokens") == "60"


async def test_an_unconfigured_model_reports_unknown_window_values():
    """A model with no ``windows`` entry reports both the window and the
    headroom as unknown rather than inventing one."""
    async with meter(used(Message.agent("one"), input_tokens=40, output_tokens=2)) as (
        ctx,
        model,
    ):
        await model.complete([], spec=ModelSpec(id="m1"))
        report = await tool(ctx).run({})

    assert value(report, "context_window") == "unknown"
    assert value(report, "headroom_tokens") == "unknown"


async def test_a_call_without_usage_counts_but_adds_no_tokens():
    """A provider that reports no usage still made a call, but it neither
    names a model nor moves the input counts."""
    async with meter(Message.agent("bare")) as (ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        report = await tool(ctx).run({})

    assert value(report, "calls") == "1"
    assert value(report, "input_tokens") == "0"
    assert value(report, "output_tokens") == "0"
    assert value(report, "model") == "(none)"
    assert value(report, "last_input_tokens") == "unknown"
    assert value(report, "peak_input_tokens") == "unknown"


async def test_headroom_uses_the_same_models_peak():
    """A window and a peak are only comparable within one model: a smaller
    model's window is not reported against a larger model's spend."""
    async with meter(
        used(Message.agent("one"), input_tokens=150, output_tokens=1),
        used(Message.agent("two"), input_tokens=10, output_tokens=1),
        windows={"m1": 200, "m2": 32},
    ) as (ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        await model.complete([], spec=ModelSpec(id="m2"))
        report = await tool(ctx).run({})

    assert value(report, "model") == "m2"
    assert value(report, "last_input_tokens") == "10"
    assert value(report, "peak_input_tokens") == "10"
    assert value(report, "context_window") == "32"
    assert value(report, "headroom_tokens") == "22"


async def test_a_usage_less_call_leaves_the_measured_model_in_place():
    """A call without usage after a measured one does not re-attribute the
    measured input counts to the later model."""
    async with meter(
        used(Message.agent("one"), input_tokens=40, output_tokens=2),
        Message.agent("bare"),
        windows={"m1": 100},
    ) as (ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        await model.complete([], spec=ModelSpec(id="m2"))
        report = await tool(ctx).run({})

    assert value(report, "calls") == "2"
    assert value(report, "model") == "m1"
    assert value(report, "last_input_tokens") == "40"
    assert value(report, "headroom_tokens") == "60"


async def test_an_inner_naming_the_meter_is_refused():
    """A facade that wraps itself is a configuration error, not a recursion
    discovered mid-turn."""
    with pytest.raises(ExceptionGroup) as raised:
        async with meter(inner="meter"):
            pass

    assert any(
        isinstance(exc, PluginSetupError)
        and "inner must name a different adapter" in str(exc)
        for exc in raised.value.exceptions
    )


async def test_a_non_positive_window_is_refused():
    """A window of zero or less cannot describe a context, so the section
    refuses it with the field named."""
    with pytest.raises(ConfigError):
        async with meter(windows={"m1": 0}):
            pass


async def test_disabled_makes_the_facade_a_passthrough():
    """``enabled: false`` returns the inner reply and counts nothing."""
    async with meter(
        used(Message.agent("one"), input_tokens=10, output_tokens=3),
        enabled=False,
    ) as (ctx, model):
        reply = await model.complete([], spec=ModelSpec(id="m1"))
        report = await tool(ctx).run({})

    assert reply.text == "one"
    assert value(report, "calls") == "0"
    assert value(report, "input_tokens") == "0"


async def test_the_facade_passes_the_resolved_spec_through_untouched():
    """The inner adapter sees the caller's resolved spec; the meter adds
    nothing to the wire call."""
    spec = ModelSpec(id="m1")

    async with meter(used(Message.agent("one"), input_tokens=1, output_tokens=1)) as (
        _ctx,
        model,
    ):
        await model.complete([Message.human("hi")], spec=spec)

    assert FakeModel.specs == [spec]


async def test_usage_summary_mirrors_the_report():
    """The read-only summary carries the same values as the tool report, so a
    resource projection never has to parse text."""
    async with meter(
        used(Message.agent("one"), input_tokens=40, output_tokens=2),
        Message.agent("bare"),
        used(Message.agent("two"), input_tokens=15, output_tokens=5),
        windows={"m1": 100, "m2": 50},
    ) as (ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        await model.complete([], spec=ModelSpec(id="m2"))
        await model.complete([], spec=ModelSpec(id="m2"))
        report = await tool(ctx).run({})
        summary = model.usage_summary()

    assert summary == UsageSummary(
        calls=3,
        input_tokens=55,
        output_tokens=7,
        last_input_tokens=15,
        peak_input_tokens=15,
        model="m2",
        context_window=50,
        headroom_tokens=35,
    )
    assert value(report, "calls") == str(summary.calls)
    assert value(report, "input_tokens") == str(summary.input_tokens)
    assert value(report, "output_tokens") == str(summary.output_tokens)
    assert value(report, "last_input_tokens") == str(summary.last_input_tokens)
    assert value(report, "peak_input_tokens") == str(summary.peak_input_tokens)
    assert value(report, "model") == summary.model
    assert value(report, "context_window") == str(summary.context_window)
    assert value(report, "headroom_tokens") == str(summary.headroom_tokens)


async def test_usage_summary_before_any_call_reports_unknown_values():
    """An untouched meter projects an empty tally with unknown model values."""
    async with meter() as (_ctx, model):
        summary = model.usage_summary()
        calls = model.usage_calls()

    assert summary == UsageSummary(
        calls=0,
        input_tokens=0,
        output_tokens=0,
        last_input_tokens=None,
        peak_input_tokens=None,
        model="",
        context_window=None,
        headroom_tokens=None,
    )
    assert calls == ()


async def test_usage_calls_keep_one_read_only_entry_per_measured_call():
    """The per-call ledger keeps measured calls in order with their model,
    counts and timestamp; usage-less calls advance the call index but add no
    entry, and an earlier snapshot does not change when later calls arrive."""
    async with meter(
        used(Message.agent("one"), input_tokens=10, output_tokens=3),
        Message.agent("bare"),
        used(Message.agent("two"), input_tokens=25, output_tokens=7),
    ) as (_ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        first = model.usage_calls()
        await model.complete([], spec=ModelSpec(id="m2"))
        await model.complete([], spec=ModelSpec(id="m2"))
        calls = model.usage_calls()

    assert len(first) == 1
    assert isinstance(first[0], UsageCall)
    assert first[0].call == 1
    assert first[0].model == "m1"
    assert first[0].input_tokens == 10
    assert first[0].output_tokens == 3
    assert first[0].ts > 0
    assert [(entry.call, entry.model) for entry in calls] == [(1, "m1"), (3, "m2")]
    assert [(entry.input_tokens, entry.output_tokens) for entry in calls] == [
        (10, 3),
        (25, 7),
    ]
    assert all(entry.ts > 0 for entry in calls)


async def test_disabled_records_no_per_call_entries():
    """``enabled: false`` records neither totals nor per-call ledger entries."""
    async with meter(
        used(Message.agent("one"), input_tokens=10, output_tokens=3),
        enabled=False,
    ) as (_ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        calls = model.usage_calls()
        summary = model.usage_summary()

    assert calls == ()
    assert summary.calls == 0
    assert summary.input_tokens == 0


async def test_cached_prompt_tokens_count_toward_totals_headroom_and_ledger():
    """The facade totals the full prompt (cache included) under both provider
    shapes, reports cache totals and computes headroom from the full peak."""
    anthropic = msgspec.structs.replace(
        Message.agent("one"),
        usage={
            "input_tokens": 10,
            "output_tokens": 2,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 20,
        },
    )
    openai = msgspec.structs.replace(
        Message.agent("two"),
        usage={
            "input_tokens": 200,
            "output_tokens": 5,
            "cache_read_input_tokens": 150,
        },
    )
    async with meter(
        anthropic,
        openai,
        windows={"m1": 150, "m2": 300},
    ) as (ctx, model):
        await model.complete([], spec=ModelSpec(id="m1"))
        await model.complete([], spec=ModelSpec(id="m2"))
        report = await tool(ctx).run({})
        summary = model.usage_summary()
        calls = model.usage_calls()

    assert value(report, "input_tokens") == "330"
    assert value(report, "output_tokens") == "7"
    assert value(report, "last_input_tokens") == "200"
    assert value(report, "peak_input_tokens") == "200"
    assert value(report, "headroom_tokens") == "100"
    assert value(report, "cache_read_input_tokens") == "250"
    assert value(report, "cache_creation_input_tokens") == "20"
    assert summary.input_tokens == 330
    assert summary.cache_read_input_tokens == 250
    assert summary.cache_creation_input_tokens == 20
    assert summary.headroom_tokens == 100
    assert [(call.input_tokens, call.cache_read_input_tokens, call.cache_creation_input_tokens) for call in calls] == [
        (130, 100, 20),
        (200, 150, 0),
    ]
