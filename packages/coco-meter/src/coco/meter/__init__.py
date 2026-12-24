"""The meter: a ``Model`` facade that counts token usage, and a read-only tool
that reports the tally.

Token accounting already travels on each reply (``Message.usage``) and each
committed call's finish event. This plugin keeps a running total for the
process, so a turn, a tool call, or an operator prompt can ask what the
assembly has spent so far without digging through the trace.

It is a ``Model`` adapter, not a second loop: the driver selects it through
the provider's ``type``, it calls the real adapter underneath with every
argument untouched, and it counts the usage each returned call reports.

Count scope: the calls this facade sees -- the loop's main calls, its
corrections and capilogue, the tool review, ``/compact`` and the finish gate
when they route through the selected adapter. A facade's own extra calls go to
that facade's inner adapter: the monitor's review reaches the meter when the
meter is the monitor's inner adapter, and misses it when the meter wraps the
monitor, so nesting the meter innermost counts the most. A plugin that
selects an adapter on its own -- auto-learning's distillation, a finish gate's
own model -- is never counted.

The tally is process-cumulative, not per turn or per session: ``Model.complete``
carries no conversation or turn identity, so the facade cannot split it
faithfully. Turn-scoped exact counts are the loop's ``TurnSnapshot``.

Read-only access for resource projection: ``usage_summary()`` returns the
cumulative tally as a frozen snapshot whose fields match the ``SessionUsage``
status projection, and ``usage_calls()`` returns one frozen entry per measured
call for ``UsageRecord`` projection. Neither changes the tool report, the
cumulative counts or the headroom semantics.
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import ConfigError, ProviderError
from coco.api.hooks import hookimpl
from coco.api.models import (
    Message,
    usage_cache_creation_tokens,
    usage_cache_read_tokens,
    usage_prompt_tokens,
)
from coco.api.provider import DeltaSink, FacadePlugin, Model, ModelSpec
from coco.api.tools import Tool, ToolsSpec


class MeterConfig(Section, frozen=True):
    """The ``meter`` section: whether to count, what to wrap, and the windows.

    ``enabled`` (default true) makes the adapter a pure passthrough when
    false. ``inner`` is the adapter it wraps (default ``"openai"``), by its
    registered name; it must not name the meter itself. ``windows`` maps a
    model id to its context window in tokens (at least 1; default empty): the
    report gives the most recent measured model's window and its headroom
    against that model's peak input count; a model with no entry reports both
    as unknown.
    """

    enabled: bool = True
    inner: str = "openai"
    windows: dict[str, Annotated[int, msgspec.Meta(ge=1)]] = msgspec.field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True)
class UsageCall:
    """One measured model call's usage, read-only.

    ``call`` is the facade's 1-based returned-call index at the moment this
    call returned. ``ts`` is the Unix epoch time when it returned. Calls that
    reported no usage still advance ``call`` but produce no entry: there are
    no token counts to attribute and no measured model to name.
    """

    call: int
    model: str
    input_tokens: int
    output_tokens: int
    ts: float
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass(frozen=True, slots=True)
class UsageSummary:
    """A read-only snapshot of the cumulative tally.

    The fields mirror the ``SessionUsage`` status projection (minus the
    session identity, which ``Model.complete`` does not carry). ``model`` is
    the most recent measured call's wire id; ``last_input_tokens``,
    ``peak_input_tokens``, ``context_window`` and ``headroom_tokens`` are for
    that model, with ``None`` meaning unknown.
    """

    calls: int
    input_tokens: int
    output_tokens: int
    last_input_tokens: int | None
    peak_input_tokens: int | None
    model: str
    context_window: int | None
    headroom_tokens: int | None
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class MeterModel(FacadePlugin):
    """``Model`` adapter: the real one, with a running token tally beside it.

    Its ``meter`` config section is ``MeterConfig``, whose docstring says what
    each field does. The cumulative state is this instance's: it starts when
    the assembly sets the plugin up and lives as long as the process.
    """

    provides = ((Model, "meter"),)
    config_spec = MeterConfig

    def __init__(self) -> None:
        self._ctx: Context | None = None
        self._cfg = MeterConfig()
        self._started = time.monotonic()
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._cache_read_tokens = 0
        self._cache_creation_tokens = 0
        self._model = ""
        #: Peak and last input counts per model: a window and its spend are
        #: only comparable within one model.
        self._peaks: dict[str, int] = {}
        self._lasts: dict[str, int] = {}
        #: The per-call ledger behind :meth:`usage_calls`, in call order.
        self._ledger: list[UsageCall] = []
        #: Re-entry guard for a facade cycle (``meter -> meter`` or a loop
        #: between two facades). Per call chain, so concurrent calls in other
        #: tasks are unaffected.
        self._active: contextvars.ContextVar[bool] = contextvars.ContextVar(
            f"meter-active-{id(self)}", default=False
        )

    async def setup(self, ctx: Context) -> None:
        """Register the capability and the tool extension point, then read the
        section. The tally's clock starts with the assembly, not the import.
        An ``inner`` naming this facade is a configuration error, not a
        recursion discovered mid-turn."""
        await super().setup(ctx)
        ctx.register_hookspecs(ToolsSpec)
        ctx.register_hooks(self)
        self._ctx = ctx
        self._cfg = ctx.config(MeterConfig)
        if self._cfg.inner == "meter":
            raise ConfigError("meter: inner must name a different adapter")
        self._started = time.monotonic()

    def _inner(self) -> Model:
        assert self._ctx is not None
        return self._ctx.select(Model, self._cfg.inner)

    @hookimpl
    def tools(self) -> tuple[Tool, ...]:
        """The read-only ``meter`` tool, reporting this assembly's tally."""
        return (_MeterTool(self),)

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        if self._active.get():
            raise ProviderError("meter: inner adapter cycle")
        token = self._active.set(True)
        try:
            reply = await self._inner().complete(
                messages, spec=spec, tools=tools, on_delta=on_delta
            )
        finally:
            self._active.reset(token)
        if self._cfg.enabled:
            self._count(reply, spec)
        return reply

    def _count(self, reply: Message, spec: ModelSpec) -> None:
        """Add one returned call to the tally.

        A call reporting no usage still counts as a call but contributes no
        tokens and does not name the model: last and peak stay tied to the
        most recent call that actually measured them.
        """
        self._calls += 1
        if not reply.usage:
            return
        input_tokens = usage_prompt_tokens(reply.usage)
        output_tokens = int(reply.usage.get("output_tokens", 0))
        cache_read = usage_cache_read_tokens(reply.usage)
        cache_creation = usage_cache_creation_tokens(reply.usage)
        self._model = spec.id
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens
        self._cache_read_tokens += cache_read
        self._cache_creation_tokens += cache_creation
        self._lasts[spec.id] = input_tokens
        self._peaks[spec.id] = max(self._peaks.get(spec.id, 0), input_tokens)
        self._ledger.append(
            UsageCall(
                call=self._calls,
                model=spec.id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                ts=time.time(),
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_creation,
            )
        )

    def usage_summary(self) -> UsageSummary:
        """Read-only snapshot of the cumulative tally, for resource projection.

        It reports the same values as :meth:`report` without parsing text; the
        cumulative counts and headroom semantics are identical.
        """
        window = self._cfg.windows.get(self._model) if self._model else None
        peak = self._peaks.get(self._model)
        last = self._lasts.get(self._model)
        headroom = None if window is None or peak is None else window - peak
        return UsageSummary(
            calls=self._calls,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            last_input_tokens=last,
            peak_input_tokens=peak,
            model=self._model,
            context_window=window,
            headroom_tokens=headroom,
            cache_read_input_tokens=self._cache_read_tokens,
            cache_creation_input_tokens=self._cache_creation_tokens,
        )

    def usage_calls(self) -> tuple[UsageCall, ...]:
        """Read-only per-call ledger, in call order.

        Useful for projecting one ``UsageRecord`` per measured call. Calls
        without reported usage produce no entry; they still advance ``call``.
        """
        return tuple(self._ledger)

    def report(self) -> str:
        """The tally as one line per value, for the tool's result."""
        summary = self.usage_summary()
        last = summary.last_input_tokens
        peak = summary.peak_input_tokens
        window = summary.context_window
        headroom = summary.headroom_tokens
        return "\n".join(
            [
                f"calls: {summary.calls}",
                f"input_tokens: {summary.input_tokens}",
                f"output_tokens: {summary.output_tokens}",
                f"cache_read_input_tokens: {summary.cache_read_input_tokens}",
                f"cache_creation_input_tokens: {summary.cache_creation_input_tokens}",
                f"last_input_tokens: {'unknown' if last is None else last}",
                f"peak_input_tokens: {'unknown' if peak is None else peak}",
                f"elapsed_seconds: {time.monotonic() - self._started:.3f}",
                f"model: {summary.model or '(none)'}",
                f"context_window: {'unknown' if window is None else window}",
                f"headroom_tokens: {'unknown' if headroom is None else headroom}",
            ]
        )


class _MeterTool:
    """``meter``: the assembly's cumulative token tally, read-only."""

    name = "meter"
    description = (
        "Report the token usage this assembly has seen: cumulative input and "
        "output tokens (including prompt-cache reads and writes), the latest "
        "and peak input counts, the elapsed time, and the context-window "
        "headroom when one is configured."
    )
    parameters: Mapping[str, Any] = {
        "type": "object",
        "properties": {},
    }
    read_only = True

    def __init__(self, plugin: MeterModel) -> None:
        self._plugin = plugin

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """The tally as ``key: value`` lines; takes no arguments."""
        return self._plugin.report()
