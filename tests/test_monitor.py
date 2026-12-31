"""The monitor plugin: give-up detection, the review session, and fail-open.

The wrapper is exercised directly with a scripted inner adapter -- a fake ctx
hands it one -- because every behavior worth pinning is the wrapper's own:
which replies are reviewed, what the review sees, and what the turn gets back.
"""

from collections.abc import Mapping
from typing import Any, cast

import pytest
import msgspec
from coco.agent.loop import _turn_trace
from coco.api import tracing
from coco.api.config import AppConfig, Section
from coco.api.context import Context
from coco.api.errors import RATE_LIMITED, ConfigError, ProviderError
from coco.api.models import Event, EventKind, Message, Provenance, Session, ToolCall
from coco.api.provider import Delta, DeltaKind, ModelSpec
from coco.monitor import MonitorConfig, MonitorModel, _GIVE_UP, _clip, _is_give_up, _verdict

from conftest import real_ctx

pytestmark = pytest.mark.anyio

#: The wrapper only asks whether a call could act at all.
_TOOLS: tuple[Any, ...] = (object(),)


class ScriptedInner:
    """The adapter underneath: pops one scripted step per call -- a reply or an
    exception -- and records the arguments of every call. ``deltas`` scripts
    one streamed-fragment list per call, fed to ``on_delta`` in order."""

    def __init__(
        self,
        *steps: Message | Exception,
        deltas: list[list[Delta]] | None = None,
    ) -> None:
        self._steps = list(steps)
        self._deltas = deltas or []
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        self.calls.append(
            {"messages": list(messages), "spec": spec, "tools": tools}
        )
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if on_delta is not None and len(self.calls) <= len(self._deltas):
            for delta in self._deltas[len(self.calls) - 1]:
                on_delta(delta)
        return step


class FakeCtx:
    """The slice of the plugin context the wrapper touches: its section
    converted through the declared spec, the way the plan does it before
    setup, and the inner adapter it selects."""

    def __init__(self, section: Mapping[str, Any], inner: Any) -> None:
        self._section = section
        self._inner = inner
        self.provided: Any = None
        self.emitted: list[Event] = []

    def config(self, spec: type[Section]) -> Section:
        return msgspec.convert(self._section, spec, strict=False)

    def provide(self, cap: type, name: str, obj: Any) -> None:
        self.provided = (cap, name, obj)

    def select(self, cap: type, name: str | None = None) -> Any:
        return self._inner

    def emit(self, event: Event) -> None:
        self.emitted.append(event)


def give_up(text: str = "The task is not complete: the file was not generated.") -> Message:
    return Message.agent(text)


def monitor_says(text: str) -> Message:
    return Message.agent(text)


def working() -> Message:
    return Message.agent("", tool_calls=(ToolCall(id="t1", name="read_file"),))


async def monitor(
    inner: ScriptedInner, section: Mapping[str, Any] | None = None
) -> tuple[MonitorModel, FakeCtx]:
    plugin = MonitorModel()
    ctx = FakeCtx(section or {}, inner)
    await plugin.setup(cast("Context", ctx))
    return plugin, ctx


def spec() -> ModelSpec:
    return ModelSpec(id="wire", params={"max_tokens": 16384})


async def test_a_give_up_reply_is_reviewed_and_the_direction_reaches_the_agent():
    """The review answers CONTINUE: the agent is called again with that
    direction as a human message, and its second reply is the turn's."""
    second = Message.agent("done", tool_calls=())
    inner = ScriptedInner(give_up(), monitor_says("CONTINUE: write /app/org.json"), second)
    plugin, _ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("build the json")], spec=spec(), tools=_TOOLS)

    assert reply is second
    assert len(inner.calls) == 3, "the turn, the review, the retry"
    review_call, retry_call = inner.calls[1], inner.calls[2]
    assert review_call["tools"] is None, "the review works without tools"
    assert "build the json" in review_call["messages"][0].text, "the review sees the task"
    assert retry_call["messages"][-1].role == "user"
    assert "write /app/org.json" in retry_call["messages"][-1].text
    assert retry_call["messages"][-2].text == give_up().text, (
        "the give-up reply rides into the retry, so the agent sees what it said"
    )


async def test_a_discarded_give_up_never_rides_into_the_callers_sink():
    """The direction retry is a second prompt inside one ``complete``: the
    caller's sink must only ever see the committed reply's fragments, and the
    attempt boundary must reach the front so the live block resets."""
    give_up_stream = [
        Delta(kind=DeltaKind.REASONING, text="ATTEMPT1-THINK "),
        Delta(kind=DeltaKind.TEXT, text="The task is not complete."),
    ]
    retry_stream = [
        Delta(kind=DeltaKind.REASONING, text="ATTEMPT3-THINK "),
        Delta(kind=DeltaKind.TEXT, text="Wrote /app/out.json."),
    ]
    second = Message.agent("Wrote /app/out.json.", tool_calls=())
    inner = ScriptedInner(
        give_up(),
        monitor_says("CONTINUE: write /app/out.json"),
        second,
        deltas=[give_up_stream, [], retry_stream],
    )
    plugin, ctx = await monitor(inner)
    seen: list[Delta] = []
    boundary_first: list[bool] = []

    def record(delta: Delta) -> None:
        if not seen:
            # At the first committed fragment, the attempt boundary must
            # already have reached the front.
            boundary_first.append(
                any(
                    e.kind is EventKind.RETRY
                    and (e.detail or {}).get("reason") == "monitor_direction"
                    for e in ctx.emitted
                )
            )
        seen.append(delta)

    reply = await plugin.complete(
        [Message.human("build the json")], spec=spec(), tools=_TOOLS, on_delta=record
    )

    assert reply is second
    assert seen == retry_stream, "only the committed retry's fragments reach the caller"
    assert boundary_first == [True], (
        "the RETRY boundary precedes the retry's fragments"
    )


async def test_the_review_sees_the_request_and_the_recent_work():
    """The review session's prompt carries the task, the tool calls with their
    results, and the reply under review -- its whole view."""
    tool_message = Message.tool("t1", "exit 0\nstdout: 42 lines")
    conversation = [
        Message.human("compute the answer"),
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "wc -l"}'),)),
        tool_message,
    ]
    inner = ScriptedInner(give_up("unable to finish"), monitor_says("ACCEPT"))
    plugin, _ = await monitor(inner)

    await plugin.complete(conversation, spec=spec(), tools=_TOOLS)

    prompt = inner.calls[1]["messages"][0].text
    assert "compute the answer" in prompt
    assert "run_command" in prompt
    assert "42 lines" in prompt
    assert "unable to finish" in prompt


async def test_the_review_task_is_the_operator_request_not_a_summary_or_context_message():
    """The ``# Task`` line is the first human message, not a folded compaction
    summary or a registered memory frame that merely shares the user role."""
    summary = Message(
        role="user",
        content="[conversation summary]\nold folded state",
        provenance=Provenance.AGENT,
    )
    memory = Message.context("[project memory · .agents/coco · context, not a request]\n- use uv")
    inner = ScriptedInner(give_up(), monitor_says("ACCEPT"))
    plugin, _ = await monitor(inner)

    await plugin.complete(
        [summary, memory, Message.human("add rate limiting to login")],
        spec=spec(),
        tools=_TOOLS,
    )

    prompt = inner.calls[1]["messages"][0].text
    task = prompt.split("# Latest tool calls")[0]
    assert "# Task\nadd rate limiting to login\n" in prompt
    assert "folded state" not in task
    assert "project memory" not in task


async def test_a_review_that_accepts_releases_the_reply_unchanged():
    original = give_up()
    inner = ScriptedInner(original, monitor_says("ACCEPT"))
    plugin, ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply is original
    assert len(inner.calls) == 2, "no retry follows an accept"
    assert [e.detail for e in ctx.emitted if e.kind is EventKind.GUARD] == [
        {"action": "monitor", "reason": "accepted", "attempt": "1"}
    ]


async def test_a_working_reply_is_never_reviewed():
    """A reply carrying tool calls is the agent still working, whatever its
    text says."""
    inner = ScriptedInner(working())
    plugin, ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply.tool_calls
    assert len(inner.calls) == 1
    assert ctx.emitted == []


async def test_a_normal_answer_is_never_reviewed():
    inner = ScriptedInner(Message.agent("All tests pass."))
    plugin, _ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply.text == "All tests pass."
    assert len(inner.calls) == 1


async def test_a_failing_review_releases_the_reply():
    """The monitor is a supervisor, never a blocker: its failure costs the
    agent nothing, and the trace names it."""
    original = give_up()
    inner = ScriptedInner(original, RuntimeError("gateway down"))
    plugin, ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply is original
    assert [e.detail for e in ctx.emitted if e.kind is EventKind.GUARD] == [
        {"action": "monitor", "reason": "failed", "attempt": "1"}
    ]


async def test_the_review_budget_is_bounded_and_resets_on_progress():
    """Two give-ups in a row with max_retries=1: the second is released
    without a review. A working reply in between resets the count."""
    inner = ScriptedInner(
        give_up(), monitor_says("CONTINUE: read /app/x"), give_up("still not complete"),
        working(),
        give_up("not complete again"), monitor_says("ACCEPT"),
    )
    plugin, _ = await monitor(inner, {"max_retries": 1})

    first = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
    assert first.text == "still not complete"
    assert len(inner.calls) == 3, "the second give-up got no review"

    await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)  # working reply resets
    await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert len(inner.calls) == 6, "the review ran again after progress"


async def test_progress_in_the_retry_after_a_direction_resets_the_budget():
    """A tool-carrying reply returned by the post-direction retry counts as
    progress: the next give-up in the same turn gets a fresh review."""
    inner = ScriptedInner(
        give_up(), monitor_says("CONTINUE: read /app/x"), working(),
        give_up("still not complete"), monitor_says("ACCEPT"),
    )
    plugin, _ = await monitor(inner, {"max_retries": 1})

    token = tracing.push(_turn_trace(Session(id="session-a"), 1))
    try:
        first = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
        second = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
    finally:
        tracing.pop(token)

    assert first.tool_calls, "the retry carried the progress"
    assert second.text == "still not complete"
    assert len(inner.calls) == 5, "the second give-up was reviewed"


async def test_the_review_budget_starts_fresh_in_a_new_session():
    """Two fresh sessions reach the same turn count; their trace identities
    are distinct, so the first session's exhausted budget does not cover the
    next session's first give-up."""
    inner = ScriptedInner(
        give_up(), monitor_says("CONTINUE: read /app/x"), give_up("still not complete"),
        give_up("not complete again"), monitor_says("ACCEPT"),
    )
    plugin, _ = await monitor(inner, {"max_retries": 1})

    first_trace = _turn_trace(Session(id="session-a"), 1)
    second_trace = _turn_trace(Session(id="session-b"), 1)
    assert first_trace.trace_id != second_trace.trace_id

    token = tracing.push(first_trace)
    try:
        first = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
    finally:
        tracing.pop(token)
    assert first.text == "still not complete"
    assert len(inner.calls) == 3, "the first session spent its one review"

    token = tracing.push(second_trace)
    try:
        second = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
    finally:
        tracing.pop(token)
    assert second.text == "not complete again"
    assert len(inner.calls) == 5, "the next session's first give-up got its own review"


async def test_a_corrective_message_within_a_turn_does_not_reset_the_budget():
    """The loop's call-time corrective prompts are user messages too, but they
    run under the same turn trace: they spend the same turn's budget."""
    inner = ScriptedInner(
        give_up(), monitor_says("CONTINUE: read /app/x"), give_up("still not complete"),
        give_up("not complete again"),
    )
    plugin, _ = await monitor(inner, {"max_retries": 1})

    token = tracing.push(_turn_trace(Session(id="session-a"), 2))
    try:
        first = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
        corrective = await plugin.complete(
            [Message.human("go"), Message.human("fix the reply")],
            spec=spec(),
            tools=_TOOLS,
        )
    finally:
        tracing.pop(token)

    assert first.text == "still not complete"
    assert corrective.text == "not complete again"
    assert len(inner.calls) == 4, "the corrective call got no fresh review budget"


async def test_another_trace_on_the_same_adapter_keeps_the_turn_budget():
    """A concurrent call under another trace -- compaction, say -- neither
    spends nor resets a live turn's budget."""
    inner = ScriptedInner(
        give_up(), monitor_says("CONTINUE: read /app/x"), give_up("still not complete"),
        give_up("compaction summary"),
        give_up("not complete again"),
    )
    plugin, _ = await monitor(inner, {"max_retries": 1})
    turn_trace = _turn_trace(Session(id="session-a"), 2)

    token = tracing.push(turn_trace)
    try:
        first = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)
    finally:
        tracing.pop(token)
    assert first.text == "still not complete"
    assert len(inner.calls) == 3, "the turn spent its one review"

    token = tracing.push(tracing.Trace("compact", "agent.compaction"))
    try:
        summary = await plugin.complete([Message.human("summarize")], spec=spec(), tools=())
    finally:
        tracing.pop(token)
    assert summary.text == "compaction summary"
    assert len(inner.calls) == 4, "a tool-less call is never reviewed"

    token = tracing.push(turn_trace)
    try:
        corrective = await plugin.complete(
            [Message.human("go"), Message.human("fix the reply")],
            spec=spec(),
            tools=_TOOLS,
        )
    finally:
        tracing.pop(token)
    assert corrective.text == "not complete again"
    assert len(inner.calls) == 5, "the other trace did not reset the turn's spent budget"


async def test_the_review_routes_to_its_own_model_and_caps_tokens():
    inner = ScriptedInner(give_up(), monitor_says("CONTINUE: read /app/x"), working())
    plugin, _ = await monitor(
        inner, {"model": "supervisor", "max_tokens": 256, "params": {"temperature": 0}}
    )

    await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    review_spec = inner.calls[1]["spec"]
    assert review_spec.id == "supervisor"
    assert review_spec.params["max_tokens"] == 256
    assert review_spec.params["temperature"] == 0
    assert review_spec.system, "the review carries its own role prompt"
    assert inner.calls[2]["spec"].id == "wire", "the agent keeps its own model"


async def test_the_review_caps_an_inherited_max_output_tokens():
    """A Responses turn spec carries ``max_output_tokens``; the review caps
    that key and adds no ``max_tokens`` beside it."""
    inner = ScriptedInner(give_up(), monitor_says("CONTINUE: read /app/x"), working())
    plugin, _ = await monitor(inner, {"max_tokens": 256})

    await plugin.complete(
        [Message.human("go")],
        spec=ModelSpec(id="wire", params={"max_output_tokens": 16384}),
        tools=_TOOLS,
    )

    review_spec = inner.calls[1]["spec"]
    assert review_spec.params["max_output_tokens"] == 256
    assert "max_tokens" not in review_spec.params

    inner = ScriptedInner(give_up(), monitor_says("CONTINUE: read /app/x"), working())
    plugin, _ = await monitor(inner, {"max_tokens": 256})

    await plugin.complete(
        [Message.human("go")],
        spec=ModelSpec(id="wire", params={"max_output_tokens": 128}),
        tools=_TOOLS,
    )

    review_spec = inner.calls[1]["spec"]
    assert review_spec.params["max_output_tokens"] == 128
    assert "max_tokens" not in review_spec.params


async def test_the_review_caps_a_configured_max_output_tokens():
    """``monitor.params`` carrying the Responses key is capped the same way,
    and the default with neither key stays ``max_tokens``."""
    inner = ScriptedInner(give_up(), monitor_says("CONTINUE: read /app/x"), working())
    plugin, _ = await monitor(
        inner, {"max_tokens": 256, "params": {"max_output_tokens": 16384}}
    )

    await plugin.complete([Message.human("go")], spec=ModelSpec(id="wire"), tools=_TOOLS)

    review_spec = inner.calls[1]["spec"]
    assert review_spec.params["max_output_tokens"] == 256
    assert "max_tokens" not in review_spec.params

    inner = ScriptedInner(give_up(), monitor_says("CONTINUE: read /app/x"), working())
    plugin, _ = await monitor(inner, {"max_tokens": 256})

    await plugin.complete([Message.human("go")], spec=ModelSpec(id="wire"), tools=_TOOLS)

    assert inner.calls[1]["spec"].params["max_tokens"] == 256
    assert "max_output_tokens" not in inner.calls[1]["spec"].params


async def test_a_reasoning_configured_review_keeps_its_params():
    """A reasoning-configured model rejects a chat-only output cap: the
    supervisor leaves the merged parameters untouched."""
    inner = ScriptedInner(give_up(), monitor_says("ACCEPT"))
    plugin, _ = await monitor(inner, {"params": {"reasoning_effort": "high"}})

    await plugin.complete(
        [Message.human("go")],
        spec=ModelSpec(id="wire", params={"max_completion_tokens": 8192}),
        tools=_TOOLS,
    )

    review_spec = inner.calls[1]["spec"]
    assert review_spec.params == {
        "max_completion_tokens": 8192,
        "reasoning_effort": "high",
    }


async def test_the_review_caps_an_inherited_max_completion_tokens():
    """The Chat Completions reasoning-era key is capped like max_tokens,
    without adding a second cap key beside it."""
    inner = ScriptedInner(give_up(), monitor_says("ACCEPT"))
    plugin, _ = await monitor(inner, {"max_tokens": 256})

    await plugin.complete(
        [Message.human("go")],
        spec=ModelSpec(id="wire", params={"max_completion_tokens": 16384}),
        tools=_TOOLS,
    )

    review_spec = inner.calls[1]["spec"]
    assert review_spec.params["max_completion_tokens"] == 256
    assert "max_tokens" not in review_spec.params


async def test_a_disabled_monitor_is_pure_passthrough():
    original = give_up()
    inner = ScriptedInner(original)
    plugin, _ = await monitor(inner, {"enabled": False})

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply is original
    assert len(inner.calls) == 1


def test_the_give_up_phrases_are_read_conservatively():
    for text in (
        "The task is not complete: x",
        "Task incomplete — I read the file",
        "I was unable to complete the task within the session.",
        "I couldn't finish the fit.",
        "I have not yet generated the output.",
        "I cannot complete this.",
    ):
        assert _GIVE_UP.search(text), text
    for text in (
        "All tests pass.",
        "Created /app/hello.txt containing Hello, world!",
        "Implemented the detector; both scripts run in ~20 ms.",
        "The file now contains the completed table.",
    ):
        assert not _GIVE_UP.search(text), text


def test_a_reply_with_tool_calls_is_never_a_give_up():
    assert not _is_give_up(
        Message.agent("task incomplete", tool_calls=(ToolCall(id="t", name="x"),))
    )


def test_clip_collapses_whitespace_and_appends_the_marker_past_the_limit():
    """The monitor's clipping collapses runs of whitespace and cuts to
    ``limit`` characters, appending the marker on top of the limit (so a cut
    is one character longer than the limit), unchanged from its original
    budget behavior."""
    assert _clip("  a\n\tb   c  ", 20) == "a b c"
    assert _clip("abcdefghij", 5) == "abcde…"
    assert len(_clip("abcdefghij", 5)) == 6
    assert _clip("a" * 6 + "   " + "b" * 6, 10) == "aaaaaa bbb…"
    assert _clip("abcdefghij", 1) == "a…"
    assert _clip("abcde", 5) == "abcde"


def test_the_verdict_protocol_reads_the_first_line():
    assert _verdict("ACCEPT") is None
    assert _verdict("accept - nothing left") is None
    assert _verdict("CONTINUE: write /app/out.json") == "write /app/out.json"
    assert _verdict("continue: run the tests") == "run the tests"
    assert _verdict("read /app/x and retry") == "read /app/x and retry"
    assert _verdict("") is None


async def test_a_direction_that_is_a_leaked_template_is_discarded():
    """A review that answers with a pseudo tool tag reproduced the failure it
    was asked to fix: the reply is released and the trace names it."""
    original = give_up()
    inner = ScriptedInner(original, monitor_says("CONTINUE: <read_file> /app/x </read_file>"))
    plugin, ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply is original
    assert len(inner.calls) == 2, "the review ran; its answer was discarded"
    assert [e.detail for e in ctx.emitted if e.kind is EventKind.GUARD] == [
        {"action": "monitor", "reason": "failed", "attempt": "1"}
    ]


async def test_a_call_without_tools_is_never_reviewed():
    """The closing round passes no tools; a direction there could not act, so
    the wrapper stays out of it."""
    original = give_up()
    inner = ScriptedInner(original)
    plugin, _ctx = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=())

    assert reply is original
    assert len(inner.calls) == 1


async def test_nested_params_reach_the_review_verbatim():
    """``params`` is a free mapping: whatever the operator wrote -- nested
    tables, lists, nulls -- rides into the review's request parameters as
    written, on top of the turn's own."""
    inner = ScriptedInner(give_up(), monitor_says("ACCEPT"))
    nested = {"a": [1, None, 2.5], "b": {"c": "d"}}
    plugin, _ctx = await monitor(inner, {"params": {"temperature": 0, "extra": nested}})

    await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    review_spec = inner.calls[1]["spec"]
    assert review_spec.params["temperature"] == 0
    assert review_spec.params["extra"] == nested
    assert inner.calls[0]["spec"].params == {"max_tokens": 16384}, "the turn keeps its own"


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"lookback": 0}, "$.lookback"),
        ({"max_tokens": 0}, "$.max_tokens"),
        ({"max_retries": -1}, "$.max_retries"),
        ({"params": [1]}, "$.params"),
        ({"inner": 7}, "$.inner"),
        ({"enabled": "off"}, "$.enabled"),
    ],
    ids=[
        "lookback-under-one",
        "tokens-under-one",
        "negative-retries",
        "params-as-list",
        "inner-as-number",
        "switch-as-word",
    ],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``MonitorConfig`` before any setup: a
    count under its bound, a params that is not a table or a text field of
    the wrong kind names the plugin and the field -- where the monitor used
    to keep its default and assemble anyway."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(MonitorModel, config=AppConfig(plugin_config={"MonitorModel": section}))

    assert "plugin 'MonitorModel' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


async def test_inner_naming_the_monitor_itself_is_refused_at_setup():
    """A section whose ``inner`` names the monitor facade itself is refused
    at setup with a configuration error, instead of ``complete()`` recursing
    into the same adapter until the process raises ``RecursionError``."""
    plugin = MonitorModel()
    ctx = FakeCtx({"inner": "monitor"}, plugin)
    with pytest.raises(ConfigError) as exc:
        await plugin.setup(cast("Context", ctx))
    assert "monitor: inner must name a different adapter" in str(exc.value)


def test_the_defaults_are_the_structs_defaults():
    """An absent section is the struct's defaults: the same values the
    wrapper used to seed by hand."""
    assert MonitorConfig() == MonitorConfig(
        enabled=True, inner="openai", model="", url="", secret_name="", params={},
        max_retries=2, lookback=12, max_tokens=512,
    )


async def test_a_rate_limited_review_and_followup_wait_once(monkeypatch):
    """Both monitor calls are fail-open, but a transient 429 earns one short
    wait before the wrapper releases its reply."""
    monkeypatch.setattr("coco.monitor._MONITOR_BASE_SECONDS", 0.0)
    final = Message.agent("done", tool_calls=())
    busy = ProviderError("busy", status=429, reason=RATE_LIMITED)
    inner = ScriptedInner(
        give_up(),
        busy,
        monitor_says("CONTINUE: read /app/x"),
        busy,
        final,
    )
    plugin, _ = await monitor(inner)

    reply = await plugin.complete([Message.human("go")], spec=spec(), tools=_TOOLS)

    assert reply is final
    assert len(inner.calls) == 5, "the turn, two failed calls, two retries"
