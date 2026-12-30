"""The compaction plugin: turn folding, decline paths, and the failure path.

The tests drive the hook through the real machinery -- a RealContext, the
pluggy relay, a live bus -- so the argument wiring between the hookspec and
the implementation is part of what is checked. The wall clock is stamped into
the summary; the tests assert presence and type, not the value.
"""

from typing import Any, ClassVar, cast

import pytest
from coco.api.config import AppConfig
from coco.api.errors import CONTEXT_OVERFLOW, RATE_LIMITED, ConfigError, ProviderError
from coco.api.models import (
    Event,
    EventKind,
    ImagePart,
    Message,
    Provenance,
    ToolCall,
    estimate_prompt_tokens,
)
from coco.api.plugin import Plugin
from coco.api.provider import Delta, DeltaKind, ModelSpec
from coco.compaction import Compaction
from coco.core.bus import EventBus

import coco.compaction as compaction_module

from conftest import assembly, plan_of, real_ctx

pytestmark = pytest.mark.anyio


class RecordingModel:
    """A Model that records each prompt, streams scripted fragments, then
    answers, raises, or goes empty."""

    def __init__(
        self,
        reply: str = "summary body",
        error: Exception | None = None,
        deltas: tuple[Delta, ...] = (),
    ) -> None:
        self.calls: list[list[Message]] = []
        self.reply = reply
        self.deltas = deltas
        self.error = error

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        self.calls.append(list(messages))
        if on_delta is not None:
            for delta in self.deltas:
                on_delta(delta)
        if self.error is not None:
            raise self.error
        return Message.agent(self.reply)


class RateLimitedOnce(RecordingModel):
    """Fails its first call with a 429, then answers like ``RecordingModel``."""

    def __init__(self, reply: str = "summary body") -> None:
        super().__init__(reply)
        self._remaining = 1

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        if self._remaining:
            self._remaining -= 1
            self.calls.append(list(messages))
            raise ProviderError("busy", status=429, reason=RATE_LIMITED)
        return await super().complete(
            messages, spec=spec, tools=tools, on_delta=on_delta
        )


class RateLimitedAfterStreaming(RecordingModel):
    """Streams fragments, then fails its first call with a 429; the retry
    streams its own fragments and answers like ``RecordingModel``."""

    def __init__(self, reply: str = "the work so far") -> None:
        super().__init__(reply)
        self._remaining = 1

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        self.calls.append(list(messages))
        if self._remaining:
            self._remaining -= 1
            if on_delta is not None:
                on_delta(Delta(kind=DeltaKind.REASONING, text="FAILED-ATTEMPT-THINKING"))
                on_delta(Delta(kind=DeltaKind.TEXT, text="FAILED-ATTEMPT-BODY"))
            raise ProviderError("busy", status=429, reason=RATE_LIMITED)
        if on_delta is not None:
            on_delta(Delta(kind=DeltaKind.REASONING, text="GOOD-THINKING"))
            on_delta(Delta(kind=DeltaKind.TEXT, text="the work so far"))
        return Message.agent(self.reply)


class Audit(Plugin):
    """A subscriber that records every event the fold emits."""

    provides = ()
    seen: ClassVar[list[Event]] = []

    async def setup(self, ctx):
        async def handler(event: Event) -> None:
            Audit.seen.append(event)

        ctx.subscribe(handler, name="audit")


def _turns(n: int) -> list[Message]:
    """``n`` user turns, one message each."""
    return [Message.human(f"turn {i}") for i in range(n)]


async def _fold(
    messages: list[Message],
    model: RecordingModel,
    config: AppConfig | None = None,
    *,
    trigger: str = "manual",
    budget: int | None = None,
    anchor_from: int = 0,
) -> Any:
    """One hook call through the relay inside a live assembly.

    The hook is async and the assembly carries a bus: the fold emits as it
    runs, so the tests read what it streamed from ``Audit.seen``. The caller
    awaits the answers one by one and takes the first non-``None`` -- the same
    sequential-await loop the drive runs.
    """
    Audit.seen = []
    bus = EventBus()
    folded = None
    failure: BaseException | None = None
    async with assembly(plan_of(Compaction, Audit, config=config), config=config, bus=bus) as (ctx, asm):
        await asm.setup_all()
        try:
            for answer in ctx.hook.session_context(
                messages=messages,
                model=model,
                spec=ModelSpec(id="m"),
                trigger=trigger,
                budget=budget,
                anchor_from=anchor_from,
            ):
                folded = await answer
                if folded is not None:
                    break
        except Exception as exc:
            failure = exc  # re-raised outside, so the assembly does not group it
        await bus.drain()
    if failure is not None:
        raise failure
    return folded


async def test_silent_below_the_fold_line() -> None:
    """A conversation at the fold line declines before any model call."""
    model = RecordingModel()
    assert await _fold(_turns(2), model) is None
    assert model.calls == []
    assert Audit.seen == [], "nothing emitted: the fold never reached the model call"


async def test_folds_all_but_the_last_two_turns() -> None:
    """Three turns fold into [summary, turn 1, turn 2] with one model call."""
    messages = _turns(3)
    model = RecordingModel("the work so far")
    out = await _fold(messages, model)
    assert out is not None
    summary, *kept = out
    assert summary.role == "user"
    assert summary.provenance is Provenance.AGENT
    assert summary.text.startswith("[conversation summary]\n")
    assert summary.text.endswith("the work so far")
    assert isinstance(summary.timestamp, float)
    assert kept == messages[1:]
    assert kept[0] is messages[1]
    assert kept[1] is messages[2]
    assert len(model.calls) == 1
    prompt = model.calls[0]
    assert prompt[0] is messages[0]
    assert prompt[-1].role == "user"
    assert prompt[-1].provenance is Provenance.AGENT
    assert prompt[-1].text == compaction_module._INSTRUCTION
    assert [(e.kind, e.detail) for e in Audit.seen] == [
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
    ], "the fold closes the front's live block with one empty-reply finish"


async def test_an_image_message_reaches_the_summarizer_unchanged() -> None:
    """The fold forwards the old turns as they are: a message with an image
    part reaches the summarizing model with its content tuple intact."""
    image = ImagePart(media_type="image/png", data="aGk=", name="shot.png")
    messages = [Message.human("look", images=(image,)), *_turns(2)]
    model = RecordingModel("the work so far")

    out = await _fold(messages, model)

    assert out is not None
    prompt = model.calls[0]
    assert prompt[0] is messages[0]
    assert isinstance(prompt[0].content, tuple)
    assert prompt[0].content == messages[0].content
    assert prompt[0].images == (image,)
    assert out[0].text.endswith("the work so far")


async def test_declines_on_empty_reply() -> None:
    """A whitespace-only reply is no summary at all; decline, with the live
    block closed by the fold's one empty-reply finish."""
    assert await _fold(_turns(3), RecordingModel(reply="   ")) is None
    assert [(e.kind, e.detail) for e in Audit.seen] == [
        (EventKind.ASSISTANT_FINISHED, {"reply": ""})
    ]


async def test_the_fold_streams_deltas_and_closes_the_live_block(monkeypatch) -> None:
    """The summarizing call streams: reasoning first, then body fragments as
    ``ASSISTANT_DELTA`` events, and the fold ends with one empty-reply
    ``ASSISTANT_FINISHED`` that closes the front's live block."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    model = RecordingModel(
        "the work so far",
        deltas=(
            Delta(kind=DeltaKind.REASONING, text="pondering"),
            Delta(kind=DeltaKind.TEXT, text="the work"),
            Delta(kind=DeltaKind.TEXT, text=" so far"),
        ),
    )
    assert await _fold(_turns(3), model) is not None
    assert [(e.kind, e.detail) for e in Audit.seen] == [
        (EventKind.ASSISTANT_REASONING, {"text": "pondering"}),
        (EventKind.ASSISTANT_DELTA, {"text": "the work"}),
        (EventKind.ASSISTANT_DELTA, {"text": " so far"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
    ]


async def test_the_summary_carries_the_folds_reasoning() -> None:
    """The summarizing call's thinking rides on the summary message: the sink
    holds every reasoning fragment whole, exactly as the loop stamps a turn's
    reply -- ``None`` when the fold streamed none."""
    model = RecordingModel(
        "the work so far",
        deltas=(
            Delta(kind=DeltaKind.REASONING, text="pondering"),
            Delta(kind=DeltaKind.TEXT, text="the work so far"),
        ),
    )
    out = await _fold(_turns(3), model)
    assert out is not None
    summary = out[0]
    assert summary.role == "user"
    assert summary.reasoning == "pondering"
    assert summary.text.endswith("the work so far")

    plain = await _fold(_turns(3), RecordingModel("the work so far"))
    assert plain is not None
    assert plain[0].reasoning is None, "no thinking, no stamp"


async def test_a_model_failure_raises_and_closes_the_live_block() -> None:
    """A provider error propagates -- failure and decline are different
    outcomes -- but the fold still closes the front's live block: what it
    streamed flushes, and one empty-reply ``ASSISTANT_FINISHED`` lands before
    the raise."""
    model = RecordingModel(
        error=RuntimeError("provider down"),
        deltas=(Delta(kind=DeltaKind.TEXT, text="half a summary"),),
    )
    with pytest.raises(RuntimeError, match="provider down"):
        await _fold(_turns(3), model)
    assert len(model.calls) == 1
    assert [(e.kind, e.detail) for e in Audit.seen] == [
        (EventKind.ASSISTANT_DELTA, {"text": "half a summary"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
    ]


async def test_a_rate_limited_fold_waits_and_retries(monkeypatch) -> None:
    """The fold is a semantic operation the user waits on: a 429 earns a wait
    and a retry, and the retry's summary is the fold's answer."""
    monkeypatch.setattr(compaction_module, "_FOLD_BASE_SECONDS", 0.0)
    model = RateLimitedOnce("the work so far")

    out = await _fold(_turns(3), model)

    assert out is not None
    assert out[0].text.endswith("the work so far")
    assert len(model.calls) == 2, "one failed attempt, one retry"
    retries = [e for e in Audit.seen if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [
        {"reason": "rate_limited", "attempt": "1"}
    ]


async def test_a_rate_limited_retry_does_not_carry_the_failed_attempt_into_the_summary(
    monkeypatch,
) -> None:
    """A 429 retry gets a clean coalescer: the failed attempt's streamed
    thinking never rides into the committed summary's ``reasoning``, which
    holds only the answering call's."""
    monkeypatch.setattr(compaction_module, "_FOLD_BASE_SECONDS", 0.0)
    model = RateLimitedAfterStreaming()

    out = await _fold(_turns(3), model)

    assert out is not None
    assert out[0].text.endswith("the work so far")
    assert len(model.calls) == 2, "one failed attempt, one retry"
    assert out[0].reasoning == "GOOD-THINKING"


async def test_keep_turns_one_folds_a_two_turn_chat() -> None:
    """keep_turns = 1 folds a two-turn chat: one old turn becomes the summary."""
    config = AppConfig(plugin_config={"Compaction": {"keep_turns": 1}})
    messages = _turns(2)
    out = await _fold(messages, RecordingModel(), config)
    assert out is not None
    assert len(out) == 2
    assert out[1] is messages[1]
    assert out[0].text.startswith("[conversation summary]")


@pytest.mark.parametrize("keep_turns", ["many", -1], ids=["word", "negative"])
def test_a_keep_turns_the_spec_refuses_is_a_configuration_error(keep_turns: object) -> None:
    """The section converts through ``CompactionConfig`` before any setup: a
    non-numeric or negative keep_turns names the plugin and the field, where
    the fold used to keep its default and assemble anyway."""
    junk = AppConfig(plugin_config={"Compaction": {"keep_turns": keep_turns}})

    with pytest.raises(ConfigError, match=r"\$\.keep_turns") as exc:
        real_ctx(Compaction, config=junk)

    assert "plugin 'Compaction' configuration failed validation" in str(exc.value)


async def test_keep_turns_zero_folds_everything() -> None:
    """keep_turns = 0 folds the whole conversation; the answer is the summary alone."""
    config = AppConfig(plugin_config={"Compaction": {"keep_turns": 0}})
    messages = _turns(2)
    model = RecordingModel()
    out = await _fold(messages, model, config)
    assert out is not None
    assert len(out) == 1
    assert out[0].role == "user"
    assert out[0].provenance is Provenance.AGENT
    assert out[0].text.startswith("[conversation summary]")
    assert len(model.calls) == 1
    assert model.calls[0][:-1] == messages
    assert model.calls[0][-1].text == compaction_module._INSTRUCTION


async def test_a_registered_context_message_is_not_a_turn() -> None:
    """A conversation at keep_turns human turns carrying a registered context
    message declines; one turn over, the fold cuts only at a human turn so the
    context message stays inside the summarized section."""
    context = Message.context("[project memory]\nrepo notes")
    at_line = [
        Message.human("turn 1"),
        context,
        Message.agent("reply 1"),
        Message.human("turn 2"),
        Message.agent("reply 2"),
    ]
    model = RecordingModel()
    assert await _fold(at_line, model) is None
    assert model.calls == []

    messages = [*at_line, Message.human("turn 3"), Message.agent("reply 3")]
    out = await _fold(messages, RecordingModel())
    assert out is not None
    assert out[1:] == messages[3:], "the cut lands on human turn 2, past the context message"
    assert out[1] is messages[3]


async def test_a_prior_summary_is_not_counted_as_a_turn() -> None:
    """A ledger starting with a prior summary and keep_turns human turns
    declines without a model call; one turn over, the cut lands on the last
    human turn, not on the summary or the reply."""
    config = AppConfig(plugin_config={"Compaction": {"keep_turns": 1}})
    first = await _fold(_turns(3), RecordingModel("first summary"), config)
    assert first is not None
    messages = [first[0], Message.human("turn 3"), Message.agent("reply 3")]
    model = RecordingModel("second summary")
    assert await _fold(messages, model, config) is None, "summary + 1 human turn is at the fold line"
    assert model.calls == []

    messages.append(Message.human("turn 4"))
    out = await _fold(messages, RecordingModel("second summary"), config)
    assert out is not None
    assert out[1:] == messages[3:], "keep_turns=1 keeps human turn 4 only"
    assert out[1] is messages[3]


# --- automatic folding: auto gate, reserve, budget-aware folds, repeats ---------


_AUTO = AppConfig(plugin_config={"Compaction": {"auto": True, "reserve_tokens": 10}})


async def _reserve(config: AppConfig) -> list[int | None]:
    """The reserve answers of the shipped strategy inside a live assembly."""
    async with assembly(plan_of(Compaction, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        return list(ctx.hook.session_reserve())


async def test_auto_is_off_by_default_and_declines_automatic_triggers() -> None:
    """A default ``Compaction`` folds only a manual request: its reserve is
    absent and the pressure and overflow triggers return ``None`` without
    reaching the model."""
    assert await _reserve(AppConfig()) == []
    model = RecordingModel()
    messages = _turns(3)
    assert await _fold(messages, model, trigger="pressure", budget=1) is None
    assert await _fold(messages, model, trigger="overflow") is None
    assert model.calls == [], "auto off: no summarizing call for an automatic trigger"
    # The manual request still folds, as it always has.
    assert await _fold(messages, model) is not None
    assert len(model.calls) == 1


async def test_auto_publishes_its_reserve_and_folds_on_pressure() -> None:
    """With auto on, the reserve is published for the loop's threshold and a
    pressure request over the budget folds like the manual one: the summary
    plus the kept tail fit the budget, so keep_turns is honored."""
    assert await _reserve(_AUTO) == [10]
    messages = [Message.human(f"turn {i} " + "x" * 100) for i in range(3)]
    model = RecordingModel("the work so far")
    out = await _fold(messages, model, _AUTO, trigger="pressure", budget=80)
    assert out is not None
    assert out[0].text.endswith("the work so far")
    assert out[1:] == messages[-2:]


async def test_an_overflow_fold_without_a_budget_folds_a_single_turn_transcript() -> None:
    """An overflow call for a model with no declared window arrives without a
    budget: a single human turn followed by tool rounds still folds into the
    summary alone with one summarizing call, while the manual trigger on the
    same transcript stays declined."""
    messages = [
        Message.human("do the task"),
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_file", arguments="{}"),)),
        Message.tool("t1", "file contents"),
        Message.agent("", tool_calls=(ToolCall(id="t2", name="run_tests", arguments="{}"),)),
        Message.tool("t2", "tests pass"),
        Message.agent("done"),
    ]
    config = AppConfig(plugin_config={"Compaction": {"auto": True}})
    model = RecordingModel("the work so far")

    out = await _fold(messages, model, config, trigger="overflow", budget=None)

    assert out is not None
    assert len(out) == 1, "the whole conversation folded into the summary alone"
    assert out[0].text.startswith("[conversation summary]\n")
    assert out[0].text.endswith("the work so far")
    assert len(model.calls) == 1
    assert model.calls[0][:-1] == messages

    manual_model = RecordingModel()
    assert (
        await _fold(messages, manual_model, config, trigger="manual", budget=None)
        is None
    )
    assert manual_model.calls == [], "manual keeps the keep_turns refusal"


async def test_a_pressure_request_within_budget_declines() -> None:
    """A conversation already under the pressure budget is left alone."""
    model = RecordingModel()
    messages = _turns(3)
    out = await _fold(messages, model, _AUTO, trigger="pressure", budget=10_000)
    assert out is None
    assert model.calls == []


async def test_a_pressure_fold_reads_the_sessions_usage_anchor_from() -> None:
    """A post-fold session carries kept-tail usage from before the fold, so
    the loop's anchored estimate crosses the budget while the unanchored one
    does not. The pressure gate must use the session's boundary and fold
    instead of declining."""
    import msgspec.structs

    config = AppConfig(
        plugin_config={"Compaction": {"auto": True, "keep_turns": 2, "reserve_tokens": 10}}
    )
    messages = [
        Message.human("old " + "x" * 400),
        msgspec.structs.replace(
            Message.agent("reply"), usage={"input_tokens": 100, "output_tokens": 5}
        ),
        Message.human("middle " + "x" * 400),
        msgspec.structs.replace(
            Message.agent("kept answer"), usage={"input_tokens": 120, "output_tokens": 5}
        ),
        Message.human("recent question"),
        Message.agent("post-fold reply without usage"),
    ]
    from coco.api.models import estimate_prompt_tokens

    assert estimate_prompt_tokens(messages) <= 200 < estimate_prompt_tokens(
        messages, anchor_from=5
    )
    model = RecordingModel("short summary")

    out = await _fold(
        messages, model, config, trigger="pressure", budget=200, anchor_from=5
    )

    assert out is not None, "the pressure gate folded instead of declining"
    assert out[0].text.endswith("short summary")
    assert out[1:] == messages[2:]
    assert len(model.calls) == 1


async def test_a_budget_aware_fold_drops_the_tail_until_the_result_fits() -> None:
    """When the kept tail alone estimates over the budget, no summary can make
    the standard cut fit, so the fold settles on the whole-conversation cut
    before the model is called: one summarizing call, and its prompt included
    every turn."""
    config = AppConfig(
        plugin_config={"Compaction": {"auto": True, "keep_turns": 2, "reserve_tokens": 10}}
    )
    messages = [Message.human("turn " + "x" * 400) for _ in range(4)]
    model = RecordingModel("short summary")
    # Each turn is ~100 tokens; budget 30 cannot fit even one kept turn, so
    # the cut is decided up front and the fold pays exactly one summarizing
    # call over the whole conversation.
    out = await _fold(messages, model, config, trigger="pressure", budget=30)
    assert out is not None
    assert len(out) == 1, "the kept tail was folded in too to meet the budget"
    assert out[0].text.endswith("short summary")
    assert messages[0] in model.calls[-1], "all turns were summarized"
    assert len(model.calls) == 1, "the cut is settled before the model is called"


async def test_a_budget_fold_ignores_stale_usage_on_the_kept_tail() -> None:
    """A kept-tail reply still carries the usage of its pre-fold call, whose
    prompt size no longer describes the folded list. The budget check reads the
    folded list content-only, so a summary plus the kept tail that fits the
    budget is retained in one summarizing call instead of folding the whole
    conversation."""
    import msgspec

    config = AppConfig(
        plugin_config={"Compaction": {"auto": True, "keep_turns": 2, "reserve_tokens": 10}}
    )
    old = [Message.human("old " + "x" * 400) for _ in range(4)]
    recent_user = Message.human("recent question")
    recent_reply = msgspec.structs.replace(
        Message.agent("recent answer"),
        usage={"input_tokens": 100_000, "output_tokens": 20},
    )
    messages = [*old, recent_user, recent_reply]
    model = RecordingModel("short summary")

    out = await _fold(messages, model, config, trigger="pressure", budget=1000)

    assert out is not None
    assert len(out) == 4, "summary plus the kept tail, not the summary alone"
    assert out[0].text.endswith("short summary")
    assert out[1:] == [old[3], recent_user, recent_reply]
    assert recent_reply in out[1:], "the usage-carrying kept reply survives the fold"
    assert len(model.calls) == 1, "no second summarizing call for the whole conversation"
    # The raw anchored estimate still carries the stale pre-fold prompt size;
    # the content-only check is what fits the budget. Callers applying the
    # fold through ``Session.apply_fold`` record the boundary that excludes it.
    from coco.api.models import estimate_prompt_tokens

    assert estimate_prompt_tokens(out) > 1000
    assert estimate_prompt_tokens(out, anchored=False) <= 1000
    assert estimate_prompt_tokens(out, anchor_from=len(out)) <= 1000

async def test_repeated_fold_feeds_the_earlier_summary_back_in() -> None:
    """A fold after an earlier fold keeps the prior summary as input: the
    second summarizing prompt starts with the previous [conversation summary]
    and the earlier summary is not counted as a kept user turn."""
    config = AppConfig(plugin_config={"Compaction": {"keep_turns": 1}})
    first = await _fold(_turns(4), RecordingModel("first summary"), config)
    assert first is not None
    assert first[0].text.endswith("first summary")
    again = _turns(3)
    messages = [first[0], *again]
    model = RecordingModel("second summary")
    out = await _fold(messages, model, config)
    assert out is not None
    prompt = model.calls[0]
    assert prompt[0] is first[0], "the earlier summary is the first input item"
    assert prompt[-1].text == compaction_module._INSTRUCTION
    assert out[0].text.endswith("second summary")
    assert out[1:] == again[-1:], "keep_turns counts real user turns only"


async def test_an_overflow_fold_summarizes_within_the_real_provider_limit() -> None:
    """A provider refusing prompts over a fixed limit while the declared window
    is optimistic: the overflow fold chunks its summarizing prompts to fit
    under the refusal evidence, the fold lands on the session, and the retried
    call fits too."""
    from coco.agent.capabilities import Loop
    from coco.agent.loop import AgentLoop
    from coco.api.models import Session

    limit = 1600

    class LimitedModel(RecordingModel):
        async def complete(
            self,
            messages: list[Message],
            *,
            spec: ModelSpec,
            tools: Any = None,
            on_delta: Any = None,
        ) -> Message:
            self.calls.append(list(messages))
            if estimate_prompt_tokens(messages, anchored=False) > limit:
                raise ProviderError(
                    "openai: maximum context length exceeded",
                    status=400,
                    reason=CONTEXT_OVERFLOW,
                )
            return Message.agent(self.reply)

    session = Session(id="t")
    session.messages.extend(
        [
            Message.human("old " + "x" * 3600),
            Message.agent("old answer " + "x" * 1600),
            Message.human("recent " + "x" * 3600),
            Message.agent("recent answer " + "x" * 1600),
            Message.human("hi"),
        ]
    )
    config = AppConfig(
        plugin_config={"Compaction": {"auto": True, "reserve_tokens": 1000, "keep_turns": 1}}
    )
    model = LimitedModel("summary body")
    Audit.seen = []
    bus = EventBus()
    async with assembly(
        plan_of(AgentLoop, Compaction, Audit, config=config), config=config, bus=bus
    ) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        await cast(Any, loop).run_turn(
            ctx,
            session,
            model=model,
            spec=ModelSpec(id="m"),
            # Deliberately optimistic: the provider refuses at 1600 tokens.
            context_window=10_000,
        )
        await bus.drain()

    main_calls = [call for call in model.calls if call[-1].text != compaction_module._INSTRUCTION]
    summarizing = [call for call in model.calls if call[-1].text == compaction_module._INSTRUCTION]
    assert estimate_prompt_tokens(main_calls[0], anchored=False) > limit, "the first call was refused"
    assert len(summarizing) >= 2, "the oversized prefix was summarized in chunks"
    assert all(estimate_prompt_tokens(call, anchored=False) <= limit for call in summarizing)
    assert len(main_calls) == 2, "one refused call and one fitting retry"
    assert estimate_prompt_tokens(main_calls[-1], anchored=False) <= limit
    assert main_calls[-1][0].text.startswith("[conversation summary]\n")
    assert session.messages[0].text.startswith("[conversation summary]\n")
    assert session.messages[1] == Message.human("hi")
    notices = [e for e in Audit.seen if e.kind is EventKind.NOTICE]
    assert any((e.detail or {}).get("trigger") == "overflow" for e in notices)
    assert [e for e in Audit.seen if e.kind is EventKind.ERROR] == []
