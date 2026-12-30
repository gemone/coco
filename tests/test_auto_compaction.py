"""The loop's automatic context folding: pre-call pressure and overflow retry.

The loop consults the ``session_context`` extension point on its own in two
places: before every model call when the prompt-token estimate crosses the
model's ``context_window`` minus the strategies' reserve, and once when a
provider call fails with ``context_overflow`` (fold, retry the call once).
These tests drive the shipped loop through the real relay with a fake
``session_context`` strategy that records what it was offered and answers a
scripted fold.
"""

from typing import Any, ClassVar

import pytest
from coco.api.errors import CONTEXT_OVERFLOW, ProviderError
from coco.api.hooks import (
    TRIGGER_MANUAL,
    TRIGGER_OVERFLOW,
    TRIGGER_PRESSURE,
    SessionSpec,
    hookimpl,
)
from coco.api.models import Event, EventKind, Message
from coco.api.plugin import Plugin
from coco.api.provider import Delta, DeltaKind, ModelSpec
from coco.sessions import SessionStore
from msgspec.structs import replace
from test_agent import ScriptedModel, Streamed, TurnOutcome, scripted_turn

pytestmark = pytest.mark.anyio


class FoldingStrategy(Plugin):
    """A trigger-aware ``session_context`` double.

    Records every call's ``(trigger, budget, anchor_from, messages)``; answers
    the scripted fold (``None`` declines, an exception raises). ``reserve`` is
    what ``session_reserve`` publishes; ``None`` declines the reserve hook.
    """

    provides = ()
    calls: ClassVar[list[tuple[str, int | None, int, list[Message]]]] = []
    reserve: ClassVar[int | None] = None
    fold: ClassVar[list[Message] | None] = None
    failure: ClassVar[Exception | None] = None

    async def setup(self, ctx):
        ctx.register_hookspecs(SessionSpec)
        ctx.register_hooks(self)

    @hookimpl
    def session_reserve(self) -> int | None:
        return type(self).reserve

    @hookimpl
    async def session_context(
        self,
        messages: list[Message],
        model: Any,
        spec: ModelSpec,
        trigger: str,
        budget: int | None,
        anchor_from: int,
    ) -> list[Message] | None:
        type(self).calls.append((trigger, budget, anchor_from, list(messages)))
        if type(self).failure is not None:
            raise type(self).failure  # type: ignore[misc]
        return type(self).fold


def _reset(strategy: type[FoldingStrategy], *, reserve: int | None, fold: list[Message] | None) -> None:
    strategy.calls = []
    strategy.reserve = reserve
    strategy.fold = fold
    strategy.failure = None


def _folded() -> list[Message]:
    return [Message.context("[conversation summary]\nfolded"), Message.human("tail")]


def _notices(outcome: TurnOutcome) -> list[Event]:
    return [e for e in outcome.events if e.kind is EventKind.NOTICE]


def _errors(outcome: TurnOutcome) -> list[Event]:
    return [e for e in outcome.events if e.kind is EventKind.ERROR]


async def test_below_pressure_threshold_never_consults_the_hook() -> None:
    """The prompt estimate stays under ``context_window - reserve``: the hook
    is not consulted at all, the ledger is untouched, and the call runs on the
    original messages."""
    _reset(FoldingStrategy, reserve=50, fold=_folded())

    outcome = await scripted_turn(
        Message.agent("done"),
        context_window=1000,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    assert FoldingStrategy.calls == [], "no pressure crossing: never consulted"
    assert [m.text for m in outcome.session.messages] == ["hi", "done"]
    assert ScriptedModel.messages_seen[0][-1] == Message.human("hi")
    assert _notices(outcome) == []


async def test_above_pressure_threshold_folds_before_the_call() -> None:
    """The estimate crosses ``context_window - reserve``: the hook is consulted
    with the pressure trigger and the threshold as its budget, the fold
    replaces the ledger and is what the model call sends, and a user-visible
    NOTICE is emitted."""
    _reset(FoldingStrategy, reserve=50, fold=_folded())
    est = _folded()

    outcome = await scripted_turn(
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=100,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    [trigger, budget, anchor_from, offered] = FoldingStrategy.calls[0]
    assert (trigger, budget, anchor_from) == (TRIGGER_PRESSURE, 50, 0)
    assert offered[0].text == "x" * 1000
    assert ScriptedModel.messages_seen[0] == est, (
        "the call runs on the folded ledger the hook returned"
    )
    assert [m.text for m in outcome.session.messages] == [
        "[conversation summary]\nfolded",
        "tail",
        "done",
    ]
    [notice] = _notices(outcome)
    assert notice.detail is not None
    assert notice.detail["trigger"] == TRIGGER_PRESSURE
    assert notice.detail["reason"] == "auto_compact"
    assert "context compacted automatically" in notice.detail["text"]


async def test_the_pressure_fold_forwards_the_sessions_usage_anchor_from() -> None:
    """The loop hands the session's ``usage_anchor_from`` boundary to the
    ``session_context`` hook so its pressure gate estimates the way the loop
    did."""
    _reset(FoldingStrategy, reserve=50, fold=_folded())

    outcome = await scripted_turn(
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=100,
        usage_anchor_from=5,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    [call] = FoldingStrategy.calls
    assert call[0] == TRIGGER_PRESSURE
    assert call[2] == 5, "the hook received the session's usage_anchor_from"


async def test_a_declined_pressure_fold_leaves_the_call_alone() -> None:
    """The hook declines (``None``): the ledger stays as it was and the call
    proceeds unchanged with no notice."""
    _reset(FoldingStrategy, reserve=50, fold=None)

    outcome = await scripted_turn(
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=100,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    assert [call[0] for call in FoldingStrategy.calls] == [TRIGGER_PRESSURE]
    assert [m.role for m in outcome.session.messages] == ["user", "user", "assistant"]
    assert _notices(outcome) == []


async def test_no_reserve_means_the_trigger_is_the_window() -> None:
    """Without a declared reserve the threshold is the window itself: an
    estimate under the window does not consult the hook."""
    _reset(FoldingStrategy, reserve=None, fold=_folded())

    outcome = await scripted_turn(
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=1000,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    assert FoldingStrategy.calls == []


async def test_overflow_folds_once_and_retries_the_call() -> None:
    """A provider context-overflow failure consults the hook once with the
    overflow trigger and retries the call on the folded ledger; the retry
    succeeds and the turn continues."""
    _reset(FoldingStrategy, reserve=None, fold=_folded())
    est = _folded()
    first = ProviderError("openai: too long", status=400, reason=CONTEXT_OVERFLOW)

    outcome = await scripted_turn(
        first,
        Message.agent("done"),
        context_window=100,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    [trigger, budget, _anchor_from, _offered] = FoldingStrategy.calls[0]
    assert trigger == TRIGGER_OVERFLOW
    assert budget == 100, "the retry folds against the window when no reserve is declared"
    assert len(ScriptedModel.messages_seen) == 2, "one refused call, one retry"
    assert ScriptedModel.messages_seen[1] == est
    assert outcome.session.messages[-1].text == "done"
    [notice] = _notices(outcome)
    assert notice.detail is not None
    assert notice.detail["trigger"] == TRIGGER_OVERFLOW
    assert notice.detail["reason"] == "overflow_compact"
    assert not _errors(outcome)


async def test_overflow_retry_resets_the_sink_so_refused_thinking_does_not_leak() -> None:
    """A streaming attempt refused for context overflow must not ride its
    thinking into the committed reply: the overflow retry re-arms the caller's
    sink and marks the attempt boundary with a RETRY, so the reply that lands
    carries only the retry's reasoning and the live block resets between the
    refused attempt's partial text and the retry's answer."""
    _reset(FoldingStrategy, reserve=None, fold=_folded())
    refused = ProviderError("openai: too long", status=400, reason=CONTEXT_OVERFLOW)
    first = Streamed(
        refused,
        (
            Delta(kind=DeltaKind.REASONING, text="OLD-THINK"),
            Delta(kind=DeltaKind.TEXT, text="PARTIAL"),
        ),
    )
    retry = Streamed(
        Message.agent("done"),
        (
            Delta(kind=DeltaKind.REASONING, text="NEW-THINK"),
            Delta(kind=DeltaKind.TEXT, text="done"),
        ),
    )

    outcome = await scripted_turn(
        first,
        retry,
        context_window=100,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    assert outcome.session.messages[-1].reasoning == "NEW-THINK", (
        "the refused attempt's thinking must not ride into the committed reply"
    )
    events = outcome.events
    deltas = [
        (e.detail or {}).get("text")
        for e in events
        if e.kind is EventKind.ASSISTANT_DELTA
    ]
    assert deltas == ["PARTIAL", "done"], "the live body keeps both attempts' text"
    partial_at = next(
        i for i, e in enumerate(events)
        if e.kind is EventKind.ASSISTANT_DELTA and (e.detail or {}).get("text") == "PARTIAL"
    )
    done_at = next(
        i for i, e in enumerate(events)
        if e.kind is EventKind.ASSISTANT_DELTA and (e.detail or {}).get("text") == "done"
    )
    boundaries = [
        e.detail for e in events[partial_at:done_at] if e.kind is EventKind.RETRY
    ]
    assert boundaries == [{"reason": "context_overflow", "attempt": "1"}], (
        "the retry marks its attempt boundary between the two body emissions"
    )


async def test_a_declined_overflow_fold_surfaces_the_original_error() -> None:
    """The hook declines the overflow fold: the original provider error is
    raised unchanged and the turn ends, with no retry."""
    _reset(FoldingStrategy, reserve=None, fold=None)
    original = ProviderError("anthropic: prompt is too long", status=400, reason=CONTEXT_OVERFLOW)

    outcome = await scripted_turn(original, extra_plugins={"folding": FoldingStrategy})

    assert outcome.failure is original, "the exact error object surfaces"
    assert len(ScriptedModel.messages_seen) == 1, "no retry after a decline"
    assert _notices(outcome) == []
    assert [e.detail for e in _errors(outcome)] == [
        {"category": CONTEXT_OVERFLOW, "status": "400", "text": str(original)}
    ]


async def test_a_failing_overflow_hook_surfaces_the_original_error() -> None:
    """A hook that raises on overflow is reported as a compaction error and the
    original provider error surfaces unchanged -- the turn ends, no retry."""
    _reset(FoldingStrategy, reserve=None, fold=None)
    FoldingStrategy.failure = RuntimeError("hook exploded")
    original = ProviderError("openai: too long", status=400, reason=CONTEXT_OVERFLOW)

    outcome = await scripted_turn(original, extra_plugins={"folding": FoldingStrategy})

    assert outcome.failure is original
    assert len(ScriptedModel.messages_seen) == 1
    categories = [e.detail["category"] for e in _errors(outcome) if e.detail]
    assert "compaction" in categories
    assert CONTEXT_OVERFLOW in categories


async def test_a_second_overflow_surfaces_the_original_error() -> None:
    """The retry overflows again: the hook was consulted once, the call tried
    twice, and the original error surfaces unchanged (no retry loop)."""
    _reset(FoldingStrategy, reserve=None, fold=_folded())
    original = ProviderError("openai: too long", status=400, reason=CONTEXT_OVERFLOW)
    again = ProviderError("openai: still too long", status=400, reason=CONTEXT_OVERFLOW)

    outcome = await scripted_turn(
        original,
        again,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is original
    assert [call[0] for call in FoldingStrategy.calls] == [TRIGGER_OVERFLOW]
    assert len(ScriptedModel.messages_seen) == 2, "one try, one retry, no loop"
    assert _notices(outcome), "the fold happened before the retry"


async def test_an_ordinary_provider_error_never_consults_the_hook() -> None:
    """A non-overflow provider error -- auth, a 5xx -- is not a fold trigger."""
    _reset(FoldingStrategy, reserve=None, fold=_folded())
    refusal = ProviderError("openai: invalid key", status=401, reason="auth")

    outcome = await scripted_turn(
        refusal,
        context_window=100,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is refusal
    assert FoldingStrategy.calls == []
    assert len(ScriptedModel.messages_seen) == 1


async def test_a_pressure_fold_that_raises_reports_and_calls_on(coco_home, monkeypatch, tmp_path):
    """A broken pressure hook does not abort the turn: one compaction ERROR is
    reported and the call proceeds on the unfolded ledger."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    _reset(FoldingStrategy, reserve=50, fold=None)
    FoldingStrategy.failure = RuntimeError("hook exploded")

    outcome = await scripted_turn(
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=100,
        extra_plugins={"folding": FoldingStrategy},
    )

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    assert any(e.detail and e.detail.get("category") == "compaction" for e in _errors(outcome))
    assert _notices(outcome) == []


async def test_an_auto_fold_persists_a_compact_line(coco_home, monkeypatch, tmp_path):
    """An automatic fold lands through the session store exactly like
    ``/compact``: a compact line carrying the folded list."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    _reset(FoldingStrategy, reserve=50, fold=_folded())

    outcome = await scripted_turn(
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=100,
        extra_plugins={"folding": FoldingStrategy, "sessions": SessionStore},
    )

    assert outcome.failure is None
    files = list((tmp_path / "sessions" / "sessions").glob("*.jsonl"))
    assert len(files) == 1
    import json

    lines = [json.loads(line) for line in files[0].read_text().splitlines()]
    kinds = [line["kind"] for line in lines]
    assert "compact" in kinds, "the fold landed as a compact line"
    compact = next(line for line in lines if line["kind"] == "compact")
    assert [m["content"] for m in compact["messages"]] == [
        "[conversation summary]\nfolded",
        "tail",
    ]


async def test_the_old_three_arg_implementation_still_works() -> None:
    """An implementation declaring only ``(messages, model, spec)`` registers
    and is called by the loop's manual path alongside a trigger-aware one:
    compatibility with existing strategies holds."""

    class Legacy(Plugin):
        provides = ()
        calls: ClassVar[list[list[Message]]] = []

        async def setup(self, ctx):
            ctx.register_hookspecs(SessionSpec)
            ctx.register_hooks(self)

        @hookimpl
        async def session_context(self, messages, model, spec):
            type(self).calls.append(list(messages))

    Legacy.calls = []
    from conftest import assembly, plan_of

    async with assembly(plan_of(Legacy)) as (ctx, asm):
        await asm.setup_all()
        answers = list(
            ctx.hook.session_context(
                messages=[Message.human("hi")],
                model=ScriptedModel(),
                spec=ModelSpec(id="m"),
                trigger=TRIGGER_MANUAL,
                budget=None,
                anchor_from=0,
            )
        )
        assert await answers[0] is None
    assert len(Legacy.calls) == 1


async def test_the_relay_delivers_trigger_and_budget_alongside_a_legacy_implementation() -> None:
    """The hook relaying the extended contract hands every trigger-aware
    implementation the trigger and budget as declared, while an implementation
    still declaring only ``(messages, model, spec)`` registers beside it and is
    called as before -- existing implementations stay compatible."""
    import pluggy

    from coco.api.hooks import PLUGGY_PROJECT

    seen: list[tuple[str, tuple[str, int | None, int] | tuple[str, None]]] = []

    class Aware:
        @hookimpl
        async def session_context(self, messages, model, spec, trigger, budget, anchor_from):
            seen.append(("aware", (trigger, budget, anchor_from)))

    class Legacy:
        @hookimpl
        async def session_context(self, messages, model, spec):
            seen.append(("legacy", ("", None)))

    pm = pluggy.PluginManager(PLUGGY_PROJECT)
    pm.add_hookspecs(SessionSpec)
    pm.register(Legacy(), name="legacy")
    pm.register(Aware(), name="aware")

    answers = list(
        pm.hook.session_context(
            messages=[Message.human("hi")],
            model=ScriptedModel(),
            spec=ModelSpec(id="m"),
            trigger=TRIGGER_PRESSURE,
            budget=1234,
            anchor_from=3,
        )
    )
    results = [await answer for answer in answers]

    assert results == [None, None]
    assert seen == [("aware", (TRIGGER_PRESSURE, 1234, 3)), ("legacy", ("", None))]


async def test_the_shipped_strategy_folds_automatically_when_auto_is_on() -> None:
    """With ``compaction: {auto: true}`` the loop's pre-call pressure check
    consults the shipped strategy, the summarizing call runs, and the main
    call receives the folded ledger."""
    from coco.compaction import Compaction

    outcome = await scripted_turn(
        Message.agent("summary body"),
        Message.agent("done"),
        session_messages=[Message.human("x" * 1000)],
        context_window=100,
        plugin_config={"compaction": {"auto": True, "reserve_tokens": 50, "keep_turns": 2}},
        extra_plugins={"compaction": Compaction},
    )

    assert outcome.failure is None
    assert len(ScriptedModel.messages_seen) == 2, "one summarizing call, one main call"
    summary_prompt = ScriptedModel.messages_seen[0]
    assert summary_prompt[0].text == "x" * 1000
    assert "Summarize" in summary_prompt[-1].text
    main_prompt = ScriptedModel.messages_seen[1]
    assert main_prompt[0].text.startswith("[conversation summary]\n")
    assert main_prompt[0].text.endswith("summary body")
    assert main_prompt[-1].text == "hi"
    assert [n.detail["trigger"] for n in _notices(outcome) if n.detail is not None] == [TRIGGER_PRESSURE]
    assert outcome.session.messages[-1].text == "done"


async def test_the_shipped_strategy_leaves_short_conversations_alone() -> None:
    """With auto on and the estimate under the threshold, the shipped strategy
    is never reached and no summarizing call happens."""
    from coco.compaction import Compaction

    outcome = await scripted_turn(
        Message.agent("done"),
        context_window=10_000,
        plugin_config={"compaction": {"auto": True, "reserve_tokens": 1000}},
        extra_plugins={"compaction": Compaction},
    )

    assert outcome.failure is None
    assert len(ScriptedModel.messages_seen) == 1, "no summarizing call"
    assert _notices(outcome) == []


async def test_a_fold_does_not_anchor_the_next_pressure_check_on_kept_tail_usage() -> None:
    """A kept-tail reply still carries the usage of its pre-fold call. After
    the fold its ledger fits the budget content-only, so the pre-call check
    between tool rounds must read the folded ledger the same way instead of
    re-anchoring on that pre-fold size and folding a second time."""
    from coco.api.models import ToolCall
    from coco.compaction import Compaction

    old = [Message.human(f"old {i} " + "x" * 200) for i in range(3)]
    recent_reply = replace(
        Message.agent("recent answer"),
        usage={"input_tokens": 5000, "output_tokens": 20},
    )
    tool_reply = Message.agent(
        "", tool_calls=(ToolCall(id="t1", name="read_thing", arguments="{}"),)
    )

    outcome = await scripted_turn(
        Message.agent("summary body"),
        tool_reply,
        Message.agent("done"),
        session_messages=[*old, Message.human("recent question"), recent_reply],
        context_window=2000,
        plugin_config={"compaction": {"auto": True, "reserve_tokens": 500, "keep_turns": 2}},
        extra_plugins={"compaction": Compaction},
    )

    assert outcome.failure is None
    summarizing = [
        m
        for m in ScriptedModel.messages_seen
        if m and m[-1].text.startswith("Summarize")
    ]
    assert len(summarizing) == 1, "one summarizing call, not a second fold after the first"
    notices = _notices(outcome)
    assert len(notices) == 1
    assert notices[0].detail is not None
    assert notices[0].detail["trigger"] == TRIGGER_PRESSURE
    assert len(ScriptedModel.messages_seen) == 3, "one summary call, two main calls"
    # The kept tail keeps its usage as audit data; the fold boundary excludes
    # it from anchoring the estimate, and the first reply appended after the
    # fold is where anchoring resumes.
    kept = next(m for m in outcome.session.messages if m.text == "recent answer")
    assert kept.usage == {"input_tokens": 5000, "output_tokens": 20}
    first_after_fold = next(
        index
        for index, message in enumerate(outcome.session.messages)
        if message.timestamp is not None and message.role == "assistant"
    )
    assert outcome.session.usage_anchor_from == first_after_fold
    assert outcome.session.messages[first_after_fold].tool_calls
    assert outcome.session.messages[-1].text == "done"
