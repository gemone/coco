"""The per-call audit trail and the round-budget capilogue.

Feature A pins the normalization contract at each provider boundary --
``finish_reason`` and ``usage`` on the assistant ``Message`` -- and its
survival through the session store. Feature B pins the loop semantics that
consume it: the capilogue round that lands an over-budget turn and the
bounded, re-arming retry budget for incomplete replies -- empty bodies and
tool calls that leaked into the text channel.
"""

import json
import re
from collections.abc import Mapping
from typing import Any, ClassVar

import pytest
from msgspec.structs import replace

from coco.agent.loop import (
    _CAPILOGUE_PROMPT,
    _DEGENERATE_NUDGE,
    _DEGENERATE_REPLY_MARKER,
    _EMPTY_NUDGE,
    _EMPTY_REPLY_MARKER,
    _FINAL_ANSWER_NUDGE,
    _GUARD_NUDGE,
    _LENGTH_CONTINUE_PROMPT,
    _LENGTH_LIMIT_MARKER,
    _STRICT_CAPILOGUE_PROMPT,
    _TOOL_RESULT_CHARS,
    _TRUNCATED_NUDGE,
    _UNPARSED_NUDGE,
    _UNPARSED_REPLY_MARKER,
    _WORK_GUARD_STOP,
    _failed_exit,
    _no_info,
)
from coco.api.errors import RATE_LIMITED, ProviderError
from coco.api.hooks import TurnSnapshot, TurnVerdict, hookimpl
from coco.api.models import EventKind, Message, Session, ToolCall
from coco.api.provider import Delta, DeltaKind
from coco.api.tools import Tool, ToolPlugin
from coco.provider_anthropic.convert import (
    MessagesStreamAccumulator,
    from_messages_response,
    to_messages,
)
from coco.provider_openai.convert import ChatStreamAccumulator, from_chat_completion
from coco.provider_openai.convert_responses import ResponsesStreamAccumulator
from coco.work_guard import _NUDGE_TEXT, WorkGuard
from test_agent import (
    FinishReview,
    PerCallReviewer,
    RecordingGuard,
    ScriptedModel,
    Streamed,
    StrictTool,
    StrictTools,
    ThingTool,
    WriteTool,
    scripted_turn,
)
from test_sessions_store import _lines, store_dir, store_for

pytestmark = pytest.mark.anyio


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    """A relocated user data home: the store lands here, never in the
    developer's real home."""
    home = tmp_path / "data"
    home.mkdir()
    monkeypatch.setenv("COCO_DATA_HOME", str(home))
    return home


# --- the ledger round trip ----------------------------------------------------------


async def test_audited_messages_round_trip_through_the_session_store(data_home):
    """``finish_reason`` and ``usage`` land in the line and come back equal;
    a message without them keeps the keys out, like ``ts`` and ``reasoning``."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(
        replace(
            Message.agent("done"),
            finish_reason="stop",
            usage={"input_tokens": 12, "output_tokens": 34},
        )
    )
    session.append(Message.human("plain"))
    store.turn_done(session)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    landed = lines[1]["messages"]
    assert landed[0]["finish_reason"] == "stop"
    assert landed[0]["usage"] == {"input_tokens": 12, "output_tokens": 34}
    assert "usage" not in landed[1] and "finish_reason" not in landed[1]

    loaded = store.load(session.id)
    assert list(loaded.messages) == list(session.messages)


async def test_an_old_session_without_audit_fields_still_loads(data_home):
    """Old transcripts carry no ``finish_reason``/``usage`` keys: the fields
    default to ``None`` and the fold stays decodable."""
    home = store_dir(data_home)
    home.mkdir(parents=True)
    line = {
        "seq": 0,
        "kind": "turn",
        "updated": "2024-01-01 09:00:00",
        "messages": [
            {"role": "user", "provenance": "human", "content": "hi"},
            {
                "role": "assistant",
                "provenance": "agent",
                "content": "done",
                "tool_calls": [{"id": "t1", "name": "find", "arguments": "{}"}],
            },
            {"role": "tool", "provenance": "tool", "content": "out", "tool_call_id": "t1"},
        ],
    }
    (home / "old.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")

    store = await store_for()
    loaded = store.load("old")

    assert [m.text for m in loaded.messages] == ["hi", "done", "out"]
    assert all(m.finish_reason is None and m.usage is None for m in loaded.messages)


# --- session transactions ---------------------------------------------------------


async def test_the_store_forks_a_session_into_a_fresh_id_with_its_history(data_home):
    """``fork`` branches a stored conversation: a new uuid4 id, reserved and
    seeded with the copied history as one line, while the source file and the
    source session stay exactly as they were."""
    store = await store_for()
    source = Session(id="cli")
    store.begin(source)
    source.append(Message.human("hello"))
    source.append(Message.agent("hi"))
    store.turn_done(source)
    before = list(source.messages)

    forked = store.fork(source)

    assert re.fullmatch(r"[0-9a-f]{32}", forked.id)
    assert forked.id != source.id
    assert list(forked.messages) == before
    assert list(source.messages) == before, "the source is untouched"
    assert {info.id for info in store.list_sessions()} == {source.id, forked.id}

    lines = _lines(store_dir(data_home) / f"{forked.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn"], "one seeded line"
    assert [m["content"] for m in lines[1]["messages"]] == ["hello", "hi"]
    assert list(store.load(forked.id).messages) == before


async def test_dropping_a_session_removes_its_file_assets_and_listing(data_home):
    """``drop`` is rollback cleanup: transcript, sidecar assets and the live
    cursor go; an unknown id is an idempotent no-op, so an unwinding caller
    never fails on a branch that never landed."""
    store = await store_for()
    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("hi"))
    store.turn_done(session)
    path = store_dir(data_home) / f"{session.id}.jsonl"
    assets = store_dir(data_home) / "assets" / session.id
    assets.mkdir(parents=True)
    (assets / "asset.png").write_bytes(b"x")
    store.load(session.id)  # warm the live cursor

    store.drop(session.id)

    assert not path.exists()
    assert not assets.exists()
    assert store.list_sessions() == ()
    with pytest.raises(ValueError, match="no session starts with"):
        store.load(session.id)
    store.drop(session.id)  # a second drop is a no-op


async def test_adopt_commits_a_fork_and_lands_only_the_delta(data_home):
    """``adopt`` is the store-level commit: the target takes the source's
    messages, and ``turn_done`` writes only what the target had not landed --
    one line for the new reply, not a rewritten transcript."""
    store = await store_for()
    target = Session(id="cli")
    store.begin(target)
    target.append(Message.human("question"))
    store.turn_done(target)
    fork = target.fork()
    fork.append(Message.agent("reply"))

    store.adopt(fork, target)

    lines = _lines(store_dir(data_home) / f"{target.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn", "turn"]
    assert [m["content"] for m in lines[2]["messages"]] == ["reply"], "only the delta"
    loaded = store.load(target.id)
    assert [m.content for m in loaded.messages] == ["question", "reply"]


# --- the openai chat audit ----------------------------------------------------------


def test_an_openai_stream_records_finish_reason_and_usage():
    """The tool_calls finish chunk and the terminal usage-only chunk both
    land: the reply carries the finish token and the normalized usage."""
    accumulator = ChatStreamAccumulator()
    for chunk in [
        {"choices": [{"delta": {"role": "assistant", "content": "Lo"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "c1", "function": {"name": "find", "arguments": "{}"}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}},
    ]:
        accumulator.feed(chunk)

    reply = accumulator.message()

    assert reply.text == "Lo"
    assert reply.finish_reason == "tool_calls"
    assert reply.usage == {"input_tokens": 3, "output_tokens": 5}


def test_an_openai_stream_records_a_length_finish():
    """A stream cut at the token limit keeps ``length`` as the finish token,
    with no usage to record."""
    accumulator = ChatStreamAccumulator()
    accumulator.feed({"choices": [{"delta": {"content": "half"}, "finish_reason": "length"}]})

    reply = accumulator.message()

    assert reply.finish_reason == "length"
    assert reply.usage is None


def test_an_openai_buffered_response_records_finish_reason_and_usage():
    """The buffered path maps the same audit fields by the same contract."""
    response = {
        "choices": [
            {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "content_filter"}
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 9},
    }

    reply = from_chat_completion(response)

    assert reply.text == "ok"
    assert reply.finish_reason == "content_filter"
    assert reply.usage == {"input_tokens": 7, "output_tokens": 9}


# --- the responses audit ------------------------------------------------------------


def test_a_responses_stream_records_usage_and_a_tool_calls_finish():
    """``response.completed`` supplies usage and status: ``completed`` maps
    to ``stop``, or ``tool_calls`` when the reply carries calls."""
    accumulator = ResponsesStreamAccumulator()
    accumulator.feed({"type": "response.output_text.delta", "delta": "body"})
    accumulator.feed(
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "body"}]},
                    {"type": "function_call", "call_id": "c1", "name": "find", "arguments": "{}"},
                ],
                "usage": {"input_tokens": 11, "output_tokens": 13},
            },
        }
    )

    reply = accumulator.message()

    assert reply.finish_reason == "tool_calls"
    assert reply.usage == {"input_tokens": 11, "output_tokens": 13}


def test_a_responses_incomplete_stream_finishes_length():
    """``response.incomplete`` with ``max_output_tokens`` maps to ``length`` --
    the audit names the limit that cut the reply."""
    accumulator = ResponsesStreamAccumulator()
    accumulator.feed(
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "cut"}]}],
            },
        }
    )

    reply = accumulator.message()

    assert reply.finish_reason == "length"
    assert reply.usage is None


# --- the anthropic audit ------------------------------------------------------------


def test_an_anthropic_stream_records_stop_reason_and_usage():
    """``message_start`` reports the input tokens, ``message_delta`` the stop
    reason and the output tokens; both halves land on the reply."""
    accumulator = MessagesStreamAccumulator()
    for event in [
        {
            "type": "message_start",
            "message": {
                "id": "m1",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hey"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    ]:
        accumulator.feed(event)

    reply = accumulator.message()

    assert reply.text == "hey"
    assert reply.finish_reason == "length"
    assert reply.usage == {"input_tokens": 10, "output_tokens": 20}


def test_an_anthropic_stop_reason_normalizes_to_the_audit_tokens():
    """Known stop reasons map into the openai-style tokens; an unknown one
    passes through as reported, and a missing one keeps ``None``."""
    for stop, finish in [
        ("max_tokens", "length"),
        ("end_turn", "stop"),
        ("tool_use", "tool_calls"),
        ("pause_turn", "pause_turn"),
    ]:
        reply = from_messages_response({"content": [{"type": "text", "text": "x"}], "stop_reason": stop})
        assert reply.finish_reason == finish

    plain = from_messages_response({"content": [{"type": "text", "text": "x"}]})
    assert plain.finish_reason is None
    assert plain.usage is None


def test_an_anthropic_response_records_usage():
    reply = from_messages_response(
        {
            "content": [{"type": "text", "text": "looking"}],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 4, "output_tokens": 6},
        }
    )

    assert reply.finish_reason == "tool_calls"
    assert reply.usage == {"input_tokens": 4, "output_tokens": 6}


def test_anthropic_wire_mapping_merges_consecutive_user_turns():
    """The ledger's corrective prompts may follow a user turn or a tool
    result directly: the mapping merges them into the same user message,
    keeping the strict alternation the Messages API demands."""
    merged = to_messages([Message.human("hi"), Message.human(_TRUNCATED_NUDGE)])
    assert merged == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "text", "text": _TRUNCATED_NUDGE},
            ],
        }
    ]

    with_tool_result = to_messages(
        [
            Message.agent("", tool_calls=(ToolCall(id="t1", name="find"),)),
            Message.tool("t1", "(round limit reached)"),
            Message.human(_CAPILOGUE_PROMPT),
        ]
    )
    assert with_tool_result == [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "find", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "(round limit reached)"},
                {"type": "text", "text": _CAPILOGUE_PROMPT},
            ],
        },
    ]


# --- the truncated-empty guard ------------------------------------------------------


def truncated() -> Message:
    """An empty, tool-less reply cut at the token limit."""
    return replace(Message.agent(""), finish_reason="length")


async def test_a_truncated_empty_reply_recovers_with_one_corrective_message():
    """The guard fires once, as a transaction: the corrective prompt is
    call-time only, the truncated reply never lands, and the retry's reply is
    the ledger's sole addition. The trace keeps the scaffolding."""
    outcome = await scripted_turn(truncated(), Message.agent("the answer"))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "one retry follows the truncated call"
    assert [m.content for m in outcome.session.messages] == ["hi", "the answer"]
    first, retry = ScriptedModel.messages_seen
    assert [m.text for m in first] == ["hi"], "the truncated attempt saw no corrective"
    assert [m.text for m in retry] == ["hi", _TRUNCATED_NUDGE], "the retry sees it"

    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in corrections] == [
        {"text": _TRUNCATED_NUDGE, "reason": "truncated_empty"}
    ]
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [{"reason": "truncated_empty", "attempt": "1"}]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "the answer"}
    assistant_finishes = [
        e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED
    ]
    assert [e.detail for e in assistant_finishes] == [
        {"reply": "the answer", "model": "scripted"}
    ], (
        "one finish for the committed retry; the discarded attempt has none"
    )


async def test_a_persistently_truncated_model_ends_after_the_retries():
    """The retry budget is spent: each still-empty reply earns one more
    corrective call, none is committed -- no empty assistant message lands --
    and the turn closes on the explicit marker. The marker path emits one
    empty finish so the front can close the live block its discarded calls
    opened."""
    outcome = await scripted_turn(truncated(), truncated(), truncated())

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3, "two retries, then the marker"
    assert [m.role for m in outcome.session.messages] == ["user"], (
        "neither empty reply nor the corrective prompt lands"
    )
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": _TRUNCATED_NUDGE, "reason": "truncated_empty"},
        {"text": _TRUNCATED_NUDGE, "reason": "truncated_empty"},
    ]
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [
        {"reason": "truncated_empty", "attempt": "1"},
        {"reason": "truncated_empty", "attempt": "2"},
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _EMPTY_REPLY_MARKER}
    assistant_finishes = [
        e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED
    ]
    assert [e.detail for e in assistant_finishes] == [{"reply": ""}]


async def test_a_committed_round_re_arms_the_truncated_retry():
    """The retry budget is per attempt pair, not per turn: a retry that lands
    with a tool call makes progress, the round re-arms the guard, and a later
    truncation in the same turn gets its corrective call instead of closing
    on the marker."""
    outcome = await scripted_turn(
        truncated(),
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        truncated(),
        Message.agent("the answer"),
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 4, "the committed round re-armed"
    assert ThingTool.ran_with == [{}], "the retry's call ran, as usual"
    assert [(m.role, m.content) for m in outcome.session.messages] == [
        ("user", "hi"),
        ("assistant", ""),
        ("tool", "the content"),
        ("assistant", "the answer"),
    ]
    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [(e.detail or {}).get("reason") for e in corrections] == [
        "truncated_empty",
        "truncated_empty",
    ]
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [
        {"reason": "truncated_empty", "attempt": "1"},
        {"reason": "truncated_empty", "attempt": "1"},
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "the answer"}


async def test_a_length_cut_reply_is_continued_to_one_assistant_message():
    """A tool-less reply cut at the output limit is continued inside the
    turn: the partial text rides the next call as the assistant turn with a
    call-time-only continuation prompt, the continuation's text is joined
    onto it, and the joined text lands as the turn's one assistant message.
    A chain that never stops closes on the length-limit marker once the
    budget is spent."""
    partial = "Here is the plan:\n1. step one\n2. step"
    cut = replace(Message.agent(partial), finish_reason="length")
    joined = f"{partial} two\n3. step three"
    outcome = await scripted_turn(cut, Message.agent(" two\n3. step three"))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "one continuation call"
    assert [m.content for m in outcome.session.messages] == ["hi", joined], (
        "the joined text lands as one assistant message"
    )
    continuation = ScriptedModel.messages_seen[1]
    assert [m.text for m in continuation] == ["hi", partial, _LENGTH_CONTINUE_PROMPT], (
        "the partial is the assistant turn; the prompt is call-time only"
    )
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": _LENGTH_CONTINUE_PROMPT, "reason": "length_continuation"}
    ]
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [{"reason": "length_continuation", "attempt": "1"}]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": joined}

    spent = await scripted_turn(
        replace(Message.agent("part one "), finish_reason="length"),
        replace(Message.agent("part two "), finish_reason="length"),
        replace(Message.agent("part three"), finish_reason="length"),
    )

    assert spent.failure is None
    assert len(ScriptedModel.tools_seen) == 3, "two continuations, then the marker"
    marked = f"part one part two part three\n\n{_LENGTH_LIMIT_MARKER}"
    committed = spent.session.messages[-1]
    assert committed.role == "assistant" and committed.content == marked, (
        "the prefix is never silent"
    )
    assert committed.finish_reason == "length"
    finishes = [e for e in spent.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": marked, "truncated": True}
    retries = [e.detail for e in spent.events if e.kind is EventKind.RETRY]
    assert retries == [
        {"reason": "length_continuation", "attempt": "1"},
        {"reason": "length_continuation", "attempt": "2"},
    ]


async def test_a_rate_limited_call_waits_it_out():
    """A 429 says later: the call backs off and retries inside the turn, the
    failed attempt lands nothing, and the trace names the wait."""
    outcome = await scripted_turn(
        ProviderError("busy", status=429, reason=RATE_LIMITED),
        Message.agent("the answer"),
        loop_config={"rate_limit_base_seconds": 0},
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "one wait, one retry"
    assert [m.content for m in outcome.session.messages] == ["hi", "the answer"]
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [
        {"reason": "rate_limited", "attempt": "1"}
    ]


async def test_a_rate_limit_that_outlasts_its_waits_aborts_the_turn():
    """The waits are bounded: once spent, the rate limit propagates as the
    turn's failure, with the waits already on the trace."""
    outcome = await scripted_turn(
        ProviderError("busy", status=429, reason=RATE_LIMITED),
        ProviderError("busy", status=429, reason=RATE_LIMITED),
        loop_config={"rate_limit_retries": 1, "rate_limit_base_seconds": 0},
    )

    assert isinstance(outcome.failure, ProviderError)
    assert len(ScriptedModel.tools_seen) == 2, "one try, one wait"
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [
        {"reason": "rate_limited", "attempt": "1"}
    ]


async def test_another_provider_failure_never_waits():
    """An auth failure heals by nothing the loop can wait out: it propagates
    on the first try, with no RETRY event."""
    outcome = await scripted_turn(
        ProviderError("bad key", status=401, reason="auth"),
        Message.agent("never"),
        loop_config={"rate_limit_base_seconds": 0},
    )

    assert isinstance(outcome.failure, ProviderError)
    assert len(ScriptedModel.tools_seen) == 1
    assert not [e for e in outcome.events if e.kind is EventKind.RETRY]


async def test_an_empty_stop_reply_recovers_with_one_corrective_message():
    """An empty reply with a clean ``stop`` produced nothing usable either:
    the guard fires once, the empty attempt never lands, and the retry's
    answer is the ledger's sole addition. The correction carries the
    ``empty_reply`` reason, distinct from the ``length`` path's."""
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"), Message.agent("the answer")
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "one retry follows the empty stop"
    assert [m.content for m in outcome.session.messages] == ["hi", "the answer"]
    first, retry = ScriptedModel.messages_seen
    assert [m.text for m in first] == ["hi"], "the empty attempt saw no corrective"
    assert [m.text for m in retry] == ["hi", _EMPTY_NUDGE], "the retry sees it"

    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in corrections] == [
        {"text": _EMPTY_NUDGE, "reason": "empty_reply"}
    ]
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [{"reason": "empty_reply", "attempt": "1"}]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "the answer"}


async def test_a_persistently_empty_stop_reply_ends_on_an_explicit_marker():
    """The retry budget is the whole allowance: a third empty, tool-less
    reply is not committed -- no empty assistant message lands -- and the turn
    closes on the explicit marker instead of an empty final reply."""
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"),
        replace(Message.agent(""), finish_reason="stop"),
        replace(Message.agent(""), finish_reason="stop"),
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3, "two retries, then the marker"
    assert [m.role for m in outcome.session.messages] == ["user"], (
        "neither empty reply nor the corrective prompt lands"
    )
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _EMPTY_REPLY_MARKER}


def template() -> Message:
    """A tool-call template leaked into the body text, no structured calls."""
    return Message.agent(
        'assistant to=run_command<|channel|>analysis <rfl:parameter name="command"> curl ...'
    )


async def test_an_unparsed_tool_call_recovers_with_one_corrective_message():
    """A tool call streamed as text is a lost call, not the final answer: the
    reply is retried once as a transaction, only the retry's reply lands, and
    the correction names the ``unparsed_tool_call`` guard."""
    outcome = await scripted_turn(template(), Message.agent("the answer"))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "one retry follows the lost call"
    assert [m.content for m in outcome.session.messages] == ["hi", "the answer"]
    first, retry = ScriptedModel.messages_seen
    assert [m.text for m in first] == ["hi"], "the template attempt saw no corrective"
    assert [m.text for m in retry] == ["hi", _UNPARSED_NUDGE]

    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in corrections] == [
        {"text": _UNPARSED_NUDGE, "reason": "unparsed_tool_call"}
    ]
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [
        {"reason": "unparsed_tool_call", "attempt": "1"}
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "the answer"}


async def test_a_persistently_unparsed_tool_call_ends_on_its_marker():
    """Every retry's template is rejected too: narration is not an answer, so
    none lands and the turn closes naming the lost call. The marker path
    emits one empty finish to close the front's live block."""
    outcome = await scripted_turn(template(), template(), template())

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3, "two retries, then the marker"
    assert [m.role for m in outcome.session.messages] == ["user"], (
        "neither template reply nor the corrective prompt lands"
    )
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _UNPARSED_REPLY_MARKER}
    assistant_finishes = [
        e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED
    ]
    assert [e.detail for e in assistant_finishes] == [{"reply": ""}]


async def test_the_retry_lands_with_only_its_own_reasoning():
    """The discarded attempt's thinking stays in the event trace: the retry
    runs on a fresh sink, so the committed reply carries only its own."""
    discarded = Streamed(
        Message.agent(""),
        (Delta(kind=DeltaKind.REASONING, text="first thought"),),
    )
    retry = Streamed(
        Message.agent("the answer"),
        (Delta(kind=DeltaKind.REASONING, text="second thought"),),
    )
    outcome = await scripted_turn(discarded, retry)

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "the answer"
    assert outcome.session.messages[-1].reasoning == "second thought"
    thoughts = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_REASONING]
    assert [e.detail for e in thoughts] == [
        {"text": "first thought"},
        {"text": "second thought"},
    ], "both attempts' thinking stays in the trace"


async def test_a_retry_supplied_tool_call_continues_the_turn():
    """The retry can answer with a structured call instead of text: the tool
    runs, the next model call answers, and only one correction was spent.
    Each committed reply emits its own finish."""
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"),
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("the answer"),
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3
    assert [m.role for m in outcome.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert outcome.session.messages[1].tool_calls[0].id == "t1"
    assert outcome.session.messages[2].content == "the content"
    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert len(corrections) == 1, "one correction for the empty first reply"
    assert corrections[0].detail == {"text": _EMPTY_NUDGE, "reason": "empty_reply"}
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "the answer"}
    assistant_finishes = [
        e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED
    ]
    assert [e.detail for e in assistant_finishes] == [
        {"reply": "", "model": "scripted"},  # the retry's structured call, committed with no body
        {"reply": "the answer", "model": "scripted"},
    ], "one finish per committed reply"


async def test_a_template_in_the_thought_for_the_same_call_is_detected():
    """The lost call can arrive in the thinking streamed beside the reply; the
    guard scans both, so the empty tool_calls do not end the turn."""
    outcome = await scripted_turn(
        replace(Message.agent("looking"), reasoning=template().text),
        Message.agent("the answer"),
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "the reasoning carried the call"
    comments = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in comments] == [
        {"text": _UNPARSED_NUDGE, "reason": "unparsed_tool_call"}
    ]
    assert outcome.session.messages[-1].content == "the answer"


async def test_a_leaked_template_with_whole_parameters_runs_instead_of_retrying():
    """A ``to=<tool>`` marker followed by complete ``<rfl:parameter>`` blocks
    carries the call: the loop restores it, runs it, and the leaked text never
    lands in the ledger."""
    VaryingTool.results = {"value-a": "found"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        Message.agent(
            "assistant to=vary_thing<|channel|>analysis <|constrain|>xml<|message|>"
            '<rfl:parameter name="k">value-a</rfl:parameter>>|assistant to=vary_thing'
        ),
        Message.agent("done"),
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert VaryingTool.ran_with == [{"k": "value-a"}]
    assistant = outcome.session.messages[1]
    assert assistant.tool_calls and assistant.tool_calls[0].name == "vary_thing"
    assert assistant.text == ""
    assert outcome.session.messages[2].text == "found"
    assert outcome.session.messages[-1].text == "done"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION], (
        "the leak was run, not retried"
    )
    assert not [e for e in outcome.events if e.kind is EventKind.RETRY]


async def test_a_restored_call_in_a_retry_runs_instead_of_retrying_again():
    """A retry that leaks a whole call is restored and run like any other
    reply: the corrective budget stops at the attempt that produced work."""
    VaryingTool.results = {"value-a": "found"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"),
        Message.agent(
            "assistant to=vary_thing<|channel|>analysis <|constrain|>xml<|message|>"
            '<rfl:parameter name="k">value-a</rfl:parameter>>|assistant to=vary_thing'
        ),
        Message.agent("done"),
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3, "initial, restored retry, answer"
    assert VaryingTool.ran_with == [{"k": "value-a"}]
    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [(e.detail or {}).get("reason") for e in corrections] == ["empty_reply"]
    retries = [e for e in outcome.events if e.kind is EventKind.RETRY]
    assert [e.detail for e in retries] == [
        {"reason": "empty_reply", "attempt": "1"}
    ]
    assert outcome.session.messages[-1].text == "done"


async def test_a_call_template_with_parameters_runs_instead_of_retrying():
    """The ``<call><function=...><parameter=...>`` family carries its
    parameters whole: the loop restores the call with every argument, runs it,
    and the leaked text never lands in the ledger."""
    VaryingTool.results = {"value-a": "found"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        Message.agent(
            "<call> <function=vary_thing> "
            "<parameter=k> value-a </parameter> "
            "<parameter=note> a second value </parameter> "
            "</function> </call>"
        ),
        Message.agent("done"),
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert VaryingTool.ran_with == [{"k": "value-a", "note": "a second value"}]
    assistant = outcome.session.messages[1]
    assert assistant.tool_calls and assistant.tool_calls[0].name == "vary_thing"
    assert assistant.text == ""
    assert outcome.session.messages[2].text == "found"
    assert outcome.session.messages[-1].text == "done"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert not [e for e in outcome.events if e.kind is EventKind.RETRY]


async def test_several_leaked_call_blocks_all_run():
    """A reply may carry several ``<call>`` blocks: every complete block
    becomes one structured call, and the results land in call order."""
    VaryingTool.results = {"a": "first", "b": "second"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        Message.agent(
            "<call><function=vary_thing><parameter=k>a</parameter></function></call>\n"
            "<call><function=vary_thing><parameter=k>b</parameter></function></call>"
        ),
        Message.agent("done"),
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert sorted(VaryingTool.ran_with, key=lambda args: args["k"]) == [
        {"k": "a"},
        {"k": "b"},
    ]
    assert [m.text for m in outcome.session.messages if m.role == "tool"] == [
        "first",
        "second",
    ]
    assert len(outcome.session.messages[1].tool_calls) == 2
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


async def test_a_leaked_call_without_parameters_restores_with_empty_arguments():
    """A complete ``<call>`` block with no parameters is a real call to a
    tool that takes none: it runs with ``{}`` instead of spending the retry."""
    outcome = await scripted_turn(
        Message.agent("<call><function=read_thing></function></call>"),
        Message.agent("done"),
    )

    assert outcome.failure is None
    assert outcome.session.messages[1].tool_calls[0].arguments == "{}"
    assert outcome.session.messages[2].text == "the content"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


async def test_an_unterminated_call_template_restores_nothing():
    """A ``<call>`` block missing its closing tags is a half-received call:
    nothing runs, and the reply takes the corrective retry."""
    leaked = (
        "<call> <function=vary_thing> <parameter=k> value-a </parameter> </function>"
    )
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        Message.agent(leaked), Message.agent("the answer"), tool_plugin=VaryingTools
    )

    assert outcome.failure is None
    assert VaryingTool.ran_with == []
    assert len(ScriptedModel.tools_seen) == 2, "one retry follows the lost call"
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": _UNPARSED_NUDGE, "reason": "unparsed_tool_call"}]
    assert outcome.session.messages[-1].content == "the answer"


async def test_prose_that_names_the_call_tag_is_not_a_leak():
    """``<call>`` alone is ordinary prose: the guard needs the function or
    parameter tag before it treats a reply as a lost call."""
    prose = "The template wraps a call in <call> tags, and this sentence calls nothing."
    outcome = await scripted_turn(Message.agent(prose))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 1, "no retry"
    assert outcome.session.messages[-1].content == prose
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


async def test_plain_prose_is_never_mistaken_for_an_unparsed_tool_call():
    """Only the distinctive template markers count: prose that merely uses
    ``to=`` is an ordinary answer and ends the turn without a retry."""
    prose = "The assignment syntax is to= value; there is no tool call here."
    outcome = await scripted_turn(Message.agent(prose))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 1, "no retry"
    assert outcome.session.messages[-1].content == prose
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


async def test_a_degenerate_reply_spends_its_corrective_budget():
    """A tool-less reply that collapsed into repeated lines is junk
    generation: a corrective call asks for the one-line answer, the junk
    never lands, and a budget that runs out on repeated junk marks the
    drop."""
    junk = "\n".join(["echo ok >> /tmp/DONE_FLAG"] * 5)

    outcome = await scripted_turn(Message.agent(junk), Message.agent("done"))

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": _DEGENERATE_NUDGE, "reason": "degenerate_reply"}]

    outcome = await scripted_turn(Message.agent(junk), Message.agent(junk), Message.agent(junk))

    assert len(ScriptedModel.tools_seen) == 3, "two retries, then the marker"
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": _DEGENERATE_NUDGE, "reason": "degenerate_reply"},
        {"text": _DEGENERATE_NUDGE, "reason": "degenerate_reply"},
    ]
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [
        {"reason": "degenerate_reply", "attempt": "1"},
        {"reason": "degenerate_reply", "attempt": "2"},
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes[-1].detail == {"reply": _DEGENERATE_REPLY_MARKER}


async def test_a_later_retry_is_classified_on_its_own_reason():
    """Each retry is judged on the reply it actually produced: an empty first
    reply and a leaked-call second reply spend one corrective call each, with
    the nudge and event naming the current failure."""
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"),
        template(),
        Message.agent("the answer"),
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3, "two corrective calls, then the answer"
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": _EMPTY_NUDGE, "reason": "empty_reply"},
        {"text": _UNPARSED_NUDGE, "reason": "unparsed_tool_call"},
    ]
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [
        {"reason": "empty_reply", "attempt": "1"},
        {"reason": "unparsed_tool_call", "attempt": "2"},
    ]
    assert outcome.session.messages[-1].text == "the answer"


async def test_the_incomplete_retry_budget_is_configurable():
    """``reply_retries: 0`` spends no corrective call: the first unusable
    reply closes on its marker and the retry budget stays a knob rather than
    a fixed step."""
    outcome = await scripted_turn(
        truncated(), loop_config={"reply_retries": 0}
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 1, "no corrective call"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _EMPTY_REPLY_MARKER}


async def test_three_repeating_lines_still_read_as_an_answer():
    """Below four identical lines the reply is an answer, not junk: no retry,
    nothing dropped."""
    text = "\n".join(["same line"] * 3)

    outcome = await scripted_turn(Message.agent(text))

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == text
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


# --- the strict final answer -------------------------------------------------------


async def test_a_wrapped_final_answer_is_asked_for_once_and_the_bare_one_lands():
    """Under ``strict_final_answer``, a reply that wraps the answer in prose or
    markdown gets one corrective call; the verbose reply never lands."""
    outcome = await scripted_turn(
        Message.agent("**$8.00**\n\n- I-40: 2,176 mi"),
        Message.agent("$8.00"),
        loop_config={"strict_final_answer": True},
    )

    assert outcome.failure is None
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[-1].detail == {"reply": "$8.00", "model": "scripted"}
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": _FINAL_ANSWER_NUDGE, "reason": "final_answer_multiline"}
    ]
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [{"reason": "final_answer_multiline", "attempt": "1"}]
    assert [m.text for m in ScriptedModel.messages_seen[1][-1:]] == [
        _FINAL_ANSWER_NUDGE
    ], "the retry is call-time state, never appended"


async def test_a_bare_final_answer_needs_no_correction():
    outcome = await scripted_turn(
        Message.agent("8"), loop_config={"strict_final_answer": True}
    )

    assert outcome.failure is None
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[-1].detail == {"reply": "8", "model": "scripted"}


async def test_a_verbose_reply_lands_when_strict_final_answer_is_off():
    outcome = await scripted_turn(Message.agent("**8**"))

    assert outcome.failure is None
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[-1].detail == {"reply": "**8**", "model": "scripted"}


async def test_an_unusable_correction_keeps_the_wrapped_answer():
    """A correction that comes back empty is worse than the verbose reply: the
    reply still carries the answer, where the empty retry carries nothing."""
    outcome = await scripted_turn(
        Message.agent("**8**"),
        Message.agent(""),
        loop_config={"strict_final_answer": True},
    )

    assert outcome.failure is None
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[-1].detail == {"reply": "**8**", "model": "scripted"}


# --- the capilogue round ------------------------------------------------------------


def call(n: int) -> Message:
    """One tool-call round of the always-calling script."""
    return Message.agent("", tool_calls=(ToolCall(id=f"t{n}", name="read_thing"),))


async def test_the_round_budget_ends_in_one_capilogue_round():
    """``max_rounds=2``: the over-budget reply's calls get their marker, one
    corrective prompt and one tool-less call follow, and only the capilogue
    reply lands -- the prompt is call-time only."""
    outcome = await scripted_turn(
        call(1), call(2), call(3), Message.agent("wrapping up"),
        loop_config={"max_rounds": 2},
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 4
    assert ScriptedModel.tools_seen[3] == (), "the capilogue call carries no tools"
    assert [m.role for m in outcome.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert outcome.session.messages[5].tool_calls[0].id == "t3"
    assert outcome.session.messages[6].content == "(round limit reached)"
    assert all(m.content != _CAPILOGUE_PROMPT for m in outcome.session.messages)
    assert [m.text for m in ScriptedModel.messages_seen[3]][-1] == _CAPILOGUE_PROMPT
    assert outcome.session.messages[-1].content == "wrapping up"
    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in corrections] == [
        {"text": _CAPILOGUE_PROMPT, "reason": "round_limit"}
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "wrapping up"}
    asked = {c.id for m in outcome.session.messages if m.role == "assistant" for c in m.tool_calls}
    answered = {m.tool_call_id for m in outcome.session.messages if m.role == "tool"}
    assert asked == answered == {"t1", "t2", "t3"}, "the ledger stays balanced"


async def test_an_empty_capilogue_reply_marks_the_drop_explicitly():
    """A capilogue that produces nothing is rolled back -- the empty reply
    never lands -- and the turn's reply falls back to the limit marker, naming
    the drop instead of silently ending on empty text. The trace keeps the
    rollback."""
    outcome = await scripted_turn(
        call(1), call(2), call(3), Message.agent(""),
        loop_config={"max_rounds": 2},
    )

    assert outcome.failure is None
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "(round limit reached)"}
    rollbacks = [e for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert [e.detail for e in rollbacks] == [{"reason": "empty_capilogue"}]
    assert [m.role for m in outcome.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ], "the empty capilogue reply never lands"
    assert "(round limit reached)" in [
        m.content for m in outcome.session.messages if m.role == "tool"
    ]
    asked = {c.id for m in outcome.session.messages if m.role == "assistant" for c in m.tool_calls}
    answered = {m.tool_call_id for m in outcome.session.messages if m.role == "tool"}
    assert asked == answered == {"t1", "t2", "t3"}, "the ledger stays balanced"


async def test_the_strict_capilogue_asks_once_for_a_bare_answer():
    """Under ``strict_final_answer`` the closing round asks for the bare value
    up front, and a reply that still arrives wrapped earns one more call."""
    outcome = await scripted_turn(
        call(1),
        call(2),
        call(3),
        Message.agent("**80**\n\n- 72 caiman"),
        Message.agent("80"),
        loop_config={"max_rounds": 2, "strict_final_answer": True},
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 5, "the strict retry is one more call"
    assert ScriptedModel.tools_seen[4] == ()
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections[0] == {"text": _STRICT_CAPILOGUE_PROMPT, "reason": "round_limit"}
    assert {
        "text": _FINAL_ANSWER_NUDGE,
        "reason": "final_answer_multiline",
    } in corrections
    assert [m.text for m in ScriptedModel.messages_seen[4][-1:]] == [
        _FINAL_ANSWER_NUDGE
    ], "the retry is call-time state, never appended"
    assert outcome.session.messages[-1].content == "80"


async def test_a_bare_strict_capilogue_needs_no_correction():
    outcome = await scripted_turn(
        call(1),
        call(2),
        call(3),
        Message.agent("80"),
        loop_config={"max_rounds": 2, "strict_final_answer": True},
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 4
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": _STRICT_CAPILOGUE_PROMPT, "reason": "round_limit"}]
    assert outcome.session.messages[-1].content == "80"


# --- the turn guard -----------------------------------------------------------------

class NudgeThenStop(RecordingGuard):
    """A scripted guard: a nudge, then a stop, in snapshot order."""

    verdicts: ClassVar[list[TurnVerdict | None]] = []


class SilentGuard(RecordingGuard):
    """A record-only guard: no opinion, every snapshot."""

    verdicts: ClassVar[list[TurnVerdict | None]] = []


class StreakGuard(RecordingGuard):
    """Nudges once the no-progress streak reaches two, then declines."""

    verdicts: ClassVar[list[TurnVerdict | None]] = []

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        type(self).snapshots.append(snapshot)
        if snapshot.no_progress_streak >= 2 and not snapshot.nudged:
            return TurnVerdict(action="nudge", reason="no_progress")
        return None


class AlwaysNudge(RecordingGuard):
    """A guard that always nudges."""

    verdicts: ClassVar[list[TurnVerdict | None]] = []

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        type(self).snapshots.append(snapshot)
        return TurnVerdict(action="nudge", reason="always-nudge")


class RepeatGuard(RecordingGuard):
    """The shipped repeat thresholds once a snapshot carries a repeat count:
    nudge at three, stop at five after the nudge."""

    verdicts: ClassVar[list[TurnVerdict | None]] = []

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        type(self).snapshots.append(snapshot)
        if snapshot.max_repeat >= 5:
            return TurnVerdict(action="stop", reason="repeat_stop")
        if snapshot.max_repeat >= 3 and not snapshot.nudged:
            return TurnVerdict(action="nudge", reason="repeat")
        return None


class AlwaysStop(RecordingGuard):
    """A guard that always stops."""

    verdicts: ClassVar[list[TurnVerdict | None]] = []

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        type(self).snapshots.append(snapshot)
        return TurnVerdict(action="stop", reason="always-stop")


class VaryingTool(ThingTool):
    """A read whose result depends on the call's ``k`` argument."""

    name = "vary_thing"
    description = "answers from a per-argument table"
    results: ClassVar[dict[str, str]] = {}
    ran_with: ClassVar[list[dict[str, Any]]] = []

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        return type(self).results[str(arguments["k"])]


class VaryingTools(ToolPlugin):
    vary = VaryingTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [VaryingTools.vary]


class BackgroundTools(VaryingTools):
    running: ClassVar[int] = 1

    @hookimpl
    def background_jobs(self) -> int:
        return BackgroundTools.running


def vary(n: int, key: str) -> Message:
    """One tool-call round of the varying-tool script."""
    return Message.agent(
        "", tool_calls=(ToolCall(id=f"t{n}", name="vary_thing", arguments=json.dumps({"k": key})),)
    )


async def test_a_guard_nudge_is_call_time_only_and_a_second_verdict_stops():
    """The first snapshot nudges: its text rides the very next model call and
    the ledger never keeps it. The second snapshot stops: one capilogue call
    (tool-less) lands the turn, and its reply is the turn's."""
    NudgeThenStop.verdicts = [
        TurnVerdict(action="nudge", reason="repeating", text="change course"),
        TurnVerdict(action="stop", reason="repeating"),
    ]
    outcome = await scripted_turn(
        call(1), call(2), Message.agent("wrapped by guard"), guard=NudgeThenStop
    )

    assert outcome.failure is None
    assert [m.role for m in outcome.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ], "no corrective prompt lands"
    assert "change course" not in [m.content for m in outcome.session.messages]
    assert ScriptedModel.messages_seen[1][-1].text == "change course", (
        "the nudge rides the next main call"
    )
    assert all(m.text != "change course" for m in ScriptedModel.messages_seen[2]), (
        "only the next call: the capilogue does not inherit it"
    )
    assert ScriptedModel.tools_seen[2] == (), "the capilogue call carries no tools"
    assert len(ScriptedModel.messages_seen) == 3, "initial call, nudged call, capilogue"
    assert outcome.session.messages[-1].content == "wrapped by guard"
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "wrapped by guard"}

    first, second = NudgeThenStop.snapshots
    assert (first.rounds, first.model_calls, first.tool_calls) == (1, 1, 1)
    assert first.nudged is False and first.background_running == 0
    assert (second.rounds, second.model_calls, second.tool_calls) == (2, 2, 2)
    assert second.nudged is True
    assert second.no_progress_streak == 1, "the identical second call made no progress"
    assert second.max_repeat == 2
    assert len(first.observations) == 1
    assert len(second.observations) == 1, (
        "only the latest round's calls, not the cumulative turn"
    )
    assert second.observations[0].repeat is True
    assert second.observations[0].duplicate_result is True

    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": "change course", "reason": "work_guard_nudge"},
        {"text": _CAPILOGUE_PROMPT, "reason": "work_guard_stop"},
    ]
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert [(e.detail or {})["action"] for e in guards] == ["nudge", "stop"]
    assert [(e.detail or {})["reason"] for e in guards] == ["repeating", "repeating"]
    assert set(guards[0].detail or {}) == {
        "action",
        "reason",
        "rounds",
        "model_calls",
        "tool_calls",
        "elapsed_seconds",
        "no_progress_streak",
        "max_repeat",
        "input_tokens",
        "output_tokens",
    }
    assert guards[0].detail is not None and guards[0].detail["rounds"] == 1
    assert guards[1].detail is not None and guards[1].detail["no_progress_streak"] == 1
    first_detail = guards[0].detail or {}
    assert isinstance(first_detail["action"], str) and isinstance(first_detail["reason"], str)
    assert all(
        isinstance(first_detail[key], int)
        for key in ("rounds", "model_calls", "tool_calls", "no_progress_streak", "max_repeat")
    ), "the GUARD counts are numbers"
    assert isinstance(first_detail["elapsed_seconds"], float)


async def test_the_guard_snapshot_counts_rounds_calls_and_tools():
    """After every executed batch the snapshot carries the executed round
    count, every model call so far (initial plus retry), and the calls the
    batch emitted -- the same count as TOOL_STARTED."""
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"),
        call(1),
        call(2),
        call(3),
        Message.agent("wrapping up"),
        guard=SilentGuard,
        loop_config={"max_rounds": 2},
    )

    assert outcome.failure is None
    assert len(SilentGuard.snapshots) == 2
    first, last = SilentGuard.snapshots
    assert (first.rounds, first.model_calls, first.tool_calls) == (1, 2, 1), (
        "two model calls: the initial empty reply and its retry"
    )
    assert (last.rounds, last.model_calls, last.tool_calls, last.max_rounds) == (2, 3, 2, 2)
    assert last.elapsed_seconds > 0
    started = [e for e in outcome.events if e.kind is EventKind.TOOL_STARTED]
    assert len(started) == last.tool_calls == 2
    assert len(ScriptedModel.messages_seen) == 5, (
        "initial, retry, two executed rounds, and the capilogue"
    )
    assert ScriptedModel.tools_seen[4] == (), "the capilogue call carries no tools"
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "wrapping up"}


async def test_identical_no_info_rounds_build_a_streak_and_a_productive_round_resets_it():
    """Two rounds of the same ``(tool, args)`` returning no information make
    the streak 1 then 2, and the guard nudges at 2; a round with fresh output
    resets it to zero."""
    VaryingTool.results = {"a": "(no output)", "b": "fresh content"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        vary(3, "b"),
        Message.agent("done"),
        guard=StreakGuard,
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in StreakGuard.snapshots] == [1, 2, 0]
    assert [s.nudged for s in StreakGuard.snapshots] == [False, False, True]
    assert StreakGuard.snapshots[0].observations[-1].no_info is True
    assert StreakGuard.snapshots[1].observations[-1].repeat is True
    assert StreakGuard.snapshots[1].observations[-1].duplicate_result is True
    assert StreakGuard.snapshots[1].max_repeat == 2
    assert StreakGuard.snapshots[2].observations[-1].ok is True
    assert ScriptedModel.messages_seen[2][-1].text == _GUARD_NUDGE, (
        "a nudge with no text falls back to the default"
    )
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": _GUARD_NUDGE, "reason": "work_guard_nudge"}]
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert [(e.detail or {})["action"] for e in guards] == ["nudge"]


async def test_a_failed_exit_with_new_output_counts_as_progress():
    """A non-zero exit that printed something is information: the streak stays
    at zero. The same failed command again is a repeat and counts as none."""
    VaryingTool.results = {"a": "exit 1\nfirst line of output"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        Message.agent("done"),
        guard=StreakGuard,
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in StreakGuard.snapshots] == [0, 1]
    assert StreakGuard.snapshots[0].observations[-1].ok is True
    assert StreakGuard.snapshots[1].observations[-1].repeat is True


async def test_a_failed_exit_without_output_is_no_progress():
    """A non-zero exit with nothing but its exit line is a no-op: the streak
    grows exactly as it does for ``(no output)``."""
    VaryingTool.results = {"a": "exit 1"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        Message.agent("done"),
        guard=StreakGuard,
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in StreakGuard.snapshots] == [1, 2]
    assert StreakGuard.snapshots[0].observations[-1].ok is False


NOTICE = "(timeout capped at 1s of the requested 300s; use background=true for longer runs)"


@pytest.mark.parametrize(
    "result",
    [
        "exit 0",
        "exit 0 (in /work)",
        f"{NOTICE}\nexit 0 (in /work)",
    ],
)
def test_a_silent_successful_exit_is_no_info(result):
    assert _no_info(result) is True
    assert _failed_exit(result) is False


@pytest.mark.parametrize(
    "result",
    [
        "exit 1",
        "exit 1 (in /work)",
        f"{NOTICE}\nexit 1 (in /work)",
    ],
)
def test_a_silent_failed_exit_is_no_progress(result):
    assert _no_info(result) is False
    assert _failed_exit(result) is True


def test_an_exit_zero_in_output_is_not_the_status_line():
    assert _no_info("stdout:\nexit 0") is False
    assert _no_info("exit 0 (in /work)\nstdout:\nexit 0") is False
    assert _failed_exit("exit 1 (in /work)\nstderr:\nfailed") is False


TIMED_OUT_NOTE = (
    "(timed out after 0.2s; partial output above; "
    "re-run with background=true for longer work)"
)


def test_a_silent_timed_out_command_is_a_failed_exit():
    """A timeout result's trailing note is envelope text, not output: the
    silent timeout still reads as a non-zero exit with nothing learned."""
    result = f"exit -15 (in /work)\n{TIMED_OUT_NOTE}"
    assert _no_info(result) is False
    assert _failed_exit(result) is True


def test_a_timed_out_command_with_partial_output_stays_progress():
    result = f"exit -15 (in /work)\nstdout:\npartial lines\n{TIMED_OUT_NOTE}"
    assert _no_info(result) is False
    assert _failed_exit(result) is False


async def test_tool_rejections_count_as_no_progress():
    """A round of invalid arguments is no progress: the streak grows, the
    same bad call repeated grows it further, and the guard nudges at two.
    The observation still reads as neutral -- stuck on the tool surface,
    not repeating an answer -- and never as an unchanged read."""
    VaryingTool.results = {
        "a": "(invalid arguments: bad json)",
        "b": "(no output)",
    }
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        vary(3, "b"),
        Message.agent("done"),
        guard=StreakGuard,
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in StreakGuard.snapshots] == [1, 2, 3]
    assert StreakGuard.snapshots[0].observations[-1].neutral is True
    assert StreakGuard.snapshots[0].observations[-1].unchanged is False
    assert StreakGuard.snapshots[1].observations[-1].repeat is True
    assert StreakGuard.snapshots[1].observations[-1].neutral is True
    assert ScriptedModel.messages_seen[2][-1].text == _GUARD_NUDGE, "the nudge rode the call after the second"


async def test_a_round_mixing_a_real_result_with_refusals_still_progresses():
    """One productive call in a round is progress, whatever its siblings
    returned: the streak resets. The same round again has no fresh result
    left, and counts as no progress."""
    VaryingTool.results = {"a": "fresh content", "b": "(error: boom)"}
    VaryingTool.ran_with = []

    def both(n: int) -> Message:
        """One round carrying a productive call and a refused-to-fail one."""
        return Message.agent(
            "",
            tool_calls=(
                ToolCall(id=f"t{n}", name="vary_thing", arguments=json.dumps({"k": "a"})),
                ToolCall(id=f"t{n + 1}", name="vary_thing", arguments=json.dumps({"k": "b"})),
            ),
        )

    outcome = await scripted_turn(
        both(1),
        both(3),
        Message.agent("done"),
        guard=StreakGuard,
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in StreakGuard.snapshots] == [0, 1]
    first, second = StreakGuard.snapshots
    assert [(o.ok, o.neutral) for o in first.observations] == [(True, False), (False, True)]
    assert all(not o.ok for o in second.observations), "nothing fresh the second time"
    assert not [e for e in outcome.events if e.kind is EventKind.GUARD]


REFUSED = '{"path": "f.txt", "new_string": "x", "workdir": "docs"}'
REFUSAL = "(error: strict_thing does not take workdir — its schema lists the arguments)"
PLAIN = '{"path": "f.txt", "new_string": "x"}'


def sent(n: int, arguments: str) -> Message:
    """One round of one ``strict_thing`` call with ``arguments``."""
    return Message.agent("", tool_calls=(ToolCall(id=f"t{n}", name="strict_thing", arguments=arguments),))


async def test_refusal_only_rounds_reach_the_shipped_guard():
    """The live finding, end to end: a weak model answered the loop's refusal
    of its phantom ``workdir`` with the same call, round after round. Each
    refusal-only round is no progress, so the shipped guard nudges after the
    second and stops after the third -- one capilogue lands the turn."""
    outcome = await scripted_turn(
        sent(1, REFUSED),
        sent(2, REFUSED),
        sent(3, REFUSED),
        Message.agent("landed"),
        guard=SilentGuard,
        system_plugins=[WorkGuard],
        tool_plugin=StrictTools,
        # This test pins the refusal path; the stop floor has its own unit
        # tests, so it is disabled here to keep the three-round shape.
        plugin_config={"system-0": {"min_stop_seconds": 0, "min_stop_rounds": 0}},
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in SilentGuard.snapshots] == [1, 2, 3]
    assert [m.content for m in outcome.session.messages[2:-1:2]] == [REFUSAL] * 3
    assert StrictTool.ran_with == [], "the refused calls never reached the tool"
    assert len(ScriptedModel.messages_seen) == 4, "three main calls and the capilogue"
    assert ScriptedModel.messages_seen[2][-1].text == _NUDGE_TEXT, "the nudge rode the third call"
    assert all(m.role != "human" for m in ScriptedModel.messages_seen[1]), "not before the streak"
    assert ScriptedModel.tools_seen[3] == (), "the capilogue carries no tools"
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert [(e.detail or {})["action"] for e in guards] == ["nudge", "stop"]
    assert [(e.detail or {})["reason"] for e in guards] == ["no_progress", "no_progress_stop"]
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": _NUDGE_TEXT, "reason": "work_guard_nudge"},
        {"text": _CAPILOGUE_PROMPT, "reason": "work_guard_stop"},
    ]
    assert outcome.session.messages[-1].content == "landed"
    assert _NUDGE_TEXT not in [m.content for m in outcome.session.messages], "never landed"


async def test_auto_review_denials_with_per_call_reasons_reach_the_shipped_guard():
    """An auto-review ``deny`` is a refusal like a policy deny: distinct calls
    with fresh per-call reasons are each no-info, so the shipped guard nudges
    after the second and stops after the third."""
    PerCallReviewer.calls = []
    WriteTool.ran_with = []
    outcome = await scripted_turn(
        *(Message.agent(
            "",
            tool_calls=(
                ToolCall(id=f"t{n}", name="write_thing", arguments=json.dumps({"x": n})),
            ),
        ) for n in (1, 2, 3)),
        Message.agent("landed"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=PerCallReviewer,
        guard=SilentGuard,
        system_plugins=[WorkGuard],
        plugin_config={"system-0": {"min_stop_seconds": 0, "min_stop_rounds": 0}},
    )

    assert outcome.failure is None
    assert [m.content for m in outcome.session.messages[2:-1:2]] == [
        "(auto-review denied: would overwrite pre-existing state at x=1)",
        "(auto-review denied: would overwrite pre-existing state at x=2)",
        "(auto-review denied: would overwrite pre-existing state at x=3)",
    ]
    assert WriteTool.ran_with == [], "the denied calls never ran"
    assert [s.no_progress_streak for s in SilentGuard.snapshots] == [1, 2, 3]
    assert [s.observations[-1].no_info for s in SilentGuard.snapshots] == [True, True, True]
    assert [s.observations[-1].ok for s in SilentGuard.snapshots] == [False, False, False]
    assert ScriptedModel.messages_seen[2][-1].text == _NUDGE_TEXT, "the nudge rode the third call"
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert [(e.detail or {})["action"] for e in guards] == ["nudge", "stop"]
    assert [(e.detail or {})["reason"] for e in guards] == ["no_progress", "no_progress_stop"]
    assert outcome.session.messages[-1].content == "landed"


async def test_a_productive_round_between_refusals_resets_the_streak():
    """A round with fresh output resets the streak: after the nudge, one good
    round sends the count back to zero, and the stop needs three more
    refusal-only rounds. The nudge is sent once per turn either way."""
    outcome = await scripted_turn(
        sent(1, REFUSED),
        sent(2, REFUSED),
        sent(3, PLAIN),
        sent(4, REFUSED),
        sent(5, REFUSED),
        sent(6, REFUSED),
        Message.agent("landed"),
        guard=SilentGuard,
        system_plugins=[WorkGuard],
        tool_plugin=StrictTools,
        plugin_config={"system-0": {"min_stop_seconds": 0, "min_stop_rounds": 0}},
    )

    assert outcome.failure is None
    assert [s.no_progress_streak for s in SilentGuard.snapshots] == [1, 2, 0, 1, 2, 3]
    assert [s.nudged for s in SilentGuard.snapshots] == [False, False, True, True, True, True]
    assert StrictTool.ran_with == [{"path": "f.txt", "new_string": "x"}]
    assert len(ScriptedModel.messages_seen) == 7, "six main calls and the capilogue"
    nudges = [i for i, seen in enumerate(ScriptedModel.messages_seen) if seen[-1].text == _NUDGE_TEXT]
    assert nudges == [2], "only the call after the second refusal carried the nudge"
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert [(e.detail or {})["action"] for e in guards] == ["nudge", "stop"]
    assert outcome.session.messages[-1].content == "landed"


async def test_a_long_tool_result_keeps_its_head_and_tail():
    """A tool result past the cap keeps both edges around the marker: the
    ledger spends its 16000 characters half on the head and half on the tail,
    the middle is dropped, and the event keeps its own short clip."""
    text = "HEAD-" + "x" * 20000 + "-TAIL"
    VaryingTool.results = {"big": text}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "big"),
        Message.agent("done"),
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    body = outcome.session.messages[-2].text
    half = _TOOL_RESULT_CHARS // 2
    assert body == (
        text[:half]
        + f"\n…(clipped {len(text) - _TOOL_RESULT_CHARS} chars)\n"
        + text[-half:]
    )
    assert body.startswith("HEAD-")
    assert body.endswith("-TAIL")
    assert "…(clipped 4010 chars)" in body
    finished = [e.detail for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert any(
        isinstance(d, dict) and str(d.get("result", "")).endswith("…(clipped)")
        for d in finished
    ), "the event clip stays at its own 4000-char budget"


async def test_zero_disables_tool_result_clipping():
    VaryingTool.results = {"big": "x" * 20000}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "big"),
        Message.agent("done"),
        loop_config={"tool_result_chars": 0},
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    assert outcome.session.messages[-2].text == "x" * 20000


async def test_a_small_cap_splits_between_head_and_tail():
    text = "HEAD-" + "x" * 490 + "-TAIL"
    VaryingTool.results = {"big": text}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "big"),
        Message.agent("done"),
        loop_config={"tool_result_chars": 100},
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    body = outcome.session.messages[-2].text
    assert body == "HEAD-" + "x" * 45 + "\n…(clipped 400 chars)\n" + "x" * 45 + "-TAIL"
    assert body.startswith("HEAD-")
    assert body.endswith("-TAIL")


async def test_a_live_background_job_freezes_the_streak():
    """While a background job runs, a round that would look unproductive is
    neither counted nor reset: the turn is waiting, not stuck."""
    VaryingTool.results = {"a": "(no output)"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        Message.agent("done"),
        guard=SilentGuard,
        tool_plugin=BackgroundTools,
    )

    assert outcome.failure is None
    assert [s.background_running for s in SilentGuard.snapshots] == [1, 1]
    assert [s.no_progress_streak for s in SilentGuard.snapshots] == [0, 0]
    assert all(
        not observation.ok
        for snapshot in SilentGuard.snapshots
        for observation in snapshot.observations
    ), "the rounds were unproductive; only the background job kept the streak frozen"
    assert not [e for e in outcome.events if e.kind is EventKind.GUARD]


async def test_a_live_background_job_leaves_the_repeat_record_alone():
    """The same call repeated while a background job runs is a poll, not a
    stall: the batch does not enter the repeat record, so the guard's repeat
    rules cannot fire while the job runs or the moment it ends."""
    VaryingTool.results = {"a": "same output"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        vary(3, "a"),
        Message.agent("done"),
        guard=SilentGuard,
        tool_plugin=BackgroundTools,
    )

    assert outcome.failure is None
    assert [s.max_repeat for s in SilentGuard.snapshots] == [0, 0, 0]
    assert all(
        not observation.repeat
        for snapshot in SilentGuard.snapshots
        for observation in snapshot.observations
    )


async def test_a_live_background_job_keeps_repeat_polls_out_of_the_repeat_guard():
    """Six identical calls would reach the repeat guard's stop at five. With a
    live job they are polling, and the turn finishes on its own reply instead
    of a capilogue."""
    VaryingTool.results = {"a": "same output"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        vary(3, "a"),
        vary(4, "a"),
        vary(5, "a"),
        vary(6, "a"),
        Message.agent("done"),
        guard=RepeatGuard,
        tool_plugin=BackgroundTools,
    )

    assert outcome.failure is None
    assert not [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert outcome.session.messages[-1].content == "done"


async def test_identical_calls_still_reach_the_repeat_guard_without_a_job():
    """The same script with no live job is what the repeat rule is for: the
    guard nudges at three and stops the turn at five."""
    VaryingTool.results = {"a": "same output"}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        vary(3, "a"),
        vary(4, "a"),
        vary(5, "a"),
        Message.agent("stopped by the guard"),
        guard=RepeatGuard,
        tool_plugin=VaryingTools,
    )

    assert outcome.failure is None
    guards = [e.detail for e in outcome.events if e.kind is EventKind.GUARD]
    assert [(d or {}).get("action") for d in guards] == ["nudge", "stop"]
    assert [(d or {}).get("reason") for d in guards] == ["repeat", "repeat_stop"]
    assert outcome.session.messages[-1].content == "stopped by the guard"


async def test_a_stop_beats_a_nudge_and_no_correction_follows():
    """Two guards disagree -- one always nudges, one always stops. The loop
    applies the stop, emits exactly one GUARD event, and never stages the
    nudge's corrective prompt."""
    outcome = await scripted_turn(
        call(1), Message.agent("wrapped up"), guard=[AlwaysNudge, AlwaysStop]
    )

    assert outcome.failure is None
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert len(guards) == 1
    assert guards[0].detail is not None
    assert guards[0].detail["action"] == "stop"
    assert guards[0].detail["reason"] == "always-stop"
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": _CAPILOGUE_PROMPT, "reason": "work_guard_stop"}]
    assert not [c for c in corrections if (c or {}).get("reason") == "work_guard_nudge"]
    assert ScriptedModel.messages_seen[1][-1].text == _CAPILOGUE_PROMPT
    assert outcome.session.messages[-1].content == "wrapped up"


async def test_a_guard_stop_with_an_empty_capilogue_marks_the_drop():
    """The guard stops the turn and the tool-less capilogue reply comes back
    empty: the reply is rolled back and TURN_FINISHED names the stop."""
    outcome = await scripted_turn(call(1), Message.agent(""), guard=AlwaysStop)

    assert outcome.failure is None
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _WORK_GUARD_STOP}
    rollbacks = [e for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert [e.detail for e in rollbacks] == [{"reason": "empty_capilogue"}]
    assert ScriptedModel.tools_seen[1] == (), "the capilogue call carries no tools"


async def test_a_guard_stop_close_is_reviewed_with_closing_true():
    """The capilogue close after a guard stop is offered to the finish gate
    with ``closing=True``; a decline commits it."""
    FinishReview.corrections = [None]
    FinishReview.seen = []
    FinishReview.closing_seen = []

    outcome = await scripted_turn(
        call(1),
        Message.agent("stopped by the guard"),
        guard=AlwaysStop,
        finish_plugins=(FinishReview,),
    )

    assert outcome.failure is None
    assert FinishReview.seen == [("t", "scripted", "stopped by the guard")]
    assert FinishReview.closing_seen == [True]
    assert outcome.session.messages[-1].content == "stopped by the guard"
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "stopped by the guard"}
    assert not [e for e in outcome.events if e.kind is EventKind.ROLLBACK]


async def test_a_rejected_guard_stop_close_lands_the_marker():
    """A closing rejection after a guard stop never lands the reply: the turn
    closes on the stop marker, with one empty finish and a
    ``review_rejected`` rollback, and no repair call follows."""
    FinishReview.corrections = ["the artifact is missing"]
    FinishReview.seen = []
    FinishReview.closing_seen = []

    outcome = await scripted_turn(
        call(1),
        Message.agent("stopped by the guard"),
        guard=AlwaysStop,
        finish_plugins=(FinishReview,),
    )

    assert outcome.failure is None
    assert FinishReview.closing_seen == [True]
    assert "stopped by the guard" not in [m.text for m in outcome.session.messages]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _WORK_GUARD_STOP}
    assert [e.detail for e in outcome.events if e.kind is EventKind.ROLLBACK] == [
        {"reason": "review_rejected"}
    ]
    committed = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert [e.detail for e in committed if e.detail == {"reply": ""}] == [
        {"reply": ""}
    ], "one empty finish closes the rejected close"
    assert len(ScriptedModel.messages_seen) == 2, "no repair call follows"


async def test_a_tool_call_tag_template_is_restored_and_run():
    """The second template family -- ``<tool_call>name<arg_key>k</arg_key>
    <arg_value>v</arg_value></tool_call>`` -- is read back into structured
    calls, every call in the reply, and runs instead of costing a retry."""
    leaked = (
        "<tool_call>read_thing<arg_key>path</arg_key>"
        "<arg_value>/app/TASK.md</arg_value></tool_call>"
        "<tool_call>read_thing<arg_key>path</arg_key>"
        "<arg_value>/app/schema.json</arg_value></tool_call>"
    )
    outcome = await scripted_turn(Message.agent(leaked), Message.agent("done"))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "the restored calls ran, no retry"
    assistant = outcome.session.messages[1]
    assert [call.name for call in assistant.tool_calls] == ["read_thing", "read_thing"]
    assert sorted(ThingTool.ran_with, key=lambda a: a["path"]) == [
        {"path": "/app/TASK.md"},
        {"path": "/app/schema.json"},
    ], "every restored call ran"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert not [e for e in outcome.events if e.kind is EventKind.RETRY]


async def test_an_unterminated_tool_call_tag_still_takes_the_corrective_retry():
    """Half a call restores nothing: the corrective retry runs, and the
    narration never lands as the answer."""
    half = "<tool_call>read_thing<arg_key>path</arg_key><arg_value>/app/T"
    outcome = await scripted_turn(Message.agent(half), Message.agent("done"))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2
    assert [
        (e.detail or {}).get("reason")
        for e in outcome.events
        if e.kind is EventKind.CORRECTION
    ] == ["unparsed_tool_call"]
    assert outcome.session.messages[-1].content == "done"


async def test_an_unchanged_read_digest_is_exempt_up_to_a_budget():
    """A few re-orienting reads of one file are free: the guard must not read
    them as a stalled loop -- but the record resumes after the budget."""
    digest = (
        "(unchanged since your earlier read of TASK.md: 1 lines, 3 bytes, "
        "sha256:abc123; pass force=true to read it again)"
    )
    VaryingTool.results = {"a": digest}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        vary(1, "a"),
        vary(2, "a"),
        vary(3, "a"),
        vary(4, "a"),
        Message.agent("done"),
        tool_plugin=VaryingTools,
        guard=RecordingGuard,
    )

    assert outcome.failure is None
    assert len(RecordingGuard.snapshots) == 4
    assert [snapshot.max_repeat for snapshot in RecordingGuard.snapshots] == [0, 0, 0, 1]
    assert [snapshot.no_progress_streak for snapshot in RecordingGuard.snapshots] == [
        0,
        0,
        0,
        0,
    ]
    assert not [e for e in outcome.events if e.kind is EventKind.GUARD]


async def test_a_capilogue_that_leaks_a_template_closes_on_the_marker():
    """The closing round that answers with a leaked tool-call template has
    not landed a final answer: it is rolled back like an empty one, and the
    turn closes on the limit marker instead of shipping the template."""
    template = (
        "<tool_call>read_thing<arg_key>path</arg_key>"
        "<arg_value>/app/TASK.md</arg_value></tool_call>"
    )
    outcome = await scripted_turn(
        call(1), call(2), call(3), Message.agent(template),
        loop_config={"max_rounds": 2},
    )

    assert outcome.failure is None
    assert outcome.session.messages[-1].content != template
    rollbacks = [e for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert [e.detail for e in rollbacks] == [{"reason": "unparsed_tool_call"}]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": "(round limit reached)"}


async def test_a_re_read_loop_still_reaches_the_repeat_guard():
    """Past the exemption budget the digest reads count again: a model that
    re-reads one file over and over is in a loop, and the guard must see it
    (one evaluated turn re-read the task spec 123 times)."""
    digest = (
        "(unchanged since your earlier read of TASK.md: 1 lines, 3 bytes, "
        "sha256:abc123; pass force=true to read it again)"
    )
    VaryingTool.results = {"a": digest}
    VaryingTool.ran_with = []
    outcome = await scripted_turn(
        *[vary(n, "a") for n in range(1, 9)],
        Message.agent("done"),
        tool_plugin=VaryingTools,
        guard=RecordingGuard,
    )

    assert outcome.failure is None
    counts = [snapshot.max_repeat for snapshot in RecordingGuard.snapshots]
    assert counts[:3] == [0, 0, 0], "the first reads are free"
    assert counts[-1] >= 3, "the loop reaches the guard's stop threshold"
