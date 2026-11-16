"""The per-call audit trail and the round-budget capilogue.

Feature A pins the normalization contract at each provider boundary --
``finish_reason`` and ``usage`` on the assistant ``Message`` -- and its
survival through the session store. Feature B pins the loop semantics that
consume it: the capilogue round that lands an over-budget turn and the
one-shot guard for incomplete replies -- empty bodies and tool calls that
leaked into the text channel.
"""

import json
import re

import pytest
from msgspec.structs import replace

from coco.agent.loop import (
    _CAPILOGUE_PROMPT,
    _EMPTY_NUDGE,
    _EMPTY_REPLY_MARKER,
    _TRUNCATED_NUDGE,
    _UNPARSED_NUDGE,
    _UNPARSED_REPLY_MARKER,
)
from coco.api.models import EventKind, Message, Session, ToolCall
from coco.api.provider import Delta, DeltaKind
from coco.provider_anthropic.convert import (
    MessagesStreamAccumulator,
    from_messages_response,
    to_messages,
)
from coco.provider_openai.convert import ChatStreamAccumulator, from_chat_completion
from coco.provider_openai.convert_responses import ResponsesStreamAccumulator
from test_agent import ScriptedModel, Streamed, scripted_turn
from test_sessions_store import _lines, store_for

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

    lines = _lines(data_home / "sessions" / f"{session.id}.jsonl")
    landed = lines[1]["messages"]
    assert landed[0]["finish_reason"] == "stop"
    assert landed[0]["usage"] == {"input_tokens": 12, "output_tokens": 34}
    assert "usage" not in landed[1] and "finish_reason" not in landed[1]

    loaded = store.load(session.id)
    assert list(loaded.messages) == list(session.messages)


async def test_an_old_session_without_audit_fields_still_loads(data_home):
    """Old transcripts carry no ``finish_reason``/``usage`` keys: the fields
    default to ``None`` and the fold stays decodable."""
    home = data_home / "sessions"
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

    lines = _lines(data_home / "sessions" / f"{forked.id}.jsonl")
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
    path = data_home / "sessions" / f"{session.id}.jsonl"
    assets = data_home / "sessions" / "assets" / session.id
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

    lines = _lines(data_home / "sessions" / f"{target.id}.jsonl")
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
    assert [e.detail for e in assistant_finishes] == [{"reply": "the answer"}], (
        "one finish for the committed retry; the discarded attempt has none"
    )


async def test_a_persistently_truncated_model_ends_after_one_retry():
    """One retry is all the guard spends: the still-empty reply is not
    committed -- no empty assistant message lands -- and the turn closes on
    the explicit marker. The marker path emits one empty finish so the front
    can close the live block its discarded calls opened."""
    outcome = await scripted_turn(truncated(), truncated())

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "no second retry"
    assert [m.role for m in outcome.session.messages] == ["user"], (
        "neither empty reply nor the corrective prompt lands"
    )
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": _EMPTY_REPLY_MARKER}
    assistant_finishes = [
        e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED
    ]
    assert [e.detail for e in assistant_finishes] == [{"reply": ""}]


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
    """The one retry is the whole budget: a second empty, tool-less reply is
    not committed -- no empty assistant message lands -- and the turn closes
    on the explicit marker instead of an empty final reply."""
    outcome = await scripted_turn(
        replace(Message.agent(""), finish_reason="stop"),
        replace(Message.agent(""), finish_reason="stop"),
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "no second retry"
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
    """The retry's template is rejected too: narration is not an answer, so
    it never lands either and the turn closes naming the lost call. The
    marker path emits one empty finish to close the front's live block."""
    outcome = await scripted_turn(template(), template())

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2, "no second retry"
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
        {"reply": ""},  # the retry's structured call, committed with no body
        {"reply": "the answer"},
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


async def test_plain_prose_is_never_mistaken_for_an_unparsed_tool_call():
    """Only the distinctive template markers count: prose that merely uses
    ``to=`` is an ordinary answer and ends the turn without a retry."""
    prose = "The assignment syntax is to= value; there is no tool call here."
    outcome = await scripted_turn(Message.agent(prose))

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 1, "no retry"
    assert outcome.session.messages[-1].content == prose
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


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
