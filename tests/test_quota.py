"""Quota refusals abort a turn: no retry, no corrective, a visible failure.

The loop's recovery paths -- the truncated-empty retry and the round-budget
capilogue -- are for replies that produced nothing usable. A quota refusal is
not one: the provider will refuse the retry too, so the turn stops, keeps an
ERROR line with the provider's full message, and closes with its category.
"""

import pytest

from coco.agent.loop import _CAPILOGUE_PROMPT
from coco.api.errors import ProviderError, QuotaExceeded
from coco.api.models import EventKind, Message, ToolCall
from test_agent import ScriptedModel, scripted_turn

pytestmark = pytest.mark.anyio


def call(n: int) -> Message:
    """One tool-call round of the always-calling script."""
    return Message.agent("", tool_calls=(ToolCall(id=f"t{n}", name="read_thing"),))


def turn_events(outcome):
    return [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]


def error_events(outcome):
    return [e for e in outcome.events if e.kind is EventKind.ERROR]


async def test_a_quota_refusal_on_the_first_call_aborts_the_turn():
    """One model call, no retry, no correction: the exception propagates, the
    turn closes with ``error="quota"``, and the ERROR line carries the full
    provider message."""
    outcome = await scripted_turn(QuotaExceeded("openai: 429 quota exhausted"))

    assert isinstance(outcome.failure, QuotaExceeded)
    assert len(ScriptedModel.tools_seen) == 1, "no retry follows the refusal"
    assert [m.content for m in outcome.session.messages] == ["hi"], "nothing lands"
    assert [e.detail for e in error_events(outcome)] == [
        {"category": "quota", "text": "openai: 429 quota exhausted"}
    ]
    assert [e.detail for e in turn_events(outcome)] == [
        {"reply": "", "error": "quota"}
    ], "the turn is visibly failed, not a normal empty reply"
    assert not [
        e
        for e in outcome.events
        if e.kind in (EventKind.CORRECTION, EventKind.RETRY, EventKind.ROLLBACK)
    ], "no corrective scaffolding"


async def test_a_quota_refusal_leaves_no_review_or_capilogue_behind():
    """The refusal is not a truncated reply: neither the one-shot retry nor the
    capilogue prompt runs, so the trace holds no CORRECTION and only one model
    call."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        QuotaExceeded("anthropic: rate limit reached"),
    )

    assert isinstance(outcome.failure, QuotaExceeded)
    assert len(ScriptedModel.tools_seen) == 2, "first call plus the refused one"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in turn_events(outcome)] == [
        {"reply": "", "error": "quota"}
    ]


async def test_a_quota_refusal_during_the_capilogue_aborts_the_turn():
    """The budget's last call is refused: the capilogue's own prompt was
    already staged, but the refusal propagates with the same category and no
    second attempt."""
    outcome = await scripted_turn(
        call(1),
        call(2),
        call(3),
        QuotaExceeded("openai: 429"),
        loop_config={"max_rounds": 2},
    )

    assert isinstance(outcome.failure, QuotaExceeded)
    assert len(ScriptedModel.tools_seen) == 4, "the capilogue call is the last"
    assert ScriptedModel.tools_seen[3] == (), "the capilogue carries no tools"
    corrections = [e for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert [e.detail for e in corrections] == [
        {"text": _CAPILOGUE_PROMPT, "reason": "round_limit"}
    ], "only the capilogue's own prompt, no retry"
    assert [e.detail for e in error_events(outcome)] == [
        {"category": "quota", "text": "openai: 429"}
    ]
    assert [e.detail for e in turn_events(outcome)] == [
        {"reply": "", "error": "quota"}
    ]


async def test_a_non_quota_provider_error_keeps_the_provider_category():
    """An ordinary provider failure aborts the same way, but its category says
    ``provider``: the loop does not mistake it for a quota refusal."""
    outcome = await scripted_turn(ProviderError("openai: boom"))

    assert isinstance(outcome.failure, ProviderError)
    assert not isinstance(outcome.failure, QuotaExceeded)
    assert [e.detail for e in error_events(outcome)] == [
        {"category": "provider", "text": "openai: boom"}
    ]
    assert [e.detail for e in turn_events(outcome)] == [
        {"reply": "", "error": "provider"}
    ]


def test_a_quota_refusal_exits_with_the_dedicated_code():
    """Drivers tell quota apart by exit code, not by parsing stderr: tool
    output and answers share that stream, so '429' text is ambiguous."""
    import pytest
    import typer
    from coco.api.errors import QuotaExceeded
    from coco.cli import QUOTA_EXIT, _fail
    from coco.api.errors import ProviderError

    with pytest.raises(typer.Exit) as raised:
        _fail(QuotaExceeded("Error code: 429 - quota"))
    assert raised.value.exit_code == QUOTA_EXIT

    with pytest.raises(typer.Exit) as raised:
        _fail(ProviderError("boom"))
    assert raised.value.exit_code == 2
