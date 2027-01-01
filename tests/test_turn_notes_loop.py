"""The loop side of the turn-notes seam: one-shot guidance rides a model call.

The contract tests (``test_turn_notes``) pin the relay; these pin what the
loop does with it. A note rides the call after the calls it matched -- the
turn's first call when it matches the spec alone -- as one call-time-only
user-role message with agent provenance (never labelled the operator's own
words), leads a guard's nudge staged for the same call, and never reaches the
ledger. The notes contributors here are invented by the tests; the shipped
contributors have their own tests.
"""

from typing import ClassVar

import pytest
from coco.api.hooks import RoundCall, TurnNotesSpec, TurnVerdict, hookimpl
from coco.api.models import EventKind, Message, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import ModelSpec
from test_agent import RecordingGuard, ScriptedModel, TurnOutcome, scripted_turn

pytestmark = pytest.mark.anyio

NOTE = "The thing is read: answer now."


def call(n: int) -> Message:
    """One tool-call round of the stub read."""
    return Message.agent("", tool_calls=(ToolCall(id=f"t{n}", name="read_thing"),))


def roles(outcome: TurnOutcome) -> list[str]:
    """The ledger's shape, so a test can show no note landed in it."""
    return [m.role for m in outcome.session.messages]


def texts(outcome: TurnOutcome) -> list[str]:
    """Every ledger text, for the "the note is nowhere in it" assertion."""
    return [m.text for m in outcome.session.messages]


class RecordingNotes(Plugin):
    """A turn-notes double: records every call's ``(spec, calls)`` and answers
    with the next scripted note -- ``None`` once the script is spent.

    Subclasses declare their own ``seen`` list (class-level mutable state is
    shared otherwise), as the guard doubles do with their snapshots.
    """

    provides = ()

    notes: ClassVar[list[str | None]] = []
    seen: ClassVar[list[tuple[ModelSpec, tuple[RoundCall, ...]]]] = []

    async def setup(self, ctx):
        ctx.register_hookspecs(TurnNotesSpec)
        ctx.register_hooks(self)

    @hookimpl
    def turn_notes(self, session, spec, calls):
        type(self).seen.append((spec, tuple(calls)))
        return type(self).notes.pop(0) if type(self).notes else None


class ReadTriggered(RecordingNotes):
    """Guides once a ``read_thing`` call came back in the round it sees, and
    declines on any other round."""

    @hookimpl
    def turn_notes(self, session, spec, calls):
        type(self).seen.append((spec, tuple(calls)))
        if any(c.call.name == "read_thing" for c in calls):
            return NOTE
        return None


async def test_a_note_fires_on_the_turn_s_first_call_with_no_round_behind_it():
    """A contributor with guidance for the spec alone answers the very first
    call -- the calls it sees are empty, the spec is the one the call runs
    with -- and the text rides that call as a user-role agent-provenance
    message after the user's; the ledger keeps no trace of it."""

    class SpecTriggered(RecordingNotes):
        notes: ClassVar[list[str | None]] = ["Read the style guide first."]
        seen: ClassVar[list[tuple[ModelSpec, tuple[RoundCall, ...]]]] = []

    outcome = await scripted_turn(Message.agent("done"), system_plugins=[SpecTriggered])

    assert outcome.failure is None
    assert len(SpecTriggered.seen) == 1, "one model call, one consultation"
    assert SpecTriggered.seen[0][1] == (), "the first call has no round behind it"
    assert SpecTriggered.seen[0][0] is ScriptedModel.specs_seen[0], "the spec the call runs with"
    assert ScriptedModel.messages_seen[0][-1] == Message.context("Read the style guide first.")
    assert roles(outcome) == ["user", "assistant"], "the note never lands in the ledger"
    assert "Read the style guide first." not in texts(outcome)


async def test_a_note_matched_on_the_round_s_calls_rides_the_next_call_only():
    """The first round reads the thing; a contributor that guides once a read
    came back answers the second call -- it sees the call as the model made
    it and the result it read -- and the note rides that call alone: the
    first call carried none, the ledger keeps none."""

    class Notes(ReadTriggered):
        seen: ClassVar[list[tuple[ModelSpec, tuple[RoundCall, ...]]]] = []

    outcome = await scripted_turn(call(1), Message.agent("done"), system_plugins=[Notes])

    assert outcome.failure is None
    assert [calls for _, calls in Notes.seen] == [
        (),
        (RoundCall(call=ToolCall(id="t1", name="read_thing"), result="the content"),),
    ], "the previous round's call with the result the model read"
    assert Notes.seen[1][0] is ScriptedModel.specs_seen[1], "the spec the call runs with"
    assert ScriptedModel.messages_seen[0][-1] == Message.human("hi"), "the first call carries no note"
    assert ScriptedModel.messages_seen[1][-1] == Message.context(NOTE), "the note rides the next call"
    assert roles(outcome) == ["user", "assistant", "tool", "assistant"], "the note never lands in the ledger"
    assert NOTE not in texts(outcome)


async def test_a_note_leads_a_guard_nudge_staged_for_the_same_call():
    """A round whose guard nudges and whose read triggered a note: the next
    call carries both as one user-role message, the guidance first and the
    guard's line after a blank line; the guard's CORRECTION line stays its
    own, and the ledger keeps neither."""

    class Notes(ReadTriggered):
        seen: ClassVar[list[tuple[ModelSpec, tuple[RoundCall, ...]]]] = []

    class Nudging(RecordingGuard):
        verdicts: ClassVar[list[TurnVerdict | None]] = [TurnVerdict("nudge", "repeat", "change course")]

    outcome = await scripted_turn(call(1), Message.agent("done"), guard=Nudging, system_plugins=[Notes])

    assert outcome.failure is None
    assert ScriptedModel.messages_seen[1][-1] == Message.context(f"{NOTE}\n\nchange course")
    assert roles(outcome) == ["user", "assistant", "tool", "assistant"], "neither line lands in the ledger"
    assert NOTE not in texts(outcome) and "change course" not in texts(outcome)
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": "change course", "reason": "work_guard_nudge"}], (
        "the note is not a correction: the guard's line is the only one"
    )


async def test_an_assembly_without_a_notes_contributor_stages_no_note():
    """No spec declared, no relay: every call's message list is the ledger
    itself, nothing appended -- the seam is invisible to a plain assembly."""

    outcome = await scripted_turn(call(1), Message.agent("done"))

    assert outcome.failure is None
    assert roles(outcome) == ["user", "assistant", "tool", "assistant"]
    assert ScriptedModel.messages_seen[0] == outcome.session.messages[:1]
    assert ScriptedModel.messages_seen[1] == outcome.session.messages[:3]
