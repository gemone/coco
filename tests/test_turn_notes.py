"""The turn-notes contract: the one-shot guidance relay.

These pin the pluggy mechanics the contract leans on: a contributor declares
the spec it implements, the relay hands every implementation the session, the
spec and the previous round's calls, ``None`` declines, and the relay keeps
the delivery order the caller joins on. The plugins here are invented by the
tests; the shipped contributors have their own tests.
"""

import pytest
from coco.api.hooks import RoundCall, TurnNotesSpec, hookimpl
from coco.api.models import Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import ModelSpec

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio


def notes_plugin(name: str, note: str | None, seen: list | None = None) -> type[Plugin]:
    """A turn-notes contributor: ``note`` per call, ``None`` declines, and
    every call's arguments recorded on ``seen`` when a test hands one in.

    A distinct class per call, so two contributors can share one plan.
    """

    class P(Plugin):
        provides = ()

        async def setup(self, ctx):
            ctx.register_hookspecs(TurnNotesSpec)
            ctx.register_hooks(self)

        @hookimpl
        def turn_notes(self, session, spec, calls):
            if seen is not None:
                seen.append((session, spec, calls))
            return note

    P.__name__ = name
    return P


async def test_the_relay_hands_every_implementation_the_call_and_gathers_its_note():
    """One contributor: the relay reaches it with the session, the spec and
    the calls exactly as the caller passed them -- the argument wiring is
    part of the contract -- and the note comes back for the caller to stage."""
    seen: list[tuple[Session, ModelSpec, tuple[RoundCall, ...]]] = []
    session = Session(id="t")
    spec = ModelSpec(id="scripted")
    read = ToolCall(id="t1", name="read_file", arguments='{"path": "a.md"}')
    calls = (RoundCall(call=read, result="the content"),)
    async with assembly(plan_of(notes_plugin("notes", "Read the style guide first.", seen))) as (
        ctx,
        asm,
    ):
        await asm.setup_all()

        notes = ctx.hook.turn_notes(session=session, spec=spec, calls=calls)

    assert notes == ["Read the style guide first."]
    assert seen == [(session, spec, calls)], "the same objects, not copies"


async def test_none_declines_and_the_relay_keeps_the_delivery_order():
    """Two contributors answer and a third between them declines: the relay
    list carries the two notes in pluggy's delivery order -- latest registered
    first -- and the decline is not in it, so the caller's blank-line join
    never carries an empty paragraph."""
    plan = plan_of(
        notes_plugin("first", "FIRST NOTE"),
        notes_plugin("declining", None),
        notes_plugin("second", "SECOND NOTE"),
    )
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        notes = ctx.hook.turn_notes(session=Session(id="t"), spec=ModelSpec(id="scripted"), calls=())

    assert notes == ["SECOND NOTE", "FIRST NOTE"]


async def test_an_assembly_without_the_spec_has_no_relay():
    """The loop's guard: a hook name nobody declared is not present on the
    relay, so ``getattr(ctx.hook, "turn_notes", None)`` is how a caller asks
    before calling -- an assembly with no notes contributor stages no note."""
    async with assembly(plan_of()) as (ctx, asm):
        await asm.setup_all()

        assert getattr(ctx.hook, "turn_notes", None) is None
