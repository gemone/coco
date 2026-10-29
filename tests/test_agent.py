"""The agent application: profile discovery, one turn, the chat facade.

These plugins are the first real extension of the core. Everything here runs
through the standard contracts -- provides/requires ordering, ownership, the
bus -- and the tests pin that the wiring holds end to end.
"""

import pytest
from coco.agent.capabilities import Loop
from coco.agent.cli import register
from coco.agent.loop import AgentLoop
from coco.agent.provider import EchoModel
from coco.api.config import AppConfig
from coco.api.errors import DiscoveryError
from coco.api.models import EventKind, Message, Session
from coco.api.plugin import Plugin
from coco.api.provider import Model
from coco.core import registry
from coco.core.bus import EventBus
from coco.core.config import load
from coco.core.discovery import Discovered
from coco.core.plan import plan_for
from coco.core.resolve import solve
from conftest import assembly
from typer.testing import CliRunner

pytestmark = pytest.mark.anyio

runner = CliRunner()


def test_the_agent_profile_comes_from_the_entry_point_package(coco_home):
    """Bundled profile packages are discovered like plugins: the agent
    distribution's listing is visible without any user-level profile file."""
    files = registry.profile_files()

    assert "agent" in files
    assert registry.plugin_names("agent") == ["agent-loop", "agent-echo"]


def test_a_broken_profile_package_is_a_discovery_error(monkeypatch, coco_home):
    """A profile package that cannot load is a loud discovery error naming the
    entry point -- the standard every other entry point is held to."""

    class Bad:
        name = "bad"

        def load(self):
            raise ImportError("boom")

    monkeypatch.setattr(registry, "entry_points", lambda group: [Bad()])

    with pytest.raises(DiscoveryError) as exc:
        registry.profile_files()

    assert "bad" in str(exc.value)
    assert "boom" in str(exc.value)


def test_the_agent_plan_orders_the_provider_before_the_loop(coco_home):
    """`Loop` hard-requires `Model`, so the echo provider sets up first, and
    both capabilities end up selected without an explicit `[select]`."""
    plan = plan_for(load(), profile="agent")

    assert [e.key for e in plan.order] == ["agent-echo", "agent-loop"]
    assert plan.selected == {Model: "echo", Loop: "simple"}


async def test_one_turn_calls_the_model_and_appends_the_reply(coco_home):
    """One turn: the reply lands in the session, both events are delivered to
    a subscriber, and both carry the same trace -- the turn is one chain."""
    seen = []
    events = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx):
            async def handler(event):
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
        "agent-loop": Discovered(key="agent-loop", cls=AgentLoop),
        "agent-echo": Discovered(key="agent-echo", cls=EchoModel),
        "audit": Discovered(key="audit", cls=Audit),
    }
    plan = solve(list(found), found, AppConfig(), "p")
    bus = EventBus()

    async with assembly(plan, bus=bus) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        session = Session(id="t")
        session.append(Message.human("hi"))
        await loop.run_turn(ctx, session, model=None)
        await bus.drain()

    assert [m.role for m in session.messages] == ["user", "assistant"]
    assert session.messages[-1].content == "echo: hi"
    assert [e.kind for e in events] == [EventKind.TURN_STARTED, EventKind.TURN_FINISHED]
    assert len({e.trace_id for e in events}) == 1, "the turn is one causal chain"


def test_chat_replies_through_the_whole_stack(coco_home):
    """`coco chat` assembles the bundled profile, drives one turn per line and
    prints the reply; EOF closes the session cleanly."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="hi\n")

    assert result.exit_code == 0, result.output
    assert "echo: hi" in result.output
