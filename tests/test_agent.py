"""The agent application: profile discovery, one turn, the chat facade.

These plugins are the first real extension of the core. Everything here runs
through the standard contracts -- provides/requires ordering, ownership, the
bus -- and the tests pin that the wiring holds end to end.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

import anyio
import pytest
from coco.agent.capabilities import Console, Gate, Loop
from coco.agent.cli import register
from coco.agent.loop import AgentLoop
from coco.agent.provider import EchoModel
from coco.agent.tui import ChatUI
from coco.api.commands import CommandPlugin
from coco.api.config import AppConfig
from coco.api.errors import DiscoveryError, ProviderError
from coco.api.hooks import hookimpl
from coco.api.models import Event, EventKind, Message, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import FacadePlugin, Model
from coco.api.tools import Tool, ToolPlugin
from coco.core import registry
from coco.core.bus import EventBus
from coco.core.config import load
from coco.core.discovery import Discovered
from coco.core.plan import plan_for
from coco.core.resolve import solve
from conftest import assembly, entry
from typer.testing import CliRunner

pytestmark = pytest.mark.anyio

runner = CliRunner()


def test_the_agent_profile_comes_from_the_entry_point_package(coco_home):
    """Bundled profile packages are discovered like plugins: the agent
    distribution's listing is visible without any user-level profile file."""
    files = registry.profile_files()

    assert "agent" in files
    assert registry.plugin_names("agent") == [
        "tools",
        "agent-loop",
        "agent-echo",
        "agent-commands",
    ]


def test_the_provider_profiles_gain_the_tools_plugin(coco_home):
    """The three provider profiles list tools ahead of the loop: tools has no
    requires and keeps its listing slot, and the loop still orders behind its
    provider (Model before Loop) at solve time. The command plugin closes
    every listing."""
    assert registry.plugin_names("openai") == [
        "tools",
        "agent-loop",
        "openai",
        "agent-commands",
    ]
    assert registry.plugin_names("openai-responses") == [
        "tools",
        "agent-loop",
        "openai-responses",
        "agent-commands",
    ]
    assert registry.plugin_names("anthropic") == [
        "tools",
        "agent-loop",
        "anthropic",
        "agent-commands",
    ]


def test_the_provider_plans_order_the_loop_after_the_provider(coco_home):
    """The solved order for a provider profile: tools, then the provider
    (Model), then the loop (which requires Model), then the command plugin,
    which requires nothing and holds its listing slot at the tail."""
    for profile, provider in (
        ("openai", "openai"),
        ("openai-responses", "openai-responses"),
        ("anthropic", "anthropic"),
    ):
        plan = plan_for(load(), profile=profile)
        assert [e.key for e in plan.order] == [
            "tools",
            provider,
            "agent-loop",
            "agent-commands",
        ]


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
    """`Loop` hard-requires `Model`, so the echo provider sets up before the
    loop, and both capabilities end up selected without an explicit `[select]`.
    `tools` has no requires, so it keeps its profile-list slot at the front;
    the ordering edge is echo -> loop, nothing more."""
    plan = plan_for(load(), profile="agent")

    assert [e.key for e in plan.order] == [
        "tools",
        "agent-echo",
        "agent-loop",
        "agent-commands",
    ]
    assert plan.selected == {Model: "echo", Loop: "simple"}


def test_a_driver_plugin_joins_the_plan_after_the_profiles_own_names(coco_home):
    """``extra`` is the driver's injection seam: the plugin's key is appended to
    the profile's listing and orders under the same rules, so the UI attaches
    without touching the profile file or the entry points."""

    class Extra(Plugin):
        provides = ()

    extra = Discovered(key="chat:Extra", cls=Extra, dist="driver")
    plan = plan_for(load(), profile="agent", extra={"chat:Extra": extra})

    assert [e.key for e in plan.order] == [
        "tools",
        "agent-echo",
        "agent-loop",
        "agent-commands",
        "chat:Extra",
    ]
    assert plan.order[-1].dist == "driver"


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
    """`coco chat` assembles the bundled profile with the injected UI plugin,
    selects a config, drives one turn per line, and the reply is rendered by
    the UI's subscription off TURN_FINISHED; EOF closes the session cleanly."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="/model echo\nhi\n")

    assert result.exit_code == 0, result.output
    assert "model -> echo" in result.output
    assert "echo: hi" in result.output


def test_a_message_before_any_selection_is_reported_and_runs_no_turn(coco_home):
    """No configuration default exists: with no /model selection the drive
    reports how to select one and runs nothing -- the echo model included."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="hi\n")

    assert result.exit_code == 0, result.output
    assert "no model selected — open the menu with /menu or run /model <name>" in result.output
    assert "echo: hi" not in result.output


def test_a_bare_model_command_prints_the_usage_line(coco_home):
    """`/model` with no name selects nothing and prints the usage line."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="/model\n")

    assert result.exit_code == 0, result.output
    assert "usage: /model <name> — the menu lists the configured names" in result.output
    assert "model ->" not in result.output


async def test_a_tool_result_reaches_the_front_whole(coco_home):
    """The transcript is where a human checks what a tool returned, so the
    TOOL_FINISHED detail keeps thousands of characters while the call's
    arguments stay head-clipped for identification."""

    class LongTool(Tool):
        name = "long"
        description = "returns a long text"
        #: A proxy, not a dict literal: the protocol declares it mutable, so a
        #: ClassVar would break the structural match pyright does.
        parameters: Mapping[str, Any] = MappingProxyType({})
        read_only = True

        async def run(self, arguments):
            return "x" * 1000

    class LongTools(ToolPlugin):
        @hookimpl
        def tools(self):
            return (LongTool(),)

    scripted = Message.agent("", tool_calls=(ToolCall(id="t1", name="long", arguments="{}"),))
    outcome = await scripted_turn(scripted, Message.agent("done"), tool_plugin=LongTools)

    finished = [e for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finished and finished[0].detail is not None
    assert len(finished[0].detail["result"]) == 1000


def test_line_mode_says_when_no_provider_is_configured(coco_home):
    """A pipe with nothing configured keeps running on echo, but stderr says
    so -- the echo stand-in must not pass for a real model choice."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="hi\n")

    assert result.exit_code == 0, result.output
    assert "no model provider configured" in (result.stderr + result.output)


def test_line_mode_names_the_configured_provider_while_echo_runs(coco_home):
    """With a real provider configured, a line-mode session still runs on the
    echo profile the default names -- so stderr says echo is in use and how
    to reach the configured provider instead."""
    import typer

    from coco.core.paths import config_file

    config_file().write_text('[openai]\ndefault = "fast"\n\n[openai.models.fast]\nmodel = "x"\n')
    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="hi\n")

    assert result.exit_code == 0, result.output
    assert "echo model in use; configured providers: openai" in (result.stderr + result.output)
    assert "coco chat -p openai" in result.stderr + result.output


def test_chat_exits_cleanly_on_both_quit_spellings(coco_home):
    """``quit`` and ``/quit`` both end the session: the drive breaks out of the
    read loop and the session tears down with exit 0."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    for farewell in ("/quit\n", "quit\n"):
        result = runner.invoke(chat_app, [], input=farewell)

        assert result.exit_code == 0, result.output


async def test_the_chat_loop_restarts_into_the_profile_and_model_the_front_asked_for(
    coco_home, monkeypatch
):
    """The restart loop is the provider switch: the front's restart names the
    next session's profile and model config, config is re-loaded each
    iteration, and a session without a request ends the loop."""
    from coco.agent import cli as agent_cli
    from types import SimpleNamespace

    class StubUI:
        """The front stand-in: each session leaves one scripted restart ask."""

        restart_profile: str | None = None
        restart_model: str | None = None

    restarts = iter([("openai", "deep"), (None, None)])
    profiles: list[str | None] = []
    models: list[str | None] = []
    front: list[StubUI] = []

    async def fake_run_session(config, *, profile=None, drive=None, extra=None):
        profiles.append(profile)
        ui = StubUI()
        ui.restart_profile, ui.restart_model = next(restarts)
        front.append(ui)
        if drive is not None:
            await drive(SimpleNamespace(select=lambda cap: ui))

    async def fake_drive(seen, initial_model, ctx):
        seen.append(ctx.select(Console))
        models.append(initial_model)

    monkeypatch.setattr(agent_cli, "run_session", fake_run_session)
    monkeypatch.setattr(agent_cli, "_drive", fake_drive)

    await agent_cli._run(None)

    assert profiles == [None, "openai"]
    assert models == [None, "deep"], "the restart carries the model into the next session"


def test_the_front_config_maps_the_active_provider_to_menu_rows(coco_home):
    """The menu's rows come from the active provider's section: named configs
    with model ids and no default marker; a section that parses puts its
    provider among the switch targets and its names into the suggestion pool."""
    config = {
        "openai": {
            "default": "fast",
            "models": {
                "fast": {"model": "gpt-4o-mini"},
                "big": {"model": "gpt-4o"},
            },
        },
        "anthropic": {"models": {"claude": {"model": "claude-sonnet-4"}}},
    }
    front = ChatUI._front("openai", config)

    assert front.provider == "openai"
    assert front.entries == [("fast", "gpt-4o-mini"), ("big", "gpt-4o")]
    assert front.configured == {"openai", "anthropic"}
    assert front.names == {"openai": {"fast", "big"}, "anthropic": {"claude"}}


def test_the_front_config_offers_only_parsing_providers_as_switch_targets(coco_home):
    """A missing, empty or broken section keeps its provider off the switch
    list -- the menu offers it as an add-model row instead, never a switch
    that would fail the next assembly."""
    assert ChatUI._front("", {}).configured == frozenset()
    broken = {"openai": {}}
    assert ChatUI._front("echo", broken).configured == frozenset()
    assert ChatUI._front("openai", broken).configured == frozenset()


def test_a_broken_provider_section_lists_no_rows(coco_home):
    """An entry without a model breaks the section: the menu lists no model
    rows rather than failing the front."""
    broken = {"openai": {"models": {"a": {"model": "x"}, "b": {}}}}
    front = ChatUI._front("openai", broken)

    assert (front.provider, front.entries) == ("openai", [])


def test_chat_tools_lists_the_builtins(coco_home):
    """``/tools`` reports the aggregated toolset through the built-in commands
    plugin -- the agent profile includes the tools dist, so every built-in name
    shows, read-only ones marked."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="/tools\n")

    assert result.exit_code == 0, result.output
    for name in ("read_file", "write_file", "edit_file", "run_command", "glob", "grep"):
        assert name in result.output
    assert "read_file  ro" in result.output
    assert "write_file  ro" not in result.output, "write_file mutates: unmarked"


def test_chat_unknown_command_names_the_available_commands(coco_home):
    """The drive's unknown-command line lists the dispatchable set: the three
    built-ins plus every plugin command (``tools`` is a plugin command)."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, [], input="/nope\n")

    assert result.exit_code == 0, result.output
    assert "unknown command /nope; commands: menu, model, quit, tools" in result.output


class GreetCommand:
    """A contributed command: answers with its arguments."""

    name = "greet"
    summary = "greet the operator"

    async def run(self, ctx, arguments):
        return f"hello {arguments}".strip()


class GreetCommands(CommandPlugin):
    """Contributes the greeting through the commands extension point."""

    provides = ()

    @hookimpl
    def commands(self):
        return (GreetCommand(),)


class RecordingConsole(Plugin, Console):
    """Provides ``Console``: replays scripted lines and records what the drive
    reports, so the dispatch is observable without a front."""

    provides = ((Console, "recording"),)
    lines: ClassVar[list[str]] = []
    reports: ClassVar[list[str]] = []
    models: ClassVar[list[str | None]] = []
    menus: ClassVar[int] = 0

    async def setup(self, ctx):
        ctx.provide(Console, "recording", self)

    async def receive(self):
        return self.lines.pop(0) if self.lines else None

    def request_cancel(self): ...

    async def wait_cancel(self): ...

    def report(self, text):
        RecordingConsole.reports.append(text)

    def set_model(self, name):
        RecordingConsole.models.append(name)

    def open_menu(self):
        RecordingConsole.menus += 1


class QuietLoop(Plugin, Loop):
    """Provides ``Loop``: the drive selects it, but the scripted lines never
    open a turn."""

    provides = ((Loop, "quiet"),)

    async def setup(self, ctx):
        ctx.provide(Loop, "quiet", self)

    async def run_turn(self, ctx, session, *, model=None): ...


async def test_a_plugin_command_runs_and_its_return_value_is_reported(coco_home):
    """The drive aggregates the commands hook, dispatches a contributed name,
    and reports the returned line; an unknown name lists the whole set."""
    from coco.agent.cli import _drive

    RecordingConsole.lines = ["/greet there", "/nope"]
    RecordingConsole.reports = []
    RecordingConsole.models = []
    RecordingConsole.menus = 0
    found = {
        "greet": entry("greet", GreetCommands),
        "console": entry("console", RecordingConsole),
        "quiet-loop": entry("quiet-loop", QuietLoop),
    }
    plan = solve(list(found), found, AppConfig(), "p")

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        await _drive([], None, ctx)

    assert RecordingConsole.reports == [
        "hello there",
        "unknown command /nope; commands: greet, menu, model, quit",
    ]


class RecordingLoop(Plugin, Loop):
    """Provides ``Loop``: records each turn's session size and model choice,
    so the drive's gating is observable without a model backend."""

    provides = ((Loop, "recording"),)

    turns: ClassVar[list[tuple[int, str | None]]] = []

    async def setup(self, ctx):
        ctx.provide(Loop, "recording", self)

    async def run_turn(self, ctx, session, *, model=None):
        RecordingLoop.turns.append((len(session.messages), model))


async def run_drive(lines: list[str], initial_model: str | None) -> None:
    """One drive over a recording console and loop."""
    from coco.agent.cli import _drive

    RecordingConsole.lines = lines
    RecordingConsole.reports = []
    RecordingConsole.models = []
    RecordingConsole.menus = 0
    RecordingLoop.turns = []
    found = {
        "console": entry("console", RecordingConsole),
        "recording-loop": entry("recording-loop", RecordingLoop),
    }
    plan = solve(list(found), found, AppConfig(), "p")

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        await _drive([], initial_model, ctx)


async def test_a_message_with_no_model_selected_is_reported_and_runs_no_turn():
    """The report is the drive's; nothing is appended to the session and no
    turn opens -- a provider is never called without a selection."""
    await run_drive(["hi"], None)

    assert RecordingConsole.reports == [
        "no model selected — open the menu with /menu or run /model <name>"
    ]
    assert RecordingLoop.turns == [], "no session message was appended, no turn ran"


async def test_model_selects_the_config_and_the_next_message_uses_it():
    await run_drive(["/model fast", "hi"], None)

    assert RecordingConsole.models == ["fast"]
    assert RecordingLoop.turns == [(1, "fast")]


async def test_a_bare_model_line_prints_usage_and_selects_nothing():
    await run_drive(["/model"], None)

    assert RecordingConsole.reports == [
        "usage: /model <name> — the menu lists the configured names"
    ]
    assert RecordingConsole.models == []
    assert RecordingLoop.turns == []


class ScriptedModel(FacadePlugin, Model):
    """Provides ``Model``: pops the next scripted entry per call -- an
    exception entry is raised instead of replied -- and records the ``tools``
    kwarg it was called with."""

    provides = ((Model, "scripted"),)

    script: ClassVar[list[Any]] = []
    tools_seen: ClassVar[list[Sequence[Tool] | None]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Message:
        ScriptedModel.tools_seen.append(tools)
        step = ScriptedModel.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class ThingTool:
    """A stub ``Tool``: records its arguments on the class, answers ``result``
    -- or raises, when a test asks for that."""

    name = "read_thing"
    description = "reads the thing"
    #: A proxy, not a dict literal: the ``Tool`` protocol declares ``parameters``
    #: mutable, so a ``ClassVar`` would break the structural match pyright does.
    parameters: Mapping[str, Any] = MappingProxyType({})
    read_only = True
    result: ClassVar[str] = "the content"
    raises: ClassVar[type[BaseException] | None] = None
    ran_with: ClassVar[list[dict[str, Any]]] = []

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        raises = type(self).raises
        if raises is not None:
            raise raises("boom")
        return type(self).result


class WriteTool(ThingTool):
    """The non-read-only twin: same stub behavior, default policy ``ask``."""

    name = "write_thing"
    description = "writes the thing"
    read_only = False
    ran_with: ClassVar[list[dict[str, Any]]] = []


class ThingTools(ToolPlugin):
    """Contributes the stub tools through the tools extension point."""

    read_thing = ThingTool()
    write_thing = WriteTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [ThingTools.read_thing, ThingTools.write_thing]


class StubGate(FacadePlugin, Gate):
    """Provides ``Gate``: records every ask; ``answer`` decides, and ``raises``
    lets a test interrupt the turn mid-approval."""

    provides = ((Gate, "stub"),)

    answer: ClassVar[bool] = True
    raises: ClassVar[bool] = False
    asked: ClassVar[list[tuple[str, str]]] = []

    async def ask(self, tool: str, preview: str) -> bool:
        StubGate.asked.append((tool, preview))
        if StubGate.raises:
            raise ProviderError("the UI died mid-approval")
        return StubGate.answer


class HandoffATool(ThingTool):
    """The parked half of a handoff pair: its run waits on ``proceed``, an
    event only its sibling sets -- a serial batch parks here until a deadline
    proves it dead. The test hands the pair a fresh event before the turn."""

    name = "a_thing"
    description = "parks until its sibling runs"
    proceed: ClassVar[anyio.Event | None] = None
    result: ClassVar[str] = "a content"
    ran_with: ClassVar[list[dict[str, Any]]] = []

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        event = type(self).proceed
        if event is not None:
            await event.wait()
        return type(self).result


class HandoffBTool(ThingTool):
    """The releasing half: its run sets the sibling's event, then answers."""

    name = "b_thing"
    description = "releases its parked sibling"
    result: ClassVar[str] = "b content"
    ran_with: ClassVar[list[dict[str, Any]]] = []

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        event = HandoffATool.proceed
        if event is not None:
            event.set()
        return type(self).result


class HandoffTools(ToolPlugin):
    """Contributes the handoff pair through the tools extension point."""

    a_thing = HandoffATool()
    b_thing = HandoffBTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [HandoffTools.a_thing, HandoffTools.b_thing]


class BrokenTool(ThingTool):
    """The failing twin: same stub shape, its ``raises`` is fixed at the
    class so one batch can mix a raising call with a passing one."""

    name = "bad_thing"
    description = "always raises"
    raises: ClassVar[type[BaseException] | None] = RuntimeError
    ran_with: ClassVar[list[dict[str, Any]]] = []


class MixedTools(ToolPlugin):
    """Contributes a healthy read beside the raising twin."""

    healthy = ThingTool()
    failing = BrokenTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [MixedTools.healthy, MixedTools.failing]


class ParkTool(ThingTool):
    """The slow twin: signals ``started`` the moment its run begins -- the
    caller's proof that TOOL_STARTED already fired -- then parks forever,
    resumable only by cancellation."""

    name = "park_thing"
    description = "parks once it starts"
    started: ClassVar[anyio.Event | None] = None
    ran_with: ClassVar[list[dict[str, Any]]] = []

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        started = type(self).started
        if started is not None:
            started.set()
        await anyio.sleep_forever()
        return type(self).result  # unreachable: only cancellation resumes


class ParkTools(ToolPlugin):
    """Contributes the parking read beside a healthy one."""

    parked = ParkTool()
    healthy = ThingTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [ParkTools.parked, ParkTools.healthy]


@dataclass
class TurnOutcome:
    """What one scripted turn produced. A raised exception is recorded rather
    than propagated, so the repaired ledger stays inspectable."""

    session: Session
    events: list[Event]
    failure: Exception | None


async def scripted_turn(
    *replies: Message | Exception,
    loop_config: Mapping[str, Any] | None = None,
    gate: bool = False,
    gate_answer: bool = True,
    gate_raises: bool = False,
    tool_raises: type[BaseException] | None = None,
    tool_plugin: type[ToolPlugin] = ThingTools,
) -> TurnOutcome:
    """Assemble the scripted model, the loop and the tool stubs -- plus the
    gate when ``gate``; ``tool_plugin`` swaps the stub toolset for a custom
    one. The knobs reset per call, so the tests stay independent of each other
    and of file order."""
    ScriptedModel.script = list(replies)
    ScriptedModel.tools_seen = []
    ThingTool.ran_with = []
    WriteTool.ran_with = []
    ThingTool.raises = tool_raises
    StubGate.asked = []
    StubGate.answer = gate_answer
    StubGate.raises = gate_raises
    events: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx):
            async def handler(event: Event) -> None:
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
        "agent-model": entry("agent-model", ScriptedModel),
        "agent-loop": entry("agent-loop", AgentLoop),
        "agent-audit": entry("agent-audit", Audit),
        "thing-tools": entry("thing-tools", tool_plugin),
    }
    if gate:
        found["agent-gate"] = entry("agent-gate", StubGate)
    app = AppConfig(plugin_config={"agent-loop": dict(loop_config or {})})
    plan = solve(list(found), found, app, "p")
    outcome = TurnOutcome(Session(id="t"), events, None)
    outcome.session.append(Message.human("hi"))
    bus = EventBus()

    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        try:
            await loop.run_turn(ctx, outcome.session, model=None)
        except Exception as exc:
            outcome.failure = exc
        await bus.drain()
    return outcome


async def test_a_tool_round_appends_the_results_and_finishes_with_the_reply():
    """One tool round: the result lands as a tool message, the next model call
    sees the aggregated toolset, and the events name the round in order."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
    )

    assert [(m.role, m.content, m.tool_call_id) for m in outcome.session.messages] == [
        ("user", "hi", None),
        ("assistant", "", None),
        ("tool", "the content", "t1"),
        ("assistant", "done", None),
    ]
    assert ScriptedModel.tools_seen == [
        (ThingTools.read_thing, ThingTools.write_thing),
        (ThingTools.read_thing, ThingTools.write_thing),
    ]
    assert ThingTool.ran_with == [{"x": 1}]
    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, None),
        (EventKind.TOOL_STARTED, {"call": "t1", "tool": "read_thing", "args": '{"x": 1}'}),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "read_thing", "result": "the content"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]
    assert len({e.trace_id for e in outcome.events}) == 1, "the turn is one causal chain"


async def test_a_deny_policy_answers_the_call_without_running_the_tool():
    """``deny`` never runs the tool: the denial goes back as the result text
    and the loop carries on -- the model answers from the denial."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
        loop_config={"permissions": {"read_thing": "deny"}},
    )

    assert outcome.session.messages[2].content == "(denied: read_thing)"
    assert ThingTool.ran_with == []
    assert len(ScriptedModel.tools_seen) == 2, "the denial went back; the model answered"
    assert outcome.session.messages[-1].content == "done"
    # The refusal is still a pair of events: a front shows the call the agent
    # attempted and why it never ran.
    finished = [e for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finished and finished[0].detail is not None
    assert (finished[0].detail["call"], finished[0].detail["result"]) == (
        "t1",
        "(denied: read_thing)",
    )
    assert [e.kind for e in outcome.events] == [
        EventKind.TURN_STARTED,
        EventKind.TOOL_STARTED,
        EventKind.TOOL_FINISHED,
        EventKind.TURN_FINISHED,
    ]
    assert outcome.failure is None


async def test_an_ask_policy_without_a_gate_denies_instead_of_prompting():
    """No UI attached: an ``ask`` policy denies rather than prompts."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
        loop_config={"permissions": {"read_thing": "ask"}},
    )

    assert outcome.session.messages[2].content == (
        "(denied: read_thing needs approval and no UI is attached)"
    )
    assert ThingTool.ran_with == []
    assert len(ScriptedModel.tools_seen) == 2
    assert outcome.session.messages[-1].content == "done"


async def test_an_ask_policy_runs_the_tool_when_the_gate_approves():
    """With a gate attached, ``ask`` consults it; on approval the tool runs
    with the parsed arguments."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"read_thing": "ask"}},
        gate=True,
    )

    assert StubGate.asked == [("read_thing", 'read_thing {"x": 1}')]
    assert ThingTool.ran_with == [{"x": 1}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.session.messages[-1].content == "done"


async def test_an_ask_policy_reports_a_refusal_from_the_gate():
    """The operator's no is the result text; the tool never runs."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"read_thing": "ask"}},
        gate=True,
        gate_answer=False,
    )

    assert StubGate.asked == [("read_thing", 'read_thing {"x": 1}')]
    assert ThingTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"
    assert outcome.session.messages[-1].content == "done"


async def test_the_default_policy_lets_read_only_tools_run_and_asks_the_rest():
    """With no permission entry at all, ``read_only`` is the whole policy:
    reading runs, writing denies for lack of a gate."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="read_thing"),
                ToolCall(id="t2", name="write_thing"),
            ),
        ),
        Message.agent("done"),
    )

    assert outcome.session.messages[2].content == "the content"
    assert outcome.session.messages[3].content == (
        "(denied: write_thing needs approval and no UI is attached)"
    )
    assert WriteTool.ran_with == []
    assert outcome.session.messages[-1].content == "done"


async def test_an_unknown_tool_name_becomes_the_result_and_the_loop_continues():
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="nope"),)),
        Message.agent("done"),
    )

    assert outcome.session.messages[2].content == "(unknown tool: nope)"
    assert len(ScriptedModel.tools_seen) == 2, "the loop carried on"
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_a_raising_tool_reports_the_error_and_the_loop_continues():
    """A tool's exception becomes the result text -- the TOOL_FINISHED event
    still fires, and the model self-corrects from it."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
        tool_raises=RuntimeError,
    )

    assert outcome.session.messages[2].content == "(error: boom)"
    assert [(e.kind, e.detail) for e in outcome.events][1:3] == [
        (EventKind.TOOL_STARTED, {"call": "t1", "tool": "read_thing", "args": "{}"}),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "read_thing", "result": "(error: boom)"}),
    ]
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_the_round_limit_stops_the_loop_with_a_balanced_ledger():
    """``max_rounds=1``: the next reply's tool calls are filled with the limit
    text and the loop stops -- the script holds exactly two replies, so a
    further model call would pop an empty script and fail."""
    def call(n):
        return Message.agent("", tool_calls=(ToolCall(id=f"t{n}", name="read_thing"),))

    outcome = await scripted_turn(call(1), call(2), loop_config={"max_rounds": 1})

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 2
    assert [m.role for m in outcome.session.messages] == [
        "user", "assistant", "tool", "assistant", "tool",
    ]
    assert outcome.session.messages[4].content == "(round limit reached)"
    asked = {c.id for m in outcome.session.messages if m.role == "assistant" for c in m.tool_calls}
    answered = {m.tool_call_id for m in outcome.session.messages if m.role == "tool"}
    assert asked == answered == {"t1", "t2"}, "the ledger stays balanced"


async def test_a_provider_failure_interrupts_the_turn_without_finishing_it():
    """The second model call fails: the exception propagates, the ledger is
    left balanced and TURN_FINISHED does not fire."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        ProviderError("boom"),
    )

    assert isinstance(outcome.failure, ProviderError)
    assert outcome.session.messages[2].content == "the content"
    assert EventKind.TURN_FINISHED not in [e.kind for e in outcome.events]
    asked = {c.id for m in outcome.session.messages if m.role == "assistant" for c in m.tool_calls}
    answered = {m.tool_call_id for m in outcome.session.messages if m.role == "tool"}
    assert asked == answered, "the ledger stays balanced"


async def test_an_interrupt_mid_round_fills_the_open_call_and_skips_the_finish():
    """A gate dying mid-approval leaves the tool call unanswered; the repair
    fills it with ``(turn interrupted)`` and the turn does not finish."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("unreached"),
        loop_config={"permissions": {"read_thing": "ask"}},
        gate=True,
        gate_raises=True,
    )

    assert isinstance(outcome.failure, ProviderError)
    assert outcome.session.messages[2].content == "(turn interrupted)"
    assert EventKind.TURN_FINISHED not in [e.kind for e in outcome.events]


async def test_two_calls_in_a_round_run_concurrently():
    """a_thing's run parks until b_thing's run releases it: a serial batch
    parks forever and the deadline fires instead. Both results still land in
    call order -- a_thing finishes last and still leads the ledger."""
    outcome: TurnOutcome | None = None
    with anyio.move_on_after(2.0) as scope:
        HandoffATool.proceed = anyio.Event()
        HandoffATool.ran_with = []
        HandoffBTool.ran_with = []
        outcome = await scripted_turn(
            Message.agent(
                "",
                tool_calls=(
                    ToolCall(id="t1", name="a_thing"),
                    ToolCall(id="t2", name="b_thing"),
                ),
            ),
            Message.agent("done"),
            tool_plugin=HandoffTools,
        )

    assert outcome is not None
    assert not scope.cancelled_caught, "the batch ran serially and parked past the deadline"
    assert [m.content for m in outcome.session.messages[2:4]] == ["a content", "b content"]
    assert HandoffATool.ran_with == [{}]
    assert HandoffBTool.ran_with == [{}]
    assert outcome.session.messages[-1].content == "done"


async def test_the_gate_is_asked_serially_in_call_order_before_any_tool_runs():
    """Two ``ask`` calls: the gate sees them one at a time, strictly in call
    order; only then do both tools run, and the ledger keeps call order."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),
                ToolCall(id="t2", name="write_thing", arguments='{"y": 2}'),
            ),
        ),
        Message.agent("done"),
        gate=True,
    )

    assert StubGate.asked == [
        ("write_thing", 'write_thing {"x": 1}'),
        ("write_thing", 'write_thing {"y": 2}'),
    ], "the gate saw the calls one at a time, in call order"
    # Execution order is the scheduler's: parallel children start in either order.
    assert sorted(WriteTool.ran_with, key=sorted) == [{"x": 1}, {"y": 2}]
    assert [m.content for m in outcome.session.messages[2:4]] == ["the content", "the content"]
    assert outcome.session.messages[-1].content == "done"


async def test_a_mixed_batch_lands_the_ledger_in_call_order():
    """Three calls -- approved, refused by policy, approved: the round's tool
    messages read in call position, the executed results and the denial
    interleaved by where each call sits."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="read_thing"),
                ToolCall(id="t2", name="write_thing"),
                ToolCall(id="t3", name="read_thing"),
            ),
        ),
        Message.agent("done"),
    )

    assert [m.content for m in outcome.session.messages[2:5]] == [
        "the content",
        "(denied: write_thing needs approval and no UI is attached)",
        "the content",
    ]
    assert WriteTool.ran_with == []
    assert outcome.session.messages[-1].content == "done"


async def test_a_raising_sibling_does_not_lose_the_healthy_one():
    """Two executed calls, one raises: the error text becomes the first call's
    result while the healthy sibling's result still lands beside it, both in
    call order."""
    BrokenTool.ran_with = []
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="bad_thing"),
                ToolCall(id="t2", name="read_thing"),
            ),
        ),
        Message.agent("done"),
        tool_plugin=MixedTools,
    )

    assert [(m.role, m.tool_call_id, m.content) for m in outcome.session.messages[2:4]] == [
        ("tool", "t1", "(error: boom)"),
        ("tool", "t2", "the content"),
    ]
    assert BrokenTool.ran_with == [{}]
    assert ThingTool.ran_with == [{}]
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_a_cancelled_batch_keeps_completed_results_and_fills_the_rest():
    """Cancelling the turn mid-batch, during the execution phase: the sibling
    that finished before the cancel keeps its result -- it lands ahead of the
    fill -- and the parked call fills with ``(turn interrupted)``. The repair
    must not lose completed work to the fill."""
    reply = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="t1", name="park_thing"),
            ToolCall(id="t2", name="read_thing"),
        ),
    )
    ScriptedModel.script = [reply, Message.agent("unreached")]
    ScriptedModel.tools_seen = []
    ThingTool.ran_with = []
    ThingTool.raises = None
    ParkTool.ran_with = []
    StubGate.asked = []
    events: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx):
            async def handler(event: Event) -> None:
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
        "agent-model": entry("agent-model", ScriptedModel),
        "agent-loop": entry("agent-loop", AgentLoop),
        "agent-audit": entry("agent-audit", Audit),
        "thing-tools": entry("thing-tools", ParkTools),
    }
    app = AppConfig()
    plan = solve(list(found), found, app, "p")
    outcome = TurnOutcome(Session(id="t"), events, None)
    outcome.session.append(Message.human("hi"))
    bus = EventBus()

    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        async with anyio.create_task_group() as tg:
            tg.start_soon(loop.run_turn, ctx, outcome.session)
            started = anyio.Event()
            ParkTool.started = started
            await started.wait()
            tg.cancel_scope.cancel()
        await bus.drain()

    assert EventKind.TURN_FINISHED not in [e.kind for e in events]
    assert [(m.tool_call_id, m.content) for m in outcome.session.messages[2:4]] == [
        ("t2", "the content"),
        ("t1", "(turn interrupted)"),
    ]


def test_presets_come_from_discovered_facade_plugins(monkeypatch):
    """The menu's preset catalogue is read off every discovered provider
    plugin's static declaration -- installed but unassembled providers
    included -- keeping only providers the front knows how to configure."""
    from coco.api.provider import ModelPreset

    class Chat(FacadePlugin):
        provides = ((Model, "openai"),)
        presets = (ModelPreset(model="a-model", note="one"), ModelPreset(model="b-model"))

    class Odd(FacadePlugin):
        provides = ((Model, "elsewhere"),)
        presets = (ModelPreset(model="x"),)

    class Plain(Plugin):
        provides = ()
        presets = (ModelPreset(model="y"),)

    found = {
        "chat": Discovered(key="chat", cls=Chat),
        "odd": Discovered(key="odd", cls=Odd),
        "plain": Discovered(key="plain", cls=Plain),
    }
    monkeypatch.setattr("coco.agent.tui.discovery.plugins", lambda: found)

    assert ChatUI._presets() == [("openai", "a-model", "one"), ("openai", "b-model", "")]


def test_a_broken_discovery_leaves_the_menu_without_presets(monkeypatch):
    """A provider package that fails to load empties the preset catalogue
    instead of killing the front; the session itself fails elsewhere."""
    def boom():
        raise DiscoveryError("broken provider package")

    monkeypatch.setattr("coco.agent.tui.discovery.plugins", boom)

    assert ChatUI._presets() == []
