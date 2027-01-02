"""The agent application: profile discovery, one turn, the chat facade.

These plugins are the first real extension of the core. Everything here runs
through the standard contracts -- provides/requires ordering, ownership, the
bus -- and the tests pin that the wiring holds end to end.
"""

import base64
import gc
import inspect
import json
from pathlib import Path
import tempfile
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType, SimpleNamespace
from typing import Any, ClassVar, cast

import anyio
import pluggy
import pytest
from msgspec.structs import replace
from coco.agent.bridge import Bridge
from coco.agent.capabilities import ApprovalSeat, DriverChannel, Loop, Toolset
from coco.agent.cli import register
from coco.agent.commands import BuiltinCommands
from coco.agent.loop import AgentLoop, CommandRule, _approval_preview, _turn_trace, _verifies
from coco.agent.provider import EchoModel
from coco.agent.state import read_selection, write_selection
from coco.agent.chatui import LineUI
from coco.agent.tui import ChatApp
from coco.api import BackgroundTasks, ReviewGuard, Sessions
from coco.auto_review import AutoReview
from coco.api.commands import CommandPlugin
from coco.api.context import Context
from coco.api.config import AppConfig
from coco.api.errors import (
    RATE_LIMITED,
    BusOverflow,
    ConfigError,
    DiscoveryError,
    ProviderError,
)
from coco.api.front import ApprovalReply
from coco.api.hooks import (
    PLUGGY_PROJECT,
    CommandRuleSpec,
    FinishSpec,
    HistorySpec,
    SessionSpec,
    SystemSpec,
    ToolReviewSpec,
    ToolVerdict,
    TurnSnapshot,
    TurnSpec,
    TurnVerdict,
    hookimpl,
)
from coco.api.models import Event, EventKind, ImagePart, Message, Provenance, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import (
    CachePolicy,
    Delta,
    DeltaCoalescer,
    DeltaKind,
    DeltaSink,
    FacadePlugin,
    Model,
    ModelSpec,
)
from coco.api.tools import Tool, ToolPlugin
from coco.core import registry
from coco.core.bus import EventBus
from coco.core.config import load
from coco.core.discovery import Discovered
from coco.core.plan import plan_for
from coco.core.resolve import solve
from coco.core.yaml import read_yaml, write_yaml
from coco.sessions import SessionStore
from coco.skill import Skills
from conftest import TEST_PROFILE, assembly, entry, plan_from, plan_of, real_ctx, set_up
from typer.testing import CliRunner

pytestmark = pytest.mark.anyio

runner = CliRunner()


def test_the_agent_profile_comes_from_the_entry_point_package(coco_home):
    """Bundled profile packages are discovered like plugins: the agent
    distribution's listing is visible without any user-level profile file.
    ``agent`` is the chat default and ships no model: every installed adapter
    is injected by the driver. ``echo`` keeps the reference model for
    development and tests."""
    files = registry.profile_files()

    assert "agent" in files
    assert registry.plugin_names("agent") == [
        "tools",
        "web-fetch",
        "agent-loop",
        "sessions",
        "compaction",
        "instruction",
        "skill",
        "browser",
        "auto-learning",
        "clock",
        "context",
        "auto-review",
        "agent-commands",
        "trace",
        "work-guard",
        "plan-loop",
    ]
    assert registry.plugin_names("echo") == [
        "tools",
        "agent-loop",
        "sessions",
        "compaction",
        "clock",
        "context",
        "auto-review",
        "agent-echo",
        "agent-commands",
        "trace",
    ]


def test_the_provider_profiles_keep_their_listing(coco_home):
    """Provider profiles still name tools, the loop and their adapter: a chat
    session may start from one, and provider injection skips the adapter the
    profile already lists."""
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


def test_the_provider_plans_keep_the_listing_order(coco_home):
    """The loop no longer requires ``Model``: nothing orders the provider
    before it, so the solved order is the profile's listing order."""
    for profile, provider in (
        ("openai", "openai"),
        ("openai-responses", "openai-responses"),
        ("anthropic", "anthropic"),
    ):
        plan = plan_for(load(), profile=profile)
        assert [e.key for e in plan.order] == [
            "tools",
            "agent-loop",
            provider,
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


def test_the_agent_profile_assembles_without_a_model(coco_home):
    """The loop no longer requires `Model`, so the chat default profile needs
    no provider: its solved plan is the listed plugins, and `Loop`, the session
    store and the review guard are what gets selected."""
    plan = plan_for(load(), profile="agent")

    assert [e.key for e in plan.order] == [
        "tools",
        "web-fetch",
        "agent-loop",
        "sessions",
        "compaction",
        "instruction",
        "skill",
        "browser",
        "auto-learning",
        "clock",
        "context",
        "auto-review",
        "agent-commands",
        "trace",
        "work-guard",
        "plan-loop",
    ]
    assert plan.selected == {
        Loop: "simple",
        Toolset: "simple",
        Sessions: "sessions",
        ReviewGuard: "auto-review",
        BackgroundTasks: "builtin",
    }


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
        "web-fetch",
        "agent-loop",
        "sessions",
        "compaction",
        "instruction",
        "skill",
        "browser",
        "auto-learning",
        "clock",
        "context",
        "auto-review",
        "agent-commands",
        "trace",
        "work-guard",
        "plan-loop",
        "chat:Extra",
    ]
    assert plan.order[-1].dist == "driver"


async def test_one_turn_calls_the_model_and_appends_the_reply(coco_home):
    """One turn: the reply lands in the session, the streamed text and the
    authoritative reply are delivered to a subscriber, and every event carries
    the same trace -- the turn is one chain."""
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
    plan = solve(list(found), found, AppConfig(), TEST_PROFILE)
    bus = EventBus()

    async with assembly(plan, bus=bus) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        session = Session(id="t")
        session.append(Message.human("hi"))
        await loop.run_turn(ctx, session, model=ctx.select(Model), spec=ModelSpec(id="echo"))
        await bus.drain()

    assert [m.role for m in session.messages] == ["user", "assistant"]
    assert session.messages[-1].content == "echo: hi"
    assert session.messages[-1].reasoning is None, "the echo adapter streams no thinking"
    assert [(e.kind, e.detail) for e in events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "echo"}),
        (EventKind.ASSISTANT_DELTA, {"text": "echo: hi"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "echo: hi", "model": "echo"}),
        (EventKind.TURN_FINISHED, {"reply": "echo: hi"}),
    ]
    assert len({e.trace_id for e in events}) == 1, "the turn is one causal chain"


def test_each_turn_gets_a_distinct_trace_identity():
    """Two sessions at the same turn count, and repeated runs of one session's
    turn label, never share a trace id: per-turn state keyed by it stays
    isolated."""
    first = _turn_trace(Session(id="session-a"), 1)
    other_session = _turn_trace(Session(id="session-b"), 1)
    repeated = _turn_trace(Session(id="session-a"), 1)

    assert first.stream == "agent.loop"
    assert len({first.trace_id, other_session.trace_id, repeated.trace_id}) == 3


async def test_a_usage_reporting_reply_rides_the_finished_detail():
    """A committed call's provider-reported accounting rides
    ASSISTANT_FINISHED as decimal strings; a call reporting no usage keeps the
    reply-only detail."""
    outcome = await scripted_turn(
        replace(Message.agent("done"), usage={"input_tokens": 12, "output_tokens": 34})
    )

    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert [e.detail for e in finishes] == [
        {"reply": "done", "model": "scripted", "input_tokens": 12, "output_tokens": 34}
    ]


def test_chat_replies_through_the_whole_stack(coco_home, monkeypatch):
    """`coco chat` assembles the default profile with the injected UI plugin
    and every installed model adapter, resolves a ``provider/model`` selection,
    drives one turn per line, and the reply is rendered by the UI's
    subscription off TURN_FINISHED; EOF closes the session cleanly. The
    session store is in the profile now, so the data home relocates with the
    config home: a test session never lands in a real ``~/.local/share``."""
    import typer

    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home))
    write_yaml(
        config_file(),
        {
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "echo-1", "params": {"max_tokens": 64}}},
                }
            }
        },
    )
    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, ["chat"], input="/model local/fast\nhi\n")

    assert result.exit_code == 0, result.output
    assert "model -> local/fast" in result.output
    assert "echo: hi" in result.output


def test_register_attaches_agent_and_chat():
    """The distribution contributes both entries: the terminal front and the
    print front."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)

    assert {command.name for command in chat_app.registered_commands} == {"agent", "chat"}


def test_agent_refuses_a_non_terminal_and_points_at_chat(coco_home):
    """`coco agent` opens the TUI only on a tty. Piped or captured input is an
    error naming the print entry, not a silent switch to line mode."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["agent"], input="hi\n")

    assert result.exit_code == 2
    assert "needs a terminal" in result.stderr
    assert "coco chat" in result.stderr


def test_agent_model_flag_reaches_the_launch(coco_home, monkeypatch):
    """`agent` accepts the same run-only selection as `chat`, so a TUI run
    picks its model from the flag rather than the remembered state."""
    import typer

    import coco.agent.cli as cli

    seen: dict = {}

    def fake_launch(profile, **kwargs):
        seen.update(profile=profile, **kwargs)

    monkeypatch.setattr(cli, "_launch", fake_launch)
    monkeypatch.setattr(
        cli, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True), stdout=SimpleNamespace(isatty=lambda: True))
    )
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["agent", "--model", "local/fast", "--new"])

    assert result.exit_code == 0, result.output
    assert seen["profile"] == "agent"
    assert seen["model"] == "local/fast"
    assert seen["new"] is True


def test_chat_model_flag_selects_for_this_run_without_remembering(coco_home, monkeypatch):
    """`--model` drives the run and leaves state.yaml untouched: the next entry
    keeps whatever was remembered. Only the reply reaches stdout."""
    import typer
    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--model", "local/fast"], input="hi\n")

    assert result.exit_code == 0, result.output
    assert result.stdout == "echo: hi\n", "stdout carries the reply alone"
    assert "model -> local/fast" in result.stderr
    assert not (coco_home / "state.yaml").exists(), "the flag is not remembered"


def test_chat_model_env_selects_for_this_run_without_remembering(coco_home, monkeypatch):
    """``COCO_MODEL`` is the flag's environment twin: the run uses it, state
    stays empty, and an explicit ``--model`` still wins over it."""
    import typer
    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    monkeypatch.setenv("COCO_MODEL", "local/fast")
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat"], input="hi\n")

    assert result.exit_code == 0, result.output
    assert result.stdout == "echo: hi\n"
    assert "model -> local/fast" in result.stderr
    assert not (coco_home / "state.yaml").exists(), "the variable is not remembered"

    monkeypatch.setenv("COCO_MODEL", "nope/nope")
    flag_wins = runner.invoke(chat_app, ["chat", "--model", "local/fast"], input="hi\n")
    assert flag_wins.exit_code == 0, flag_wins.output
    assert "echo: hi" in flag_wins.stdout


async def test_line_ui_default_mode_keeps_stdout_as_it_was(capsys):
    """``LineUI`` with the flag off is the historical print front: the reply
    streams to stdout and closes once at the finish, the turn end prints
    nothing, and the selection line reports on stderr."""
    ui = LineUI()
    ui.set_model("local/fast")
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_REASONING, detail={"text": "thinking hard"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "echo: hi"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "echo: hi"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))
    captured = capsys.readouterr()
    assert captured.out == "echo: hi\n"
    assert "model -> local/fast" in captured.err


async def test_line_ui_final_only_stdout_carries_the_replies_alone(capsys):
    """With ``final_only`` stdout holds exactly one block per turn -- the
    authoritative reply from ``TURN_FINISHED``; reasoning, deltas and the
    per-call finish never reach stdout, and diagnostics stay on stderr."""
    ui = LineUI(final_only=True)
    for reply in ("first", "second"):
        await ui._render(Event(kind=EventKind.TURN_STARTED))
        await ui._render(Event(kind=EventKind.ASSISTANT_REASONING, detail={"text": "thinking hard"}))
        await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "narration "}))
        await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "partial"}))
        await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": reply}))
        await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": reply}))
    captured = capsys.readouterr()
    assert captured.out == "first\nsecond\n"
    assert captured.err == ""


async def test_line_ui_final_only_empty_reply_prints_nothing(capsys):
    """An empty ``TURN_FINISHED`` reply -- a failed or cancelled turn -- prints
    nothing, even after deltas streamed."""
    ui = LineUI(final_only=True)
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "partial"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": ""}))
    assert capsys.readouterr().out == ""


async def test_line_ui_unparsed_tool_call_retry_keeps_rejected_text_off_stdout(capsys):
    """A discarded ``unparsed_tool_call`` attempt streams deltas, a correction
    and a retry, then the accepted call finishes: stdout carries only the
    accepted reply, never the rejected text glued ahead of it."""
    rejected = Streamed(
        Message.agent('Let me read the file: <tool_call>read_file</tool_call>'),
        body("Let me read the file: ", "<tool_call>read_file</tool_call>"),
    )
    outcome = await scripted_turn(rejected, Streamed(Message.agent("done"), body("done")))
    assert [e.detail for e in outcome.events if e.kind is EventKind.RETRY] == [
        {"reason": "unparsed_tool_call", "attempt": "1"}
    ]

    ui = LineUI()
    for event in outcome.events:
        await ui._render(event)
    captured = capsys.readouterr()
    assert captured.out == "done\n"
    assert "tool_call" not in captured.out


async def test_line_ui_finish_gate_rejection_keeps_rejected_text_off_stdout(capsys):
    """A reply the finish gate rejects is retried: stdout holds the accepted
    answer alone, with the rejected candidate absent."""
    FinishReview.corrections = ["quote the source"]
    FinishReview.seen = []
    outcome = await scripted_turn(
        Streamed(Message.agent("an answer"), body("an answer")),
        Streamed(Message.agent("an answer with a source"), body("an answer with a source")),
        finish_plugins=(FinishReview,),
        loop_config={"finish_retries": 2},
    )
    assert [e.detail for e in outcome.events if e.kind is EventKind.RETRY] == [
        {"reason": "finish_gate", "attempt": "1"}
    ]

    ui = LineUI()
    for event in outcome.events:
        await ui._render(event)
    captured = capsys.readouterr()
    assert captured.out == "an answer with a source\n"
    assert "an answer\n" not in captured.out


async def test_line_ui_prints_the_committed_reply_when_a_strict_correction_is_unusable(
    capsys,
):
    """A strict-final retry that streams text but comes back unusable leaves
    the verbose reply to commit; line mode prints that reply, never the
    discarded retry's streamed text."""
    outcome = await scripted_turn(
        Streamed(Message.agent("first\nsecond"), body("first\nsecond")),
        Streamed(
            Message.agent("garbage<tool_call>x</tool_call>"),
            body("garbage<tool_call>x</tool_call>"),
        ),
        loop_config={"strict_final_answer": True},
    )
    assert outcome.session.messages[-1].text == "first\nsecond", "the verbose reply commits"
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[-1].detail == {"reply": "first\nsecond", "model": "scripted"}
    assert [e.detail for e in outcome.events if e.kind is EventKind.RETRY] == [
        {"reason": "final_answer_multiline", "attempt": "1"}
    ]

    ui = LineUI()
    for event in outcome.events:
        await ui._render(event)
    captured = capsys.readouterr()
    assert captured.out == "first\nsecond\n"
    assert "tool_call" not in captured.out


async def test_line_ui_prints_the_committed_capilogue_reply_when_a_strict_correction_is_unusable(
    capsys,
):
    """The closing round's strict-final retry can also stream text and come
    back unusable while the original reply commits; line mode prints the
    committed reply, not the discarded retry."""
    closing = Message.agent("**80**\n\n- 72 caiman")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
        Message.agent("", tool_calls=(ToolCall(id="t3", name="read_thing"),)),
        Streamed(closing, body("**80**\n\n- 72 caiman")),
        Streamed(
            Message.agent("garbage<tool_call>x</tool_call>"),
            body("garbage<tool_call>x</tool_call>"),
        ),
        loop_config={"max_rounds": 2, "strict_final_answer": True},
    )
    assert outcome.session.messages[-1].text == "**80**\n\n- 72 caiman"
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[-1].detail == {"reply": "**80**\n\n- 72 caiman", "model": "scripted"}

    ui = LineUI()
    for event in outcome.events:
        await ui._render(event)
    captured = capsys.readouterr()
    assert captured.out.endswith("**80**\n\n- 72 caiman\n")
    assert "tool_call" not in captured.out


async def test_line_ui_renders_a_notice_on_stderr(capsys):
    """A ``NOTICE`` event -- the loop's automatic-fold notice -- reaches line
    mode's stderr and leaves stdout the reply alone, in both modes."""
    for final_only in (False, True):
        ui = LineUI(final_only=final_only)
        await ui._render(
            Event(
                kind=EventKind.NOTICE,
                detail={"text": "context compacted automatically (pressure): 3 -> 2 messages"},
            )
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "context compacted automatically (pressure): 3 -> 2 messages" in captured.err


def test_chat_final_only_flag_holds_stdout_to_the_replies(coco_home, monkeypatch):
    """`--final-only` keeps stdout to the authoritative per-turn replies over
    two streamed turns: nothing else reaches stdout, stderr keeps the status
    line."""
    import typer
    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--final-only"], input="/model local/fast\nhi\nagain\n")

    assert result.exit_code == 0, result.output
    assert result.stdout == "echo: hi\necho: again\n"
    assert "model -> local/fast" in result.stderr


def test_chat_model_flag_fails_before_any_turn(coco_home, monkeypatch):
    """A bad `--model` stops the command before assembly, naming the models
    that are configured."""
    import typer
    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--model", "nope/nope"], input="hi\n")

    assert result.exit_code == 2
    assert "unknown model" in result.stderr
    assert "echo: hi" not in result.stdout


def test_chat_ephemeral_touches_no_session_file(coco_home, monkeypatch):
    """`--ephemeral` keeps the conversation in memory: the turn runs, nothing
    is read or written, and the reply still reaches stdout."""
    import typer
    from coco.core.paths import config_file

    data = coco_home / "data"
    monkeypatch.setenv("COCO_DATA_HOME", str(data))
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(
        chat_app, ["chat", "--model", "local/fast", "--ephemeral"], input="hi\n"
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == "echo: hi\n"
    assert not list((data / "sessions" / "sessions").glob("*.jsonl")), "nothing was persisted"


def test_ephemeral_and_resume_are_mutually_exclusive(coco_home):
    """A run that touches no session cannot resume one."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--ephemeral", "--resume", "abc"], input="hi\n")

    assert result.exit_code == 2
    assert "cannot be combined" in result.stderr


def test_at_turn_without_fork_is_a_usage_error(coco_home):
    """``--at-turn`` only names a cut for ``--fork``; alone it is refused."""
    import typer

    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--at-turn", "1"], input="hi\n")

    assert result.exit_code == 2
    assert "--at-turn requires --fork" in result.stderr


def test_fork_without_a_stored_session_is_a_usage_error(coco_home, monkeypatch):
    """``--fork`` with nothing stored to fork from fails with a usage error."""
    import typer
    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--fork"], input="hi\n")

    assert result.exit_code == 2
    assert "--fork needs a stored session to fork from" in result.stderr


def test_chat_resumes_the_latest_session_across_invocations(coco_home, monkeypatch):
    """Continuity across processes is the store's: the second invocation
    resumes the latest and the transcript carries both turns."""
    import typer
    from coco.core.paths import config_file

    data = coco_home / "data"
    monkeypatch.setenv("COCO_DATA_HOME", str(data))
    write_yaml(config_file(), model_config(("local", "fast", "echo", "wire-fast")).plugin_config)
    chat_app = typer.Typer()
    register(chat_app)

    first = runner.invoke(chat_app, ["chat", "--model", "local/fast"], input="one\n")
    second = runner.invoke(chat_app, ["chat", "--model", "local/fast"], input="two\n")

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert "resumed" in second.stderr
    [session] = list((data / "sessions" / "sessions").glob("*.jsonl"))
    transcript = session.read_text()
    assert '"one"' in transcript
    assert '"two"' in transcript


def test_a_reload_failure_keeps_the_remembered_model_under_the_model_flag(coco_home, monkeypatch):
    """`--model` never owns the remembered selection: when /reload can no
    longer resolve it, the run drops its in-memory choice but leaves
    state.yaml exactly as the user had it."""
    import typer
    from coco.agent import cli as agent_cli
    from coco.core import config as core_config
    from coco.core.paths import config_file

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    write_yaml(coco_home / "state.yaml", {"chat": {"model": "local/slow"}})
    config = model_config(("local", "fast", "echo", "wire-fast"))
    write_yaml(config_file(), config.plugin_config)

    def reload_load(*args: Any, **kwargs: Any) -> AppConfig:
        """The /reload read sees an empty configuration."""
        return AppConfig()

    monkeypatch.setattr(core_config, "load", reload_load)
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["chat", "--model", "local/fast"], input="/reload\n")

    assert result.exit_code == 0, result.output
    assert "no longer configured" in result.stderr
    assert read_yaml(coco_home / "state.yaml")["chat"]["model"] == "local/slow"


def test_a_message_before_any_selection_is_reported_and_runs_no_turn(coco_home, monkeypatch):
    """No configuration default exists: with no remembered selection the drive
    reports how to select one and runs no turn -- an injected echo adapter
    included, because nothing names it. The store resumes nothing here: the
    relocated data home is empty, so the session starts fresh."""
    import typer

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home))
    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, ["chat"], input="hi\n")

    assert result.exit_code == 0, result.output
    assert "no model selected — run /model <provider>/<model>" in result.output
    assert "echo: hi" not in result.output


def test_a_bare_model_command_prints_the_usage_line(coco_home, monkeypatch):
    """`/model` with no argument selects nothing and prints the usage line."""
    import typer

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home))
    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, ["chat"], input="/model\n")

    assert result.exit_code == 0, result.output
    assert "usage: /model <provider>/<model>" in result.output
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


async def test_tool_arguments_reach_the_front_whole_below_the_clip():
    """TOOL_STARTED keeps arguments whole to ``_ARGS_CLIP``: a front parses
    the event's JSON back into the call it names, so the clip sits wide
    enough that only a multi-KB payload misses it."""
    arguments = json.dumps({"note": "x" * 1500})
    scripted = Message.agent(
        "", tool_calls=(ToolCall(id="t1", name="read_thing", arguments=arguments),)
    )
    outcome = await scripted_turn(scripted, Message.agent("done"))

    [started] = [e for e in outcome.events if e.kind is EventKind.TOOL_STARTED]
    assert started.detail is not None
    assert started.detail["args"] == arguments


async def test_tool_arguments_clip_at_two_thousand_with_the_usual_marker():
    """Past ``_ARGS_CLIP`` the arguments clip head-only with the loop's usual
    marker: the front parses nothing and falls back to the bare tool name."""
    arguments = json.dumps({"note": "x" * 2500})
    scripted = Message.agent(
        "", tool_calls=(ToolCall(id="t1", name="read_thing", arguments=arguments),)
    )
    outcome = await scripted_turn(scripted, Message.agent("done"))

    [started] = [e for e in outcome.events if e.kind is EventKind.TOOL_STARTED]
    assert started.detail is not None
    assert started.detail["args"] == arguments[:2000] + "…(clipped)"


def test_chat_exits_cleanly_on_both_quit_spellings(coco_home, monkeypatch):
    """``quit`` and ``/quit`` both end the session: the drive breaks out of the
    read loop and the session tears down with exit 0."""
    import typer

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home))
    chat_app = typer.Typer()
    register(chat_app)
    for farewell in ("/quit\n", "quit\n"):
        result = runner.invoke(chat_app, ["chat"], input=farewell)

        assert result.exit_code == 0, result.output


async def test_chat_runs_one_session_with_every_model_adapter_injected(coco_home, monkeypatch):
    """`_run` loads the config once, injects the UI plugin and every installed
    model adapter the profile does not already list, and runs a single
    session: a model switch never restarts the assembly."""
    from coco.agent import cli as agent_cli

    class Adapter(Plugin):
        provides = ((Model, "adapter"),)

    class Shadowed(Plugin):
        provides = ((Model, "shadowed"),)

    class Unrelated(Plugin):
        provides = ()

    installed = {
        "adapter": entry("adapter", Adapter),
        "shadowed": entry("shadowed", Shadowed),
        "unrelated": entry("unrelated", Unrelated),
    }
    sessions: list[dict[str, Any]] = []

    async def fake_run_session(config, *, profile=None, drive=None, extra=None, switch_profiles=True):
        sessions.append(
            {"profile": profile, "drive": drive, "extra": dict(extra or {}), "switch_profiles": switch_profiles}
        )

    monkeypatch.setattr(agent_cli.discovery, "plugins", lambda: installed)
    monkeypatch.setattr(agent_cli.registry, "plugin_names", lambda name, found=None: ["shadowed"])
    monkeypatch.setattr(agent_cli, "run_session", fake_run_session)

    await agent_cli._run("agent")

    assert len(sessions) == 1, "the session runs once; a switch never restarts it"
    session = sessions[0]
    assert session["profile"] == "agent"
    assert session["drive"] is not None
    assert session["switch_profiles"] is False, "the terminal CLI keeps the restart path"
    assert {"adapter", "ui:ChatUI"} <= set(session["extra"])
    assert "shadowed" not in session["extra"], "the profile's own adapter is not re-added"
    assert "unrelated" not in session["extra"], "only Model adapters are injected"


async def test_the_agent_injects_only_the_front_not_a_panel_plugin(coco_home, monkeypatch):
    """``_run`` injects the discovered Model adapters and the front plugin;
    views are projected from resource definitions, so no panel plugin joins
    the plan."""
    from coco.agent import cli as agent_cli

    class Adapter(Plugin):
        provides = ((Model, "adapter"),)

    installed = {"adapter": entry("adapter", Adapter)}
    sessions: list[dict[str, Any]] = []

    async def fake_run_session(config, *, profile=None, drive=None, extra=None, switch_profiles=True):
        sessions.append({"extra": dict(extra or {})})

    monkeypatch.setattr(agent_cli.discovery, "plugins", lambda: installed)
    monkeypatch.setattr(agent_cli.registry, "plugin_names", lambda name, found=None: [])
    monkeypatch.setattr(agent_cli, "run_session", fake_run_session)

    await agent_cli._run("agent")
    assert list(sessions[0]["extra"]) == ["adapter", "ui:ChatUI"]
    await agent_cli._run("agent", ui=agent_cli.LineUI)
    assert list(sessions[1]["extra"]) == ["adapter", "ui:LineUI"]


def test_provider_injection_falls_back_to_the_config_default_profile(coco_home, monkeypatch):
    """No ``-p`` flag: the profile is ``config.core.profile``, and the
    injection rule is the same."""
    from coco.agent import cli as agent_cli

    asked: list[str] = []

    def names(name, found=None):
        asked.append(name)
        return []

    monkeypatch.setattr(agent_cli.discovery, "plugins", dict)
    monkeypatch.setattr(agent_cli.registry, "plugin_names", names)

    assert agent_cli._provider_plugins(AppConfig(), None) == {}
    assert asked == ["default"]


def test_chat_tools_lists_the_builtins(coco_home, monkeypatch):
    """``/tools`` reports the aggregated toolset through the built-in commands
    plugin -- the agent profile includes the tools dist, so every built-in name
    shows, read-only ones marked."""
    import typer

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home))
    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, ["chat"], input="/tools\n")

    assert result.exit_code == 0, result.output
    for name in ("read_file", "write_file", "edit_file", "run_command", "glob", "grep"):
        assert name in result.output
    assert "read_file  ro" in result.output
    assert "write_file  ro" not in result.output, "write_file mutates: unmarked"


def test_chat_unknown_command_names_the_available_commands(coco_home, monkeypatch):
    """The drive's unknown-command line lists the dispatchable set: the drive
    built-ins plus every plugin command (``tools`` and ``config`` are plugin
    commands)."""
    import typer

    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home))
    chat_app = typer.Typer()
    register(chat_app)
    result = runner.invoke(chat_app, ["chat"], input="/nope\n")

    assert result.exit_code == 0, result.output
    assert (
        "unknown command /nope; commands: compact, config, effort, fork, model, new, quit, "
        "reload, sessions, skill, skills, tools" in result.output
    )


def test_the_loop_observes_a_call_command_for_the_guard():
    """The turn-guard observation carries a run_command call's command, which
    is what the verification-loop rule reads; other calls carry nothing."""
    loop = AgentLoop()
    call = ToolCall(id="c1", name="run_command", arguments='{"command": "pytest -q"}')
    observed = loop._observe([(call, "exit 0 (in /tmp/work)")], {}, set(), {})

    assert observed[0].command == "pytest -q"
    assert observed[0].no_info is True

    read = ToolCall(id="c2", name="read_file", arguments='{"path": "index.html"}')
    assert loop._observe([(read, "hello")], {}, set(), {})[0].command == ""


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("pytest -q", True),
        ("uv run pytest -q", True),
        ("env PYTHONPATH=. pytest -q", True),
        ("sudo pytest -q", True),
        ("cd packages && pytest -q", True),
        ("python3 -m pytest -q", True),
        ("ruff check packages tests", True),
        ("node --check index.html", True),
        ("python3 -c \"open('out1.txt','w').write('data')\"", False),
        ("sed -i 's/a/b/' pytest.ini", False),
        ("cat mypy.ini", False),
        ("git commit -m 'fix pytest config'", False),
        ("echo 'ruff check passed' > status.txt", False),
        ("wc -c data.bin", False),
        ("file logo.svg", False),
        ("test -f index.html && echo present", False),
    ],
)
def test_verifies_reads_the_program_position(command: str, expected: bool):
    """Producing commands named like checks stay out of the verification
    streak; genuine checks and their wrappers still count."""
    assert _verifies(command) is expected


async def test_the_snapshot_tracks_the_verification_streak_per_turn():
    """Consecutive check-only rounds advance the snapshot's verification
    streak, and a producing round breaks it."""

    def run(n: int, command: str) -> Message:
        return Message.agent(
            "",
            tool_calls=(
                ToolCall(
                    id=f"t{n}",
                    name="run_command",
                    arguments=json.dumps({"command": command}),
                ),
            ),
        )

    outcome = await scripted_turn(
        run(1, "pytest -q"),
        run(2, "ruff check ."),
        run(3, "python -m pytest"),
        run(4, "cat notes.txt"),
        run(5, "pytest -q"),
        Message.agent("done"),
        guard=RecordingGuard,
        tool_plugin=CommandTools,
    )

    assert outcome.failure is None
    assert [snap.verification_streak for snap in RecordingGuard.snapshots] == [
        1,
        2,
        3,
        0,
        1,
    ]


async def test_the_effort_command_passes_a_provider_defined_level_through(coco_home):
    """The command writes any provider-defined level into the model's params,
    reports it, and clears it with ``-``; no fixed vocabulary is enforced."""
    from coco.agent.commands import EffortCommand
    from coco.core.paths import config_file

    write_yaml(
        config_file(),
        {"provider": {"glm": {"type": "openai", "model": {"fast": {"id": "x"}}}}},
    )
    write_selection("glm/fast")
    command = EffortCommand()
    ctx = cast(Context, None)

    set_result = await command.run(ctx, "turbo")
    assert set_result is not None
    assert "glm/fast" in set_result and "turbo" in set_result
    raw = read_yaml(config_file(), what="configuration")
    assert raw["provider"]["glm"]["model"]["fast"]["params"]["reasoning_effort"] == "turbo"

    reported = await command.run(ctx, "")
    assert reported is not None and "turbo" in reported
    inspected = await command.run(ctx, "glm/fast")
    assert inspected is not None and "turbo" in inspected

    cleared = await command.run(ctx, "-")
    assert cleared is not None and "unset" in cleared
    raw = read_yaml(config_file(), what="configuration")
    assert "params" not in raw["provider"]["glm"]["model"]["fast"]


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


class RecordingChannel(Plugin, DriverChannel):
    """Provides ``DriverChannel``: replays scripted lines and records what the
    drive reports, so the dispatch is observable without a front; history
    replays are recorded too."""

    provides = ((DriverChannel, "recording"),)
    lines: ClassVar[list[str]] = []
    reports: ClassVar[list[str]] = []
    models: ClassVar[list[str | None]] = []
    reviews: ClassVar[list[bool]] = []
    refreshes: ClassVar[int] = 0
    history: ClassVar[list[list[Message]]] = []

    async def setup(self, ctx):
        ctx.provide(DriverChannel, "recording", self)

    async def receive(self):
        return self.lines.pop(0) if self.lines else None

    def request_cancel(self): ...

    async def wait_cancel(self): ...

    def report(self, text):
        RecordingChannel.reports.append(text)

    def set_model(self, selection):
        RecordingChannel.models.append(selection)

    def set_review(self, enabled):
        RecordingChannel.reviews.append(enabled)

    def refresh_models(self):
        RecordingChannel.refreshes += 1

    def load_history(self, messages):
        RecordingChannel.history.append(list(messages))


class ListingChannel(RecordingChannel):
    """Provides ``DriverChannel``: a front shaped like the line front, so the
    drive's numbered session list is what the user gets."""

    provides = ((DriverChannel, "listing"),)

    async def setup(self, ctx):
        ctx.provide(DriverChannel, "listing", self)


class QuietLoop(Plugin, Loop):
    """Provides ``Loop``: the drive selects it, but the scripted lines never
    open a turn."""

    provides = ((Loop, "quiet"),)

    async def setup(self, ctx):
        ctx.provide(Loop, "quiet", self)

    async def run_turn(self, ctx, session, *, model, spec): ...


async def test_a_plugin_command_runs_and_its_return_value_is_reported(coco_home):
    """The drive aggregates the commands hook, dispatches a contributed name,
    and reports the returned line; an unknown name lists the whole set."""
    from coco.agent.cli import _drive

    RecordingChannel.lines = ["/greet there", "/nope"]
    RecordingChannel.reports = []
    RecordingChannel.models = []
    RecordingChannel.refreshes = 0
    found = {
        "greet": entry("greet", GreetCommands),
        "console": entry("console", RecordingChannel),
        "quiet-loop": entry("quiet-loop", QuietLoop),
    }
    plan = solve(list(found), found, AppConfig(), TEST_PROFILE)

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        await _drive(ctx)

    assert RecordingChannel.reports == [
        "hello there",
        "unknown command /nope; commands: compact, fork, greet, model, new, quit, reload, sessions",
    ]


async def test_config_renders_the_merged_snapshot(coco_home):
    """``/config`` prints the effective snapshot: the profile, the capability
    map and every plugin section, nested values indented verbatim."""
    from coco.agent.commands import ConfigCommand
    from coco.core.context import RealContext
    from coco.core.resolve import Plan

    write_yaml(
        coco_home / "config.yaml",
        {
            "core": {"profile": "agent"},
            "select": {"DriverChannel": "ui"},
            "auto-review": {"enabled": False, "instructions": "never allow /etc"},
            "compaction": {"keep_turns": 2},
        },
    )
    config = load()
    ctx = RealContext(
        plan=Plan(
            order=(),
            selected={},
            profile=config.core.profile,
            plugin_config=config.plugin_config,
        ),
        config=config,
    )

    rendered = await ConfigCommand().run(ctx, "")

    assert rendered == (
        "core:\n"
        "  profile: agent\n"
        "select:\n"
        "  DriverChannel: ui\n"
        "auto-review:\n"
        "  enabled: false\n"
        "  instructions: never allow /etc\n"
        "compaction:\n"
        "  keep_turns: 2"
    )


async def test_config_omits_empty_sections(coco_home):
    """A snapshot with no selections and no plugin sections is just the
    profile; the empty sections are not printed."""
    from coco.agent.commands import ConfigCommand

    rendered = await ConfigCommand().run(real_ctx(), "")

    assert rendered == "core:\n  profile: default"


async def test_the_drive_reports_review_enabled(coco_home, monkeypatch):
    """The drive probes the guard after assembly and tells the front review is
    in effect before the first line is read."""
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(
        [],
        config=config,
        monkeypatch=monkeypatch,
        extra={"auto-review": entry("auto-review", AutoReview)},
    )

    assert RecordingChannel.reviews == [True]


async def test_the_drive_reports_review_disabled(coco_home, monkeypatch):
    """A reviewer configured off still provides the guard: the front hears
    false, and the hook would decline every call."""
    config = model_config(("local", "fast", "echo", "wire-fast"))
    off = AppConfig(
        plugin_config={**config.plugin_config, "auto-review": {"enabled": False}}
    )

    await run_drive(
        [],
        config=off,
        monkeypatch=monkeypatch,
        extra={"auto-review": entry("auto-review", AutoReview)},
    )

    assert RecordingChannel.reviews == [False]


async def test_the_drive_reports_review_off_without_a_reviewer(coco_home, monkeypatch):
    """No reviewer in the assembly: the guard is absent and the front hears
    false."""
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive([], config=config, monkeypatch=monkeypatch)

    assert RecordingChannel.reviews == [False]


class RecordingLoop(Plugin, Loop):
    """Provides ``Loop``: records each turn's session identity, size and spec,
    so the drive's gating and the session's persistence are observable
    without a model backend."""

    provides = ((Loop, "recording"),)

    turns: ClassVar[list[tuple[int, int, str]]] = []
    messages: ClassVar[list[list[Message]]] = []

    async def setup(self, ctx):
        ctx.provide(Loop, "recording", self)

    async def run_turn(self, ctx, session, *, model, spec):
        RecordingLoop.turns.append((id(session), len(session.messages), spec.id))
        RecordingLoop.messages.append(list(session.messages))


class PromptLoop(Plugin, Loop):
    """Provides ``Loop``: records each turn's session id and joined
    ``system_context`` fragment, so a queued skill body's session scope is
    observable across a drive session switch."""

    provides = ((Loop, "prompt"),)

    fragments: ClassVar[list[tuple[str, str | None]]] = []

    async def setup(self, ctx):
        ctx.provide(Loop, "prompt", self)

    async def run_turn(self, ctx, session, *, model, spec):
        caller = getattr(ctx.hook, "system_context", None)
        prompt: str | None = None
        if caller is not None:
            parts = [
                fragment
                for fragment in caller(root=ctx.root, session=session, spec=spec)
                if fragment
            ]
            prompt = "\n\n".join(parts) if parts else None
        PromptLoop.fragments.append((session.id, prompt))


def model_config(*models: tuple[str, str, str, str]) -> AppConfig:
    """An app config whose ``provider`` namespace names models:
    ``(provider, model, type, wire id)``."""
    providers: dict[str, dict[str, Any]] = {}
    for provider, name, type_, wire in models:
        section = providers.setdefault(provider, {"type": type_, "model": {}})
        section["model"][name] = {"id": wire, "params": {"max_tokens": 512}}
    return AppConfig(plugin_config={"provider": providers})


def remember(coco_home, selection: str) -> None:
    """Write the chat state file the drive reads on startup."""
    write_yaml(coco_home / "state.yaml", {"chat": {"model": selection}})


def test_state_writing_preserves_unrelated_sections(coco_home):
    """state.yaml is shared with future front state: a write keeps what it does
    not own."""
    write_yaml(coco_home / "state.yaml", {"other": {"x": 1}, "chat": {"model": "local/fast"}})
    write_selection("local/slow")
    raw = read_yaml(coco_home / "state.yaml")
    assert raw["other"]["x"] == 1
    assert raw["chat"]["model"] == "local/slow"


async def run_drive(
    lines: list[str],
    *,
    config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    more_configs: Sequence[AppConfig | Exception] = (),
    new: bool = False,
    resume: str | None = None,
    resume_latest: bool = True,
    fork: bool = False,
    at_turn: int | None = None,
    store: bool = False,
    loop_plugin: type[Plugin] = RecordingLoop,
    extra: Mapping[str, Discovered] | None = None,
    console: type[Plugin] = RecordingChannel,
) -> None:
    """One drive over a recording console and an echo adapter.

    ``config`` is the assembly's configuration; ``more_configs`` scripts what
    subsequent configuration reloads read, in order (the drive reloads on
    ``/model`` and ``/reload``), and an exception entry is raised. ``new``
    and ``resume`` are the CLI flags the drive receives, ``store`` joins the
    real ``SessionStore`` -- its directory relocated by the caller through
    ``COCO_DATA_HOME`` -- ``loop_plugin`` swaps the loop for one that fails,
    exercising the turn's interrupt path, ``extra`` joins further plugins
    (a fake ``session_context`` implementation, for the ``/compact`` tests),
    and ``console`` swaps the recording console for a front shaped otherwise
    (``ListingChannel``, the line front).
    """
    from coco.agent import cli as agent_cli
    from coco.core import config as core_config

    answers = iter(more_configs)

    def scripted_load(*args: Any, **kwargs: Any) -> AppConfig:
        step = next(answers, config)
        if isinstance(step, Exception):
            raise step
        return step

    RecordingChannel.lines = lines
    RecordingChannel.reports = []
    RecordingChannel.models = []
    RecordingChannel.reviews = []
    RecordingChannel.refreshes = 0
    RecordingChannel.history = []
    RecordingLoop.turns = []
    RecordingLoop.messages = []
    monkeypatch.setattr(core_config, "load", scripted_load)
    monkeypatch.setattr(agent_cli, "load", scripted_load)
    found = {
        "console": entry("console", console),
        "recording-loop": entry("recording-loop", loop_plugin),
        "echo": entry("echo", EchoModel),
    }
    if store:
        found["sessions"] = entry("sessions", SessionStore)
    found.update(extra or {})
    plan = solve(list(found), found, config, TEST_PROFILE)

    async with assembly(plan, config=config) as (ctx, asm):
        await asm.setup_all()
        await agent_cli._drive(
            ctx,
            new=new,
            resume=resume,
            resume_latest=resume_latest,
            fork=fork,
            at_turn=at_turn,
        )


class TerminalChannel(RecordingChannel):
    """A front shaped like ``coco agent``: it has a terminal surface."""

    provides = ((DriverChannel, "terminal"),)
    interactive = True

    async def setup(self, ctx):
        ctx.provide(DriverChannel, "terminal", self)


class LineChannel(RecordingChannel):
    """A front shaped like ``coco chat``: no terminal surface."""

    provides = ((DriverChannel, "line"),)
    interactive = False

    async def setup(self, ctx):
        ctx.provide(DriverChannel, "line", self)


class QuotaLoop(RecordingLoop):
    """A loop whose one model call hits an exhausted quota."""

    provides = ((Loop, "quota"),)

    async def setup(self, ctx):
        ctx.provide(Loop, "quota", self)

    async def run_turn(self, ctx, session, *, model, spec):
        raise ProviderError("openai: 429 quota", status=429, reason=RATE_LIMITED)


async def test_a_quota_failure_keeps_the_terminal_front_open(coco_home, monkeypatch):
    """The 429 is reported as a notice; drive and TUI stay alive so the user
    can top the quota up and retry without losing the session."""
    remember(coco_home, "local/fast")
    await run_drive(
        ["hi"],
        config=model_config(("local", "fast", "echo", "wire-fast")),
        monkeypatch=monkeypatch,
        loop_plugin=QuotaLoop,
        console=TerminalChannel,
    )

    assert RecordingChannel.reports == ["(openai: 429 quota)"]


async def test_a_quota_failure_still_exits_line_mode(coco_home, monkeypatch):
    """Line mode keeps its script-facing contract: a quota failure reaches the
    process exit instead of driving the next line."""
    remember(coco_home, "local/fast")
    with pytest.raises(BaseExceptionGroup):
        await run_drive(
            ["hi"],
            config=model_config(("local", "fast", "echo", "wire-fast")),
            monkeypatch=monkeypatch,
            loop_plugin=QuotaLoop,
            console=LineChannel,
        )


async def test_a_message_with_no_model_selected_is_reported_and_runs_no_turn(coco_home, monkeypatch):
    """The report is the drive's; nothing is appended to the session and no
    turn opens -- a provider is never called without a selection."""
    await run_drive(
        ["hi"], config=model_config(("local", "fast", "echo", "wire-fast")), monkeypatch=monkeypatch
    )

    assert RecordingChannel.reports == [
        "no model selected — run /model <provider>/<model>"
    ]
    assert RecordingLoop.turns == [], "no session message was appended, no turn ran"


async def test_the_remembered_selection_is_restored_and_used(coco_home, monkeypatch):
    """The state file is the session's starting selection: it is validated
    against the catalogue and reported to the front before any line is read."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch)

    assert RecordingChannel.models == ["local/fast"]
    [(_, messages, wire)] = RecordingLoop.turns
    assert (messages, wire) == (1, "wire-fast")


async def test_a_text_only_turn_keeps_the_bare_string_content(coco_home, monkeypatch):
    """No attachment syntax: the message keeps the plain-string shape every
    old transcript and provider adapter expects."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch)

    [messages] = RecordingLoop.messages
    [user] = messages
    assert user.content == "hi"
    assert user.images == ()
    assert RecordingChannel.reports == []


#: Magic bytes only: attachment loading sniffs the header, so a header is a PNG.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


async def test_an_at_path_attachment_reaches_the_loop(coco_home, monkeypatch, tmp_path):
    """``@path`` is an explicit attachment request: the line keeps its text and
    the turn sees one human message carrying the image part."""
    remember(coco_home, "local/fast")
    image = tmp_path / "shot.png"
    image.write_bytes(PNG_BYTES)
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive([f"look @{image}"], config=config, monkeypatch=monkeypatch)

    [messages] = RecordingLoop.messages
    [user] = messages
    assert user.text == f"look @{image}"
    [part] = user.images
    assert isinstance(part, ImagePart)
    assert (part.media_type, part.name) == ("image/png", "shot.png")
    assert base64.b64decode(part.data) == PNG_BYTES
    assert RecordingChannel.reports == []


async def test_a_missing_or_invalid_attachment_is_reported_and_runs_no_turn(
    coco_home, monkeypatch, tmp_path
):
    """An explicit ``@path`` that names nothing, or a file that is not an
    image, is a report: no message is appended and no provider is called."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    missing = tmp_path / "ghost.png"
    bogus = tmp_path / "notes.png"
    bogus.write_text("this is not an image")

    await run_drive([f"look @{missing}"], config=config, monkeypatch=monkeypatch)
    assert RecordingChannel.reports == [f"(no such file: {missing})"]
    assert RecordingLoop.turns == []

    await run_drive([f"look @{bogus}"], config=config, monkeypatch=monkeypatch)
    [report] = RecordingChannel.reports
    assert "not a supported image" in report
    assert RecordingLoop.turns == []


def test_a_slash_command_line_is_not_parsed_as_an_image_path():
    """A line whose first non-space character is ``/`` is a command, so the
    ``a/b`` in ``/model a/b`` never becomes an attachment."""
    from coco.agent import attachments

    line = " /model a/b"
    assert attachments.parse(line) == (line, ())


def test_attachment_parsing_handles_quotes_caps_and_oversized_bare_paths(tmp_path):
    """Quoted paths attach; a bare path that is an image but over the cap stays
    prose, while an explicit ``@`` request reports the real error; the count
    cap reports itself only after each explicit path resolved."""
    from coco.agent import attachments

    spaced = tmp_path / "a shot.png"
    spaced.write_bytes(PNG_BYTES)
    text, images = attachments.parse(f'look @"{spaced}"')
    assert [image.name for image in images] == ["a shot.png"]
    assert f'@"{spaced}"' in text

    big = tmp_path / "big.png"
    big.write_bytes(PNG_BYTES + b"\x00" * (5 * 1024 * 1024))
    assert attachments.parse(f"see {big}")[1] == ()
    with pytest.raises(attachments.AttachmentError, match="5 MiB"):
        attachments.parse(f"see @{big}")

    many = []
    for index in range(9):
        path = tmp_path / f"img-{index}.png"
        path.write_bytes(PNG_BYTES)
        many.append(path)
    with pytest.raises(attachments.AttachmentError, match="too many"):
        attachments.parse(" ".join(f"@{path}" for path in many))
    # The ninth explicit path reports its own failure before the count cap:
    # the read comes first, so a typo is not disguised as "too many".
    with pytest.raises(attachments.AttachmentError, match="no such file"):
        attachments.parse(
            " ".join([f"@{path}" for path in many[:8]] + [f"@{tmp_path / 'gone.png'}"])
        )


def test_materialize_is_content_addressed_and_refuses_a_planted_symlink(tmp_path, monkeypatch):
    """The paste file is named by content and reused; a symlink planted at
    that name is refused, so it cannot redirect what the turn sends."""
    from coco.agent import attachments

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    image = ImagePart(
        media_type="image/png",
        data=base64.b64encode(PNG_BYTES).decode(),
        name="clip.png",
    )
    first = attachments.materialize(image)
    second = attachments.materialize(image)
    assert first == second
    assert first.read_bytes() == PNG_BYTES

    outside = tmp_path / "outside.png"
    outside.write_bytes(b"not the paste")
    first.unlink()
    try:
        first.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unusable here: {exc}")
    with pytest.raises(attachments.AttachmentError, match="refusing"):
        attachments.materialize(image)


async def test_a_model_without_vision_capability_gets_a_notice(coco_home, monkeypatch, tmp_path):
    """A declared capability list without ``vision`` earns one non-blocking
    notice; a model that declares vision sends silently."""
    remember(coco_home, "local/fast")
    image = tmp_path / "shot.png"
    image.write_bytes(PNG_BYTES)
    without = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"capabilities": ["text"]}}},
                }
            }
        }
    )
    with_vision = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"capabilities": ["vision"]}}},
                }
            }
        }
    )

    await run_drive([f"look @{image}"], config=without, monkeypatch=monkeypatch)
    assert RecordingChannel.reports == [
        "(model local/fast does not declare vision support; sending image anyway)"
    ]
    assert len(RecordingLoop.turns) == 1

    await run_drive([f"look @{image}"], config=with_vision, monkeypatch=monkeypatch)
    assert RecordingChannel.reports == []
    assert len(RecordingLoop.turns) == 1


async def test_an_unknown_remembered_selection_is_cleared(coco_home, monkeypatch):
    """A remembered model that no longer resolves is dropped from state and
    runs nothing; the front reports it at setup, so the drive stays silent."""
    remember(coco_home, "ghost/x")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive([], config=config, monkeypatch=monkeypatch)

    assert RecordingChannel.reports == []
    assert RecordingChannel.models == []
    assert read_selection() is None


async def test_a_broken_catalogue_keeps_the_remembered_selection(coco_home, monkeypatch):
    """An unreadable catalogue is not a stale selection: the drive leaves the
    remembered value in state so fixing the configuration can bring it back."""
    remember(coco_home, "local/fast")
    broken = AppConfig(plugin_config={"provider": {"local": {"type": "echo", "oops": True}}})

    await run_drive([], config=broken, monkeypatch=monkeypatch)

    assert RecordingChannel.reports == []
    assert RecordingChannel.models == []
    assert read_selection() == "local/fast"


async def test_reload_reports_a_broken_catalogue_and_keeps_the_selection(coco_home, monkeypatch):
    """A reload whose catalogue no longer parses reports the parse error and
    keeps both the selection and its remembered value."""
    remember(coco_home, "local/fast")
    before = model_config(("local", "fast", "echo", "wire-fast"))
    broken = AppConfig(plugin_config={"provider": {"local": {"type": "echo", "oops": True}}})

    await run_drive(["/reload"], config=before, more_configs=[broken], monkeypatch=monkeypatch)

    assert len(RecordingChannel.reports) == 1
    assert "cannot read the model catalogue" in RecordingChannel.reports[0]
    assert read_selection() == "local/fast"
    assert RecordingChannel.models == ["local/fast"]
    assert RecordingChannel.refreshes >= 1


async def test_model_switches_without_ending_the_session(coco_home, monkeypatch):
    """A ``/model`` switch resolves another provider/model from the catalogue
    and carries on in the same session; the new selection is remembered."""
    remember(coco_home, "local/fast")
    config = model_config(
        ("local", "fast", "echo", "wire-fast"),
        ("local", "slow", "echo", "wire-slow"),
    )

    await run_drive(
        ["/model local/slow", "one", "two"],
        config=config,
        more_configs=[config],  # the switch re-reads the configuration
        monkeypatch=monkeypatch,
    )

    assert RecordingChannel.models == ["local/fast", "local/slow"]
    assert RecordingChannel.refreshes >= 1
    [(session, first, wire_first), (same_session, second, wire_second)] = RecordingLoop.turns
    assert session == same_session, "a switch never replaces the session"
    assert (first, wire_first) == (1, "wire-slow")
    assert (second, wire_second) == (2, "wire-slow")
    assert read_selection() == "local/slow"


async def test_an_invalid_model_switch_keeps_the_old_selection(coco_home, monkeypatch):
    """A ``/model`` naming an unknown provider/model is reported; the old
    selection and its remembered value survive."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(
        ["/model ghost/x", "hi"],
        config=config,
        more_configs=[config],  # the switch re-reads the configuration
        monkeypatch=monkeypatch,
    )

    assert len(RecordingChannel.reports) == 1
    assert "unknown model 'ghost/x'" in RecordingChannel.reports[0]
    assert RecordingChannel.models == ["local/fast"]
    assert [wire for _, _, wire in RecordingLoop.turns] == ["wire-fast"]
    assert read_selection() == "local/fast"


async def test_a_model_type_that_is_not_installed_is_reported(coco_home, monkeypatch):
    """The catalogue can name a provider type no installed adapter provides:
    the drive says so and runs no turn rather than failing the session."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "nowhere", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch)

    assert RecordingChannel.reports == ["provider type 'nowhere' is not installed"]
    assert RecordingChannel.models == ["local/fast"]
    assert RecordingLoop.turns == []


async def test_a_bare_model_line_prints_usage_and_selects_nothing(coco_home, monkeypatch):
    await run_drive(
        ["/model"], config=model_config(("local", "fast", "echo", "wire-fast")), monkeypatch=monkeypatch
    )

    assert RecordingChannel.reports == ["usage: /model <provider>/<model>"]
    assert RecordingChannel.models == []
    assert RecordingLoop.turns == []


async def test_reload_reresolves_the_current_selection(coco_home, monkeypatch):
    """``/reload`` re-reads the configuration and keeps a selection that still
    resolves -- the next turn uses the refreshed wire id."""
    remember(coco_home, "local/fast")
    before = model_config(("local", "fast", "echo", "wire-fast"))
    after = model_config(("local", "fast", "echo", "wire-new"))

    await run_drive(["/reload", "hi"], config=before, more_configs=[after], monkeypatch=monkeypatch)

    assert RecordingChannel.reports == ["reloaded; model local/fast is configured"]
    assert [wire for _, _, wire in RecordingLoop.turns] == ["wire-new"]
    assert read_selection() == "local/fast"


async def test_reload_drops_a_selection_that_no_longer_resolves(coco_home, monkeypatch):
    """A reload that removes the selected model clears selection and state and
    says how to choose another."""
    remember(coco_home, "local/fast")
    before = model_config(("local", "fast", "echo", "wire-fast"))
    after = model_config(("other", "big", "echo", "wire-big"))

    await run_drive(["/reload"], config=before, more_configs=[after], monkeypatch=monkeypatch)

    assert RecordingChannel.reports == [
        "model 'local/fast' is no longer configured; run /model <provider>/<model>"
    ]
    assert RecordingChannel.models == ["local/fast", None]
    assert RecordingChannel.refreshes >= 1
    assert read_selection() is None
    assert RecordingLoop.turns == []


async def test_reload_reports_a_config_error_and_keeps_the_selection(coco_home, monkeypatch):
    """A reload that cannot read the configuration is a report: the current
    selection and state stay as they were."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(
        ["/reload"],
        config=config,
        more_configs=[ConfigError("config went boom")],
        monkeypatch=monkeypatch,
    )

    assert RecordingChannel.reports == ["(config went boom)"]
    assert read_selection() == "local/fast"


async def test_reload_without_a_selection_says_so(coco_home, monkeypatch):
    """Nothing is selected: a reload has nothing to re-resolve and says so."""
    await run_drive(
        ["/reload"],
        config=model_config(("local", "fast", "echo", "wire-fast")),
        monkeypatch=monkeypatch,
    )

    assert RecordingChannel.reports == ["reloaded; no model selected"]
    assert RecordingChannel.models == []
    assert RecordingLoop.turns == []


# --- sessions: resume entries, /sessions dispatch, turn persistence ------------


class FailingLoop(Plugin, Loop):
    """Provides ``Loop``: every turn fails with a provider error, so the
    drive's finally-path persistence is observable without scripting a real
    cancellation."""

    provides = ((Loop, "failing"),)

    async def setup(self, ctx):
        ctx.provide(Loop, "failing", self)

    async def run_turn(self, ctx, session, *, model, spec):
        raise ProviderError("boom")


async def seed_session(
    tmp_path, session_id: str, *texts: str, model: str = ""
) -> None:
    """One stored session file, written through the real store -- set up
    under the drive's key, so it lands in the same granted directory -- so
    the drive reads back the shipped format rather than a test double's."""
    session = Session(
        id=session_id,
        messages=[Message.human(text) for text in texts],
        model=model,
    )
    store = SessionStore()
    await set_up(store, "sessions")
    store.turn_done(session)


async def test_the_latest_session_resumes_by_default(coco_home, monkeypatch, tmp_path):
    """The default entry: the store's latest session comes back -- the drive
    begins it, announces it with the store's title, and the next turn runs on
    the loaded messages."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "hello there", "second question")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch, store=True)

    assert RecordingChannel.reports == ["resumed seed01 — hello there"]
    [(_session, count, wire)] = RecordingLoop.turns
    assert (count, wire) == (3, "wire-fast"), "2 stored messages + the new question"


async def test_the_new_flag_starts_a_fresh_session(coco_home, monkeypatch, tmp_path):
    """``--new`` ignores the saved store: fresh session, no resume notice, the
    turn runs on the one message the session holds."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "hello there")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch, store=True, new=True)

    assert RecordingChannel.reports == []
    [(_session, count, wire)] = RecordingLoop.turns
    assert (count, wire) == (1, "wire-fast")


async def test_the_agent_entry_starts_fresh_without_resuming(coco_home, monkeypatch, tmp_path):
    """The TUI entry defaults to a new conversation: a stored session is not
    resumed unless ``--resume`` names it; the fresh turn runs on its own
    message alone."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "hello there")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(
        ["hi"], config=config, monkeypatch=monkeypatch, store=True, resume_latest=False
    )

    assert RecordingChannel.reports == [], "no resumed notice"
    [(_session, count, wire)] = RecordingLoop.turns
    assert (count, wire) == (1, "wire-fast"), "the fresh session starts empty"


async def test_new_begins_a_fresh_session_mid_drive(coco_home, monkeypatch, tmp_path):
    """``/new`` swaps to a fresh conversation in place: a new id reserved on
    the store, an emptied transcript, and the next turn runs on the new
    session alone -- the old one is already on disk, turn by turn."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(
        ["hi", "/new", "hi again"], config=config, monkeypatch=monkeypatch, store=True
    )

    [(first, count_one, _), (second, count_two, _)] = RecordingLoop.turns
    assert first != second, "the second turn ran on a different session object"
    assert (count_one, count_two) == (1, 1), "the new session starts empty"
    [notice] = RecordingChannel.reports
    assert notice.startswith("new session ")
    assert RecordingChannel.history[-1] == [], "the transcript was cleared"


async def test_a_skill_queued_before_new_stays_out_of_the_new_sessions_prompt(
    coco_home, monkeypatch, tmp_path
):
    """``/new`` swaps the conversation in place; a skill queued by ``/skill``
    in the previous session is delivered to that session's turn only, never
    to the new session's."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    path = tmp_path / ".agents" / "skills" / "pdf" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\ndescription: PDF\n---\nRUN $ARGUMENTS\n", encoding="utf-8"
    )
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    PromptLoop.fragments = []

    await run_drive(
        ["/skill pdf --fast", "hi", "/new", "hi again"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        loop_plugin=PromptLoop,
        extra={"skill": entry("skill", Skills)},
    )

    [(first_session, first_prompt), (second_session, second_prompt)] = PromptLoop.fragments
    assert first_session != second_session
    assert first_prompt is not None and "RUN --fast" in first_prompt
    assert second_prompt is not None and "RUN --fast" not in second_prompt
    assert "- pdf: PDF" in second_prompt


async def test_a_skill_queued_in_one_session_waits_for_a_switch_back(
    coco_home, monkeypatch, tmp_path
):
    """``/sessions`` switches conversations live; a body queued for one
    session is absent from the other's turn and still delivered when the
    operator returns to its own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    path = tmp_path / ".agents" / "skills" / "pdf" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\ndescription: PDF\n---\nRUN $ARGUMENTS\n", encoding="utf-8"
    )
    await seed_session(tmp_path, "seed01", "first opener")
    await seed_session(tmp_path, "seed02", "second opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    PromptLoop.fragments = []

    await run_drive(
        ["/skill pdf --fast", "/sessions seed01", "hi one", "/sessions seed02", "hi two"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        loop_plugin=PromptLoop,
        extra={"skill": entry("skill", Skills)},
    )

    [(switched, switched_prompt), (returned, returned_prompt)] = PromptLoop.fragments
    assert switched == "seed01"
    assert returned == "seed02"
    assert switched_prompt is not None and "RUN --fast" not in switched_prompt
    assert returned_prompt is not None and "RUN --fast" in returned_prompt


async def test_the_resume_flag_loads_by_id_prefix(coco_home, monkeypatch, tmp_path):
    """``--resume <prefix>`` loads the one matching session; the notice names
    it with the store's title, and the turn carries its history."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "first session opener")
    await seed_session(tmp_path, "seed02", "second session opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch, store=True, resume="seed01")

    assert RecordingChannel.reports == ["resumed seed01 — first session opener"]
    [(_session, count, wire)] = RecordingLoop.turns
    assert (count, wire) == (2, "wire-fast")


async def test_an_unknown_resume_prefix_reports_and_starts_fresh(coco_home, monkeypatch, tmp_path):
    """A prefix that matches nothing is a report, not a crash: the drive says
    why and starts a fresh session instead."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "hello there")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch, store=True, resume="ghost")

    assert RecordingChannel.reports == ["no session starts with 'ghost'"]
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 1, "the fresh session carries no history"


async def test_a_valueless_resume_lists_the_stored_sessions(coco_home, monkeypatch, tmp_path):
    """``--resume`` with no value lists the numbered stored sessions and
    starts fresh: the picker itself is a projected ``Session`` resource the
    front opens, while the drive stays mode-agnostic."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "hello there")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive([], config=config, monkeypatch=monkeypatch, store=True, resume="")

    assert RecordingChannel.reports == ["1. seed01  hello there (1 turn)"]
    assert RecordingLoop.turns == []


async def test_a_sessions_line_without_the_store_reports_the_plugin(coco_home, monkeypatch):
    """A profile without the sessions plugin: ``/sessions`` says so instead of
    listing or picking -- the drive's silent no-persistence fallback."""
    await run_drive(
        ["/sessions"],
        config=model_config(("local", "fast", "echo", "wire-fast")),
        monkeypatch=monkeypatch,
    )

    assert RecordingChannel.reports == ["sessions plugin is not in this profile"]


async def test_a_bare_sessions_line_lists_the_stored_sessions(coco_home, monkeypatch, tmp_path):
    """``/sessions`` with no argument reports the numbered rows: the Session
    resources drive the interactive picker, and this listing is the
    mode-agnostic fallback."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "first opener")
    await seed_session(tmp_path, "seed02", "second opener")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/sessions"], config=config, monkeypatch=monkeypatch, store=True)

    assert RecordingChannel.reports == [
        "resumed seed02 — second opener",
        "1. seed02  second opener (1 turn)\n2. seed01  first opener (1 turn)",
    ]


async def test_a_sessions_listing_stays_mode_agnostic(
    coco_home, monkeypatch, tmp_path
):
    """The listing fallback does not depend on a front surface: every stored
    session is listed newest first, numbered with the ids the
    ``/sessions <id>`` switch needs."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "first opener")
    await seed_session(tmp_path, "seed02", "second opener", "and more")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/sessions"], config=config, monkeypatch=monkeypatch, store=True, console=ListingChannel)

    [resumed, report] = RecordingChannel.reports
    assert resumed == "resumed seed02 — second opener", "the latest session resumes as usual"
    assert report == "1. seed02  second opener (2 turns)\n2. seed01  first opener (1 turn)"


async def test_a_sessions_switch_rebinds_the_session(coco_home, monkeypatch, tmp_path):
    """``/sessions <prefix>`` loads, rebinds the drive's session, replays the
    loaded messages onto the front and reports the switch; the next turn runs
    on the switched session's history."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener", "three opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/sessions seed01", "hi"], config=config, monkeypatch=monkeypatch, store=True)

    assert "switched to seed01" in RecordingChannel.reports
    assert "resumed seed01 — one opener" in RecordingChannel.reports, "startup resumed it"
    assert len(RecordingChannel.history) == 2, "startup replay plus the switch replay"
    [startup, switched] = RecordingChannel.history
    assert [m.content for m in startup] == ["one opener", "two opener", "three opener"]
    assert [m.content for m in switched] == ["one opener", "two opener", "three opener"]
    [(_session, count, wire)] = RecordingLoop.turns
    assert (count, wire) == (4, "wire-fast"), "the switch carried the loaded history"


async def test_fork_command_switches_to_the_new_session_and_lands_there(
    coco_home, monkeypatch, tmp_path
):
    """``/fork`` branches the active session, switches the drive to the new
    id and reports it; the source stays on disk unchanged and the next turn
    lands only in the fork."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "first opener", "second opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    sessions_dir = tmp_path / "sessions" / "sessions"
    source_before = (sessions_dir / "seed01.jsonl").read_text()

    await run_drive(["/fork", "hi"], config=config, monkeypatch=monkeypatch, store=True)

    assert (sessions_dir / "seed01.jsonl").read_text() == source_before, "source untouched"
    fork_report = next(r for r in RecordingChannel.reports if r.startswith("forked "))
    fork_id = fork_report.split()[1]
    assert fork_report == f"forked {fork_id} from seed01"
    assert [m.content for m in RecordingChannel.history[-1]] == ["first opener", "second opener"]
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 3, "2 copied + the new question"
    assert (sessions_dir / f"{fork_id}.jsonl").read_text().count('"hi"') == 1
    assert (sessions_dir / "seed01.jsonl").read_text() == source_before


async def test_the_fork_flag_with_at_turn_opens_the_prefix_before_the_next_human_turn(
    coco_home, monkeypatch, tmp_path
):
    """``--fork --at-turn 1`` on a resumed session opens a new session holding
    only the first human turn; the turn lands in the fork, the source is
    untouched."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "first opener", "second opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    sessions_dir = tmp_path / "sessions" / "sessions"
    source_before = (sessions_dir / "seed01.jsonl").read_text()

    await run_drive(
        ["hi"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        resume="seed01",
        fork=True,
        at_turn=1,
    )

    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 2, "first opener + the new question"
    assert [m.content for m in RecordingLoop.messages[0]] == ["first opener", "hi"]
    assert (sessions_dir / "seed01.jsonl").read_text() == source_before
    fork_report = next(r for r in RecordingChannel.reports if r.startswith("forked "))
    fork_id = fork_report.split()[1]
    fork_jsonl = (sessions_dir / f"{fork_id}.jsonl").read_text()
    assert '"first opener"' in fork_jsonl and '"second opener"' not in fork_jsonl
    assert '"hi"' in fork_jsonl


async def test_each_conversation_keeps_its_own_model_across_switches(
    coco_home, monkeypatch, tmp_path
):
    """The conversation's model wins over the remembered default, a switch
    away and back restores each conversation's own selection, and the global
    remembered selection stays the default rather than being overwritten by
    the session being opened."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", model="local/fast")
    remember(coco_home, "local/slow")
    config = model_config(
        ("local", "fast", "echo", "wire-fast"),
        ("local", "slow", "echo", "wire-slow"),
    )

    await run_drive(
        ["/new", "/model local/slow", "hi two", "/sessions seed01", "hi three"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        more_configs=[config, config],  # /model and the switch each reload the configuration
    )

    assert RecordingChannel.models == [
        "local/fast",
        "local/slow",
        "local/fast",
    ], "the session's model at startup, the /model switch, then the restored one"
    [(other_session, count_one, wire_one), (_session, count_two, wire_two)] = (
        RecordingLoop.turns
    )
    assert (count_one, wire_one) == (1, "wire-slow")
    assert (count_two, wire_two) == (2, "wire-fast")
    assert other_session != _session
    assert read_selection() == "local/slow", "switching back did not rewrite the default"
    store = SessionStore()
    await set_up(store, "sessions")
    infos = {info.id: info for info in store.list_sessions()}
    other_id = next(ident for ident in infos if ident != "seed01")
    assert infos["seed01"].model == "local/fast"
    assert infos[other_id].model == "local/slow"
    assert store.load(other_id).model == "local/slow"
    assert store.load("seed01").model == "local/fast"


async def test_a_sessions_switch_reports_an_unknown_prefix(coco_home, monkeypatch, tmp_path):
    """A ``/sessions`` prefix that matches nothing keeps the current session:
    the switch reports the reason and the turn runs on what was loaded."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/sessions ghost", "hi"], config=config, monkeypatch=monkeypatch, store=True)

    assert "no session starts with 'ghost'" in RecordingChannel.reports
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 3, "2 stored + 1 new: the startup session was kept"


async def test_sessions_new_starts_a_fresh_transcript(coco_home, monkeypatch, tmp_path):
    """``/sessions new`` starts a fresh session: the front's history clears,
    the next turn runs on one message, and the fresh id is not the resumed
    one."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/sessions new", "hi"], config=config, monkeypatch=monkeypatch, store=True)

    assert len(RecordingChannel.history) == 2, "startup replay plus the fresh clearing"
    [startup, cleared] = RecordingChannel.history
    assert [m.content for m in startup] == ["one opener"], "startup replayed the resumed turn"
    assert cleared == [], "the transcript cleared"
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 1
    assert "switched" not in "".join(RecordingChannel.reports)


async def test_a_turn_lands_the_session_on_disk(coco_home, monkeypatch, tmp_path):
    """Persistence is per turn: as soon as the scripted turn finishes, the
    session file holds what the turn recorded -- the recording loop appends
    no reply, the question is what lands, and it lands with its clock on it."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch, store=True)

    [file] = (tmp_path / "sessions" / "sessions").glob("*.jsonl")
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["begin", "turn"], "one turn, one turn line"
    [turn] = (line for line in lines if line["kind"] == "turn")
    assert [m["role"] for m in turn["messages"]] == ["user"]
    assert turn["messages"][0]["content"] == "hi"
    assert isinstance(turn["messages"][0]["ts"], float), "the drive stamps the user message"
    store = SessionStore()
    await set_up(store, "sessions")
    [info] = store.list_sessions()
    assert info.title == "hi", "the title is the fold's first user message, not stored data"


async def test_a_failed_turn_still_lands_the_session(coco_home, monkeypatch, tmp_path):
    """The persist sits in the turn's finally: a turn that dies with a provider
    error has already been recorded up to the failure -- the question is on
    disk, the reply is not."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["hi"], config=config, monkeypatch=monkeypatch, store=True, loop_plugin=FailingLoop)

    [file] = (tmp_path / "sessions" / "sessions").glob("*.jsonl")
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    [turn] = (line for line in lines if line["kind"] == "turn")
    assert [m["role"] for m in turn["messages"]] == ["user"], "the reply never landed"
    assert "(boom)" in RecordingChannel.reports


class Folding(Plugin):
    """Contributes a fake ``session_context`` implementation: it records the
    call -- messages, adapter, spec -- and answers the conversation minus the
    first two messages, so the drive's ``/compact`` flow is observable without
    the real compaction plugin. ``declines`` flips the answer to ``None``, the
    hook declining like a plugin that cannot fold; ``failure`` raises like a
    provider error inside the fold; ``blocked`` parks the hook mid-call, so a
    watcher-cancel lands inside the fold instead of missing it."""

    provides = ()

    calls: ClassVar[list[tuple[list[Message], str, ModelSpec]]] = []
    declines: ClassVar[bool] = False
    failure: ClassVar[Exception | None] = None
    blocked: ClassVar[bool] = False

    async def setup(self, ctx):
        ctx.register_hookspecs(SessionSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def session_context(self, messages, model, spec):
        Folding.calls.append((list(messages), type(model).__name__, spec))
        if Folding.failure is not None:
            raise Folding.failure
        if Folding.blocked:
            await anyio.sleep(30)
        if Folding.declines or len(messages) <= 2:
            return None
        return list(messages[2:])


async def test_compact_folds_the_session_through_the_hook(coco_home, monkeypatch, tmp_path):
    """``/compact`` offers the conversation to the ``session_context`` hook
    with the current selection's adapter and spec; the folded list replaces the
    drive's session, the store lands a compact line, the front replays the
    folded transcript, and the report names the before and after counts."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener", "three opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    Folding.calls = []
    Folding.declines = False
    Folding.failure = None
    Folding.blocked = False

    await run_drive(
        ["/compact", "hi"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        extra={"compaction": entry("compaction", Folding)},
    )

    assert "folded 3 -> 1 messages" in RecordingChannel.reports
    [(_session, count, wire)] = RecordingLoop.turns
    assert count == 2, "the folded list is the history the next turn runs on"
    assert wire == "wire-fast"
    assert len(Folding.calls) == 1
    [messages, adapter_name, spec] = Folding.calls[0]
    assert [m.content for m in messages] == ["one opener", "two opener", "three opener"]
    assert adapter_name == "EchoModel", "the hook gets the selection's adapter"
    assert spec.id == "wire-fast", "and its resolved spec"
    lines = [json.loads(line) for line in (tmp_path / "sessions" / "sessions" / "seed01.jsonl").read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["turn", "compact", "turn"], (
        "the fold lands as its own line kind, the next turn resumes appending"
    )
    assert [m["content"] for m in lines[1]["messages"]] == ["three opener"]
    assert len(RecordingChannel.history) == 2, "startup replay plus the fold replay"
    [_startup, folded] = RecordingChannel.history
    assert [m.content for m in folded] == ["three opener"]


async def test_compact_reports_when_the_hook_declines(coco_home, monkeypatch, tmp_path):
    """A ``session_context`` implementation that answers ``None`` declines: the
    conversation stays as it was, nothing lands, and the drive says so."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener", "three opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    Folding.calls = []
    Folding.declines = True
    Folding.failure = None
    Folding.blocked = False

    await run_drive(
        ["/compact"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        extra={"compaction": entry("compaction", Folding)},
    )

    assert RecordingChannel.reports == ["resumed seed01 — one opener", "nothing folded"]
    [file] = (tmp_path / "sessions" / "sessions").glob("*.jsonl")
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["turn"], "no compact line landed"
    assert len(RecordingChannel.history) == 1, "startup replayed; the fold replayed nothing"


async def test_a_failed_fold_is_reported_and_keeps_the_session(coco_home, monkeypatch, tmp_path):
    """A fold that fails raises through the drive and is reported -- failure
    and decline are different outcomes: the session keeps its messages, no
    compact line lands, and the next line still runs a turn."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener", "three opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    Folding.calls = []
    Folding.declines = False
    Folding.failure = ProviderError("boom")
    Folding.blocked = False

    await run_drive(
        ["/compact", "hi"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        extra={"compaction": entry("compaction", Folding)},
    )

    assert "(boom)" in RecordingChannel.reports
    assert "folded" not in "".join(RecordingChannel.reports)
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 4, "the turn after the failure ran on the untouched session"
    [file] = (tmp_path / "sessions" / "sessions").glob("*.jsonl")
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["turn", "turn"], "no compact line landed"
    # The landing is incremental: the failed fold added nothing, so the next
    # turn's line carries only the message it added.
    assert [m["content"] for m in lines[1]["messages"]] == ["hi"]


async def test_a_cancelled_fold_is_reported_and_keeps_the_session(coco_home, monkeypatch, tmp_path):
    """The fold is one await under the same cover as a turn: a cancel that
    lands inside the fold is reported, the session stays as it was, and the
    drive goes on."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener", "three opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))
    Folding.calls = []
    Folding.declines = False
    Folding.failure = None
    Folding.blocked = True

    await run_drive(
        ["/compact", "hi"],
        config=config,
        monkeypatch=monkeypatch,
        store=True,
        extra={"compaction": entry("compaction", Folding)},
    )

    assert RecordingChannel.reports == [
        "resumed seed01 — one opener",
        "(fold cancelled)",
    ]
    assert Folding.calls, "the cancel landed inside the fold, not before it"
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 4, "the turn after the cancel ran on the untouched session"
    [file] = (tmp_path / "sessions" / "sessions").glob("*.jsonl")
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["turn", "turn"], "no compact line landed"


async def test_a_fold_that_answers_leaves_no_dangling_coroutine(coco_home, monkeypatch, tmp_path):
    """The drive stops at the first non-``None`` answer: an implementation it
    never reached would be a coroutine nobody awaits -- a ``RuntimeWarning``
    on collection -- so the drive closes whatever break, a failure or a
    cancel leaves behind."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "one opener", "two opener", "three opener")
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    class Decliner(Plugin):
        """Holds the spec and registers first: pluggy delivers it last, after
        the answerer's answer already ended the loop -- the leftover the
        drive must close."""
        provides = ()

        async def setup(self, ctx):
            ctx.register_hookspecs(SessionSpec)
            ctx.register_hooks(self)

        @hookimpl
        async def session_context(self, messages, model, spec):
            Decliner.reached = True
            return

    Decliner.reached = False

    class Answerer(Plugin):
        """Registered last, delivered first: its answer ends the loop and
        leaves the decliner's coroutine pending."""
        provides = ()

        async def setup(self, ctx):
            ctx.register_hooks(self)

        @hookimpl
        async def session_context(self, messages, model, spec):
            Answerer.reached = True
            return list(messages[2:])

    Answerer.reached = False

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        await run_drive(
            ["/compact", "hi"],
            config=config,
            monkeypatch=monkeypatch,
            store=True,
            extra={"decliner": entry("decliner", Decliner), "answerer": entry("answerer", Answerer)},
        )
        gc.collect()

    assert Answerer.reached, "the first delivered implementation answered"
    assert not Decliner.reached, "the leftover implementation was never awaited"


async def test_the_drive_awaits_the_answers_until_one_folds():
    """The sequential-await loop the drive runs, at the pluggy level: the hook
    delivers one coroutine per implementation, the caller awaits them in
    delivery order and stops at the first non-``None`` -- a decline moves the
    question to the next implementation, and every reached coroutine was
    awaited."""
    reached: list[str] = []

    class Declines:
        @hookimpl
        async def session_context(self, messages, model, spec):
            reached.append("declines")
            return

    class Answers:
        @hookimpl
        async def session_context(self, messages, model, spec):
            reached.append("answers")
            return list(messages[1:])

    pm = pluggy.PluginManager(PLUGGY_PROJECT)
    pm.add_hookspecs(SessionSpec)
    pm.register(Answers(), name="answers")  # registered first...
    pm.register(Declines(), name="declines")  # ...so pluggy delivers it second

    messages = [Message.human("one"), Message.human("two")]
    folded: list[Message] | None = None
    for answer in pm.hook.session_context(
        messages=messages,
        model=None,
        spec=ModelSpec(id="m"),
        trigger="manual",
        budget=None,
        anchor_from=0,
    ):
        folded = await answer
        if folded is not None:
            break

    assert reached == ["declines", "answers"], "delivery order: last registered first"
    assert folded is not None
    assert [m.content for m in folded] == ["two"]


async def test_compact_without_the_compaction_plugin_reports_it(coco_home, monkeypatch, tmp_path):
    """A profile with the store but no ``session_context`` implementation:
    ``/compact`` names the missing plugin instead of guessing."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/compact"], config=config, monkeypatch=monkeypatch, store=True)

    assert RecordingChannel.reports == ["no compaction plugin in this profile"]


async def test_compact_without_the_store_reports_the_plugin(coco_home, monkeypatch):
    """No ``sessions`` plugin: there is nothing to fold into or replay onto --
    ``/compact`` says so, like ``/sessions`` there."""
    remember(coco_home, "local/fast")
    config = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(["/compact"], config=config, monkeypatch=monkeypatch)

    assert RecordingChannel.reports == ["sessions plugin is not in this profile"]


async def test_the_context_reminder_ignores_usage_predating_the_last_fold(
    coco_home, monkeypatch, tmp_path
):
    """A session loaded from a compact landing keeps the usage of its
    pre-fold replies as audit data. The reminder reads the prompt size from
    content there instead of the pre-fold anchor, so a fold that relieved the
    window shows the relieved percentage and a session below the line stays
    silent."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    session = Session(
        id="seed01",
        messages=[
            Message.human("opener"),
            replace(
                Message.agent("y" * 300),
                usage={"input_tokens": 5000, "output_tokens": 20},
            ),
        ],
        usage_anchor_from=2,
    )
    store = SessionStore()
    await set_up(store, "sessions")
    store.turn_done(session, compact=True)
    remember(coco_home, "local/fast")
    windowed = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"context_window": 100}}},
                }
            }
        }
    )

    await run_drive([], config=windowed, monkeypatch=monkeypatch, store=True)

    assert RecordingChannel.reports == [
        "resumed seed01 — opener",
        "context ~85% of window — consider /compact",
    ]

    # Below the line after the fold: the stale pre-fold size must not cross
    # it either.
    calm = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"context_window": 1000}}},
                }
            }
        }
    )
    await run_drive([], config=calm, monkeypatch=monkeypatch, store=True)

    assert RecordingChannel.reports == ["resumed seed01 — opener"]


async def test_the_context_reminder_reports_once_per_crossing(coco_home, monkeypatch, tmp_path):
    """The estimate is the conversation's prompt tokens against the
    selection's ``context_window`` metadata: a resumed session over the line
    reports at startup, a turn that keeps it over the line stays quiet, and a
    session without the metadata never reports."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "opener", "y" * 300)
    remember(coco_home, "local/fast")
    windowed = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"context_window": 100}}},
                }
            }
        }
    )
    plain = model_config(("local", "fast", "echo", "wire-fast"))

    await run_drive(
        ["hi"],
        config=windowed,
        monkeypatch=monkeypatch,
        store=True,
    )
    assert RecordingChannel.reports == [
        "resumed seed01 — opener",
        "context ~85% of window — consider /compact",
    ]
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 3, "the turn ran on the resumed history plus the question"

    await run_drive(
        ["hi"],
        config=plain,
        monkeypatch=monkeypatch,
        store=True,
    )
    assert "context" not in "".join(RecordingChannel.reports), "no meta, no reminder"


async def test_a_fold_rearms_the_context_reminder(coco_home, monkeypatch, tmp_path):
    """Folding drops the conversation below the line, which re-arms the
    reminder: the next crossing reports again, and the fold itself is silent
    about the window it just relieved."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    await seed_session(tmp_path, "seed01", "opener", "y" * 300, "third opener")
    remember(coco_home, "local/fast")
    Folding.calls = []
    Folding.declines = False
    Folding.failure = None
    Folding.blocked = False
    windowed = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"context_window": 100}}},
                }
            }
        }
    )

    await run_drive(
        ["/compact", "z" * 300],
        config=windowed,
        monkeypatch=monkeypatch,
        store=True,
        extra={"compaction": entry("compaction", Folding)},
    )

    assert RecordingChannel.reports == [
        "resumed seed01 — opener",
        "context ~92% of window — consider /compact",
        "folded 3 -> 1 messages",
        "context ~86% of window — consider /compact",
    ]
    [(_session, count, _wire)] = RecordingLoop.turns
    assert count == 2, "the turn ran on the folded history plus the question"


async def test_the_reminder_after_a_manual_compact_drops_the_pre_fold_usage(
    coco_home, monkeypatch, tmp_path
):
    """A kept-tail reply's usage describes the pre-fold prompt. Right after
    ``/compact`` the reminder must read the folded list content-only instead
    of still reporting the pre-fold percentage."""

    class KeptTail(Plugin):
        """Folds to the last message only, keeping its usage-carrying reply."""

        provides = ()

        async def setup(self, ctx):
            ctx.register_hookspecs(SessionSpec)
            ctx.register_hooks(self)

        @hookimpl
        async def session_context(self, messages, model, spec):
            return list(messages[-1:])

    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    session = Session(
        id="seed01",
        messages=[
            Message.human("opener"),
            Message.human("second opener"),
            replace(
                Message.agent("recent answer"),
                usage={"input_tokens": 5000, "output_tokens": 20},
            ),
        ],
    )
    store = SessionStore()
    await set_up(store, "sessions")
    store.turn_done(session)
    remember(coco_home, "local/fast")
    windowed = AppConfig(
        plugin_config={
            "provider": {
                "local": {
                    "type": "echo",
                    "model": {"fast": {"id": "wire-fast", "meta": {"context_window": 100}}},
                }
            }
        }
    )

    await run_drive(
        ["/compact"],
        config=windowed,
        monkeypatch=monkeypatch,
        store=True,
        extra={"kept-tail": entry("kept-tail", KeptTail)},
    )

    # At startup the anchored estimate is 5000 + the reply's own estimate
    # (5008 tokens => 5008%); after the fold only content counts, below 70%,
    # so the post-fold check is silent.
    assert RecordingChannel.reports == [
        "resumed seed01 — opener",
        "context ~5008% of window — consider /compact",
        "folded 3 -> 1 messages",
    ]
    kept = RecordingChannel.history[-1]
    assert [m.text for m in kept] == ["recent answer"]
    assert kept[0].usage == {"input_tokens": 5000, "output_tokens": 20}
    assert RecordingChannel.history[0] == session.messages


async def test_the_loop_stamps_the_reply_and_the_tool_results():
    """Every message the loop lands carries its clock: the assistant reply and
    each tool result are stamped as they join the session; the user message
    predating the turn keeps ``None`` -- that stamp is the drive's."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments="{}"),)),
        Message.agent("done"),
    )

    stamps = [m.timestamp for m in outcome.session.messages]
    assert stamps[0] is None, "the drive stamps the user line, not the loop"
    assert stamps[1] is not None
    assert stamps[2] is not None
    assert stamps[3] is not None
    assert stamps[1] <= stamps[2] <= stamps[3], "the stamps follow the conversation order"


def test_provider_injection_skips_a_profile_listed_adapter(coco_home, monkeypatch):
    """The helper's rule, on its own: installed adapters are injected except
    the one the profile already lists -- adding it again would fail the plan's
    duplicate-name check."""
    from coco.agent import cli as agent_cli

    class Local(Plugin):
        provides = ((Model, "local"),)

    class Other(Plugin):
        provides = ((Model, "other"),)

    installed = {"local": entry("local", Local), "other": entry("other", Other)}
    monkeypatch.setattr(agent_cli.discovery, "plugins", lambda: installed)
    monkeypatch.setattr(agent_cli.registry, "plugin_names", lambda name, found=None: ["local"])

    assert set(agent_cli._provider_plugins(AppConfig(), "agent")) == {"other"}


def test_provider_injection_resolves_a_profile_from_a_profile_paths_directory(
    coco_home, monkeypatch
):
    """A profile in ``core.profile_paths`` is looked up through the config, so
    its own adapters are skipped and the others still join the assembly."""
    from coco.agent import cli as agent_cli

    class Local(Plugin):
        provides = ((Model, "local"),)

    class Other(Plugin):
        provides = ((Model, "other"),)

    (coco_home / "extras").mkdir()
    (coco_home / "extras" / "extra.yaml").write_text("plugins: [local]\n")
    (coco_home / "config.yaml").write_text(
        "core:\n  profile_paths: [extras]\n  profile: extra\n"
    )
    installed = {"local": entry("local", Local), "other": entry("other", Other)}
    monkeypatch.setattr(agent_cli.discovery, "plugins", lambda: installed)

    config = load()

    assert set(agent_cli._provider_plugins(config, "extra")) == {"other"}
    assert set(agent_cli._provider_plugins(config, None)) == {"other"}


async def test_profile_command_lists_and_accepts_a_profile_from_a_profile_paths_directory(
    coco_home, monkeypatch
):
    """``/profile`` reads available profiles through the config too: it lists
    the extra profile and accepts switching to it."""
    from coco.agent import cli as agent_cli
    from coco.core.paths import config_file

    (coco_home / "extras").mkdir()
    (coco_home / "extras" / "extra.yaml").write_text("plugins: []\n")
    (coco_home / "config.yaml").write_text("core:\n  profile_paths: [extras]\n")
    config = load()

    with pytest.raises(BaseExceptionGroup) as group:
        await run_drive(
            ["/profile", "/profile extra"],
            config=config,
            more_configs=[config],
            monkeypatch=monkeypatch,
        )

    matches, _ = group.value.split(agent_cli._ProfileRestart)
    assert matches is not None
    restart = matches.exceptions[0]
    assert isinstance(restart, agent_cli._ProfileRestart)
    assert restart.profile == "extra"
    listing = f"profiles: {', '.join(sorted(registry.profile_files(load())))}"
    assert "extra" in RecordingChannel.reports[0]
    assert RecordingChannel.reports[0] == listing
    assert read_yaml(config_file())["core"]["profile"] == "extra"


def body(*chunks: str) -> tuple[Delta, ...]:
    """Scripted body-text chunks: the common case for a streaming entry."""
    return tuple(Delta(kind=DeltaKind.TEXT, text=chunk) for chunk in chunks)


@dataclass(frozen=True)
class Streamed:
    """A scripted reply that streams: ``chunks`` reach ``on_delta`` in order,
    then ``message`` resolves -- returned as the reply, or raised when it is
    an exception (``Exception``, or a cancellation-shaped ``BaseException``)."""

    message: Message | BaseException
    chunks: tuple[Delta, ...]


class ScriptedModel(FacadePlugin, Model):
    """Provides ``Model``: pops the next scripted entry per call -- a
    ``Streamed`` entry feeds its chunks to ``on_delta`` before resolving, an
    exception entry is raised instead of replied -- and records the ``spec``
    and ``tools`` kwargs it was called with."""

    provides = ((Model, "scripted"),)

    script: ClassVar[list[Any]] = []
    specs_seen: ClassVar[list[ModelSpec]] = []
    tools_seen: ClassVar[list[Sequence[Tool] | None]] = []
    on_delta_seen: ClassVar[list[bool]] = []
    messages_seen: ClassVar[list[list[Message]]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        ScriptedModel.specs_seen.append(spec)
        ScriptedModel.tools_seen.append(tools)
        ScriptedModel.on_delta_seen.append(on_delta is not None)
        ScriptedModel.messages_seen.append(list(messages))
        step = ScriptedModel.script.pop(0)
        if isinstance(step, Streamed):
            if on_delta is not None:
                for chunk in step.chunks:
                    on_delta(chunk)
            if isinstance(step.message, BaseException):
                raise step.message
            return step.message
        if isinstance(step, Exception):
            raise step
        return step


class RecordingGuard(Plugin):
    """A turn-guard double: records every snapshot, then answers with the next
    scripted verdict -- ``None`` once the script is spent.

    Subclasses declare their own ``verdicts`` list (class-level mutable state
    is shared otherwise); ``scripted_turn`` resets ``snapshots`` per call.
    """

    provides = ()

    snapshots: ClassVar[list[TurnSnapshot]] = []
    verdicts: ClassVar[list[TurnVerdict | None]] = []

    async def setup(self, ctx):
        ctx.register_hookspecs(TurnSpec)
        ctx.register_hooks(self)

    @hookimpl
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        type(self).snapshots.append(snapshot)
        return type(self).verdicts.pop(0) if type(self).verdicts else None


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
    #: Paths this stub reports as absent, so a plan-artifact measurement can
    #: exercise the reader-failure path.
    missing: ClassVar[set[str]] = set()

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        raises = type(self).raises
        if raises is not None:
            raise raises("boom")
        path = arguments.get("path")
        if isinstance(path, str) and path in type(self).missing:
            raise FileNotFoundError(path)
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


class ContextTool(ThingTool):
    """A stub whose name marks it as the context-aware contributor's own."""

    name = "ctx_thing"
    ran_with: ClassVar[list[dict[str, Any]]] = []


class ContextTools(ToolPlugin):
    """Contributes a tool and guidance through hooks that declare the turn
    context: each records the session and model it was handed."""

    contexts: ClassVar[list[tuple[str, str, str]]] = []

    @hookimpl
    def tools(self, session: Session, spec: ModelSpec) -> list[Tool]:
        type(self).contexts.append(("tools", session.id, spec.id))
        return [ContextTool()]

    @hookimpl
    def tool_guidance(self, session: Session, spec: ModelSpec) -> list[str]:
        type(self).contexts.append(("guidance", session.id, spec.id))
        return [f"use it on {spec.id}"]


class FinishReview(Plugin):
    """A final-answer gate double: records each candidate and answers the next
    scripted correction -- ``None`` once the script is spent; ``raises`` turns
    every consultation into a failure. ``closing_seen`` records whether each
    consultation was the capilogue's close."""

    provides = ()

    corrections: ClassVar[list[str | None]] = []
    seen: ClassVar[list[tuple[str, str, str]]] = []
    closing_seen: ClassVar[list[bool]] = []
    raises: ClassVar[bool] = False

    async def setup(self, ctx):
        ctx.register_hookspecs(FinishSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def review_finish(
        self,
        session: Session,
        spec: ModelSpec,
        reply: Message,
        closing: bool,
    ) -> str | None:
        type(self).seen.append((session.id, spec.id, reply.text))
        type(self).closing_seen.append(closing)
        if type(self).raises:
            raise RuntimeError("broken gate")
        return type(self).corrections.pop(0) if type(self).corrections else None


class DeclinesFinish(Plugin):
    """A finish gate that always declines, for delivery-order tests. Its
    implementation declares only ``reply``, proving pluggy's subset pass on
    an async hook too."""

    provides = ()

    seen: ClassVar[list[str]] = []

    async def setup(self, ctx):
        ctx.register_hookspecs(FinishSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def review_finish(self, reply: Message) -> str | None:
        type(self).seen.append(reply.text)
        return None


class RejectsFinish(Plugin):
    """A subset finish gate that rejects every candidate. It declares only
    ``reply``, so a closing consultation proves a subset implementation still
    receives the close's correction path."""

    provides = ()

    seen: ClassVar[list[str]] = []

    async def setup(self, ctx):
        ctx.register_hookspecs(FinishSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def review_finish(self, reply: Message) -> str | None:
        type(self).seen.append(reply.text)
        return "no"


class StrictTool(ThingTool):
    """A stub with a real schema: the loop's missing-argument refusal reads
    its ``required`` list and its properties' descriptions. It declares one
    alias, ``file`` for the required ``path``, so an aliased call satisfies
    the required list under the canonical name."""

    name = "strict_thing"
    description = "demands its arguments"
    parameters: Mapping[str, Any] = MappingProxyType(
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "relative path"},
                "new_string": {"type": "string", "description": "the replacement text"},
                "background": {"type": "boolean", "description": "run in the background"},
            },
            "required": ["path", "new_string"],
        }
    )
    #: A proxy, like the schema: the mapping is the class's constant.
    aliases: Mapping[str, str] = MappingProxyType({"file": "path"})
    ran_with: ClassVar[list[dict[str, Any]]] = []


class StrictTools(ToolPlugin):
    """Contributes the strict stub through the tools extension point."""

    strict_thing = StrictTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [StrictTools.strict_thing]


class CommandTool:
    """A shell-command stub in ``run_command``'s shape -- the loop's command
    rules key on the command argument, and its schema is ``run_command``'s
    own property names, so a key the model invents meets the schema check
    the real tool would give it; its run is recorded. Its alias table is the
    real tool's too: ``work_path``, ``workdir`` and ``pwd`` stand for ``cwd``."""

    name = "run_command"
    description = "runs one bash command"
    parameters: Mapping[str, Any] = MappingProxyType(
        {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "the command line"},
                "timeout": {"type": "number", "description": "seconds"},
                "background": {"type": "boolean", "description": "run as a background task"},
                "cwd": {"type": "string", "description": "the directory the command runs in"},
            },
            "required": ["command"],
        }
    )
    aliases: Mapping[str, str] = MappingProxyType({"work_path": "cwd", "workdir": "cwd", "pwd": "cwd"})
    read_only = False
    ran_with: ClassVar[list[dict[str, Any]]] = []
    #: The plain answer; tests may script an exit code per raw check by
    #: mapping a check-text substring to it, answered in the shipped
    #: ``run_command`` shape (an ``exit <n> (in <dir>)`` head).
    result: ClassVar[str] = "ran"
    exits: ClassVar[dict[str, int]] = {}
    raises: ClassVar[type[BaseException] | None] = None

    async def run(self, arguments: Mapping[str, Any]) -> str:
        CommandTool.ran_with.append(dict(arguments))
        if CommandTool.raises is not None:
            raise CommandTool.raises("boom")
        command = arguments.get("command")
        if isinstance(command, str):
            for check, code in CommandTool.exits.items():
                if check in command:
                    return f"exit {code} (in /work)\n{CommandTool.result}"
        return CommandTool.result


class CommandTools(ToolPlugin):
    """Contributes the command stub through the tools extension point."""

    command_tool = CommandTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [CommandTools.command_tool]


class StubSeat(FacadePlugin, ApprovalSeat):
    """Provides ``ApprovalSeat``: records every ask; ``answer`` decides,
    ``note`` rides a denial, and ``raises`` lets a test interrupt the turn
    mid-approval."""

    provides = ((ApprovalSeat, "stub"),)

    answer: ClassVar[bool] = True
    note: ClassVar[str] = ""
    raises: ClassVar[bool] = False
    asked: ClassVar[list[tuple[str, str]]] = []

    async def ask(self, tool: str, preview: str) -> ApprovalReply:
        StubSeat.asked.append((tool, preview))
        if StubSeat.raises:
            raise ProviderError("the UI died mid-approval")
        if not StubSeat.answer:
            return ApprovalReply("deny", StubSeat.note)
        return ApprovalReply("allow")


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


class EchoArgTool(ThingTool):
    """Echoes its ``v`` argument, so calls sharing an id stay distinguishable
    in the ledger."""

    name = "echo_arg"
    description = "echoes its argument"
    ran_with: ClassVar[list[dict[str, Any]]] = []

    async def run(self, arguments: Mapping[str, Any]) -> str:
        type(self).ran_with.append(dict(arguments))
        return f"echoed {arguments.get('v')}"


class EchoTools(ToolPlugin):
    """Contributes the argument-echoing stub."""

    echo_arg = EchoArgTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [EchoTools.echo_arg]


@dataclass
class TurnOutcome:
    """What one scripted turn produced. A raised exception is recorded rather
    than propagated, so the repaired ledger stays inspectable. Real backend
    cancellation is re-raised, not recorded."""

    session: Session
    events: list[Event]
    failure: BaseException | None


async def scripted_turn(
    *replies: Message | Streamed | Exception,
    loop_config: Mapping[str, Any] | None = None,
    plugin_config: Mapping[str, Any] | None = None,
    gate: bool = False,
    gate_answer: bool = True,
    gate_note: str = "",
    gate_raises: bool = False,
    tool_raises: type[BaseException] | None = None,
    tool_plugin: type[ToolPlugin] = ThingTools,
    review: type[Plugin] | None = None,
    second_review: type[Plugin] | None = None,
    guard: type[RecordingGuard] | Sequence[type[RecordingGuard]] | None = None,
    system_plugins: Sequence[type[Plugin]] = (),
    history_plugins: Sequence[type[Plugin]] = (),
    finish_plugins: Sequence[type[Plugin]] = (),
    history_seed: Sequence[Message] = (),
    bus: EventBus | None = None,
    session_cwd: str = "",
    context_window: int | None = None,
    extra_plugins: Mapping[str, type[Plugin]] | None = None,
    session_messages: Sequence[Message] = (),
    usage_anchor_from: int = 0,
) -> TurnOutcome:
    """Assemble the loop and the tool stubs -- plus the gate when ``gate``;
    ``tool_plugin`` swaps the stub toolset for a custom one, ``review`` joins
    a reviewer double plugin, ``guard`` joins one turn-guard double or several
    (their snapshots reset, their verdicts left as the test scripted them),
    ``system_plugins`` and ``history_plugins`` join prompt and ledger
    contributors, ``finish_plugins`` join final-answer gate contributors,
    ``history_seed`` preloads the ledger after the request, ``session_cwd``
    sets the session's working directory, ``plugin_config`` adds sections for
    the assembled plugins (a system plugin
    is keyed ``system-<index>``), and ``bus`` swaps the event bus. The model is
    not assembled: the driver hands the loop an adapter per turn, so a bare
    instance proves the loop holds none. The knobs reset per call, so the
    tests stay independent of each other and of file order."""
    ScriptedModel.script = list(replies)
    ScriptedModel.specs_seen = []
    ScriptedModel.tools_seen = []
    ScriptedModel.on_delta_seen = []
    ScriptedModel.messages_seen = []
    ThingTool.ran_with = []
    WriteTool.ran_with = []
    EchoArgTool.ran_with = []
    StrictTool.ran_with = []
    CommandTool.ran_with = []
    ThingTool.raises = tool_raises
    StubSeat.asked = []
    StubSeat.answer = gate_answer
    StubSeat.note = gate_note
    StubSeat.raises = gate_raises
    events: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx):
            async def handler(event: Event) -> None:
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        "agent-audit": entry("agent-audit", Audit),
        "thing-tools": entry("thing-tools", tool_plugin),
    }
    if gate:
        found["agent-gate"] = entry("agent-gate", StubSeat)
    if review is not None:
        found["tool-review"] = entry("tool-review", review)
    if second_review is not None:
        found["tool-review-2"] = entry("tool-review-2", second_review)
    if guard is not None:
        guards = (guard,) if isinstance(guard, type) else tuple(guard)
        for index, guard_plugin in enumerate(guards):
            name = "turn-guard" if index == 0 else f"turn-guard-{index}"
            found[name] = entry(name, guard_plugin)
            guard_plugin.snapshots = []
    for index, plugin in enumerate(system_plugins):
        found[f"system-{index}"] = entry(f"system-{index}", plugin)
    for index, plugin in enumerate(history_plugins):
        found[f"history-{index}"] = entry(f"history-{index}", plugin)
    for index, plugin in enumerate(finish_plugins):
        found[f"finish-{index}"] = entry(f"finish-{index}", plugin)
    for key, plugin in (extra_plugins or {}).items():
        found[key] = entry(key, plugin)
    app = AppConfig(
        plugin_config={"agent-loop": dict(loop_config or {}), **(plugin_config or {})}
    )
    plan = solve(list(found), found, app, "p")
    outcome = TurnOutcome(Session(id="t", cwd=session_cwd), events, None)
    outcome.session.messages.extend(session_messages)
    outcome.session.usage_anchor_from = usage_anchor_from
    outcome.session.append(Message.human("hi"))
    outcome.session.messages.extend(history_seed)
    bus = bus if bus is not None else EventBus()

    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        run_turn = cast(Any, loop).run_turn
        try:
            if context_window is None:
                await run_turn(
                    ctx,
                    outcome.session,
                    model=ScriptedModel(),
                    spec=ModelSpec(id="scripted"),
                )
            else:
                await run_turn(
                    ctx,
                    outcome.session,
                    model=ScriptedModel(),
                    spec=ModelSpec(id="scripted"),
                    context_window=context_window,
                )
        except anyio.get_cancelled_exc_class():
            raise
        except BaseException as exc:
            outcome.failure = exc
        await bus.drain()
    return outcome


def settled(detail: Mapping[str, str] | None) -> dict[str, str] | None:
    """``detail`` without its volatile keys: the loop times executed calls and
    stamps the model on a committed finish, so a finish detail stays
    shape-stable for exact comparison."""
    if detail is None:
        return None
    return {
        key: value
        for key, value in detail.items()
        if key not in ("duration", "model")
    }


class BaseSystem(Plugin):
    """A ``system_context`` contributor: one fixed fragment."""

    provides = ()

    async def setup(self, ctx):
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)

    @hookimpl
    def system_context(self, root, session):
        return "BASE RULES"


class ExtraSystem(Plugin):
    """A second contributor, declining or contributing per construction; it
    declares the spec too, like any independent contributor would."""

    provides = ()
    fragment: ClassVar[str | None] = None

    async def setup(self, ctx):
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)

    @hookimpl
    def system_context(self, root, session):
        return ExtraSystem.fragment


class BrokenSystem(Plugin):
    """A contributor that fails: the contract makes that loud, not a decline."""

    provides = ()

    async def setup(self, ctx):
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)

    @hookimpl
    def system_context(self, root, session):
        raise RuntimeError("boom")


async def test_a_broken_system_contributor_fails_the_turn():
    """Failure and decline are different outcomes: a raising contributor
    unwinds the turn before any model call."""
    outcome = await scripted_turn(Message.agent("done"), system_plugins=(BrokenSystem,))

    assert isinstance(outcome.failure, RuntimeError)
    assert ScriptedModel.specs_seen == [], "no model call happens"


class GuidedTools(ThingTools):
    """A tool plugin that explains each of its tools, dropping the lines of
    tools absent from the effective toolset."""

    @hookimpl
    def tool_guidance(self, tools: Collection[str]) -> tuple[str, ...]:
        return tuple(
            line
            for name, line in (("read_thing", "use read_thing"), ("write_thing", "use write_thing"))
            if name in tools
        )


async def test_tool_guidance_joins_the_system_prompt():
    """A tool plugin's guidance lands under one heading after the context
    fragments; a toolset without guidance adds nothing."""
    await scripted_turn(
        Message.agent("ok"), tool_plugin=GuidedTools, system_plugins=(BaseSystem,)
    )
    system = ScriptedModel.specs_seen[-1].system or ""
    assert "BASE RULES" in system
    assert system.endswith("# tool guidance\n\nuse read_thing\nuse write_thing")

    await scripted_turn(
        Message.agent("ok"), tool_plugin=ThingTools, system_plugins=(BaseSystem,)
    )
    assert "# tool guidance" not in (ScriptedModel.specs_seen[-1].system or "")


async def test_tool_guidance_drops_excluded_tools():
    """A tool plugin sees the effective tool names, so the guidance naming an
    excluded tool is dropped while the remaining tools' guidance stays."""
    await scripted_turn(
        Message.agent("ok"),
        tool_plugin=GuidedTools,
        system_plugins=(BaseSystem,),
        loop_config={"tools_exclude": ["write_thing"]},
    )

    system = ScriptedModel.specs_seen[-1].system or ""
    assert system.endswith("# tool guidance\n\nuse read_thing")
    assert "write_thing" not in system


async def test_tool_guidance_heading_is_omitted_when_all_guided_tools_are_excluded():
    """With every guided tool excluded, no guidance line survives and the
    heading is left out."""
    await scripted_turn(
        Message.agent("ok"),
        tool_plugin=GuidedTools,
        system_plugins=(BaseSystem,),
        loop_config={"tools_exclude": ["read_thing", "write_thing"]},
    )

    assert ScriptedModel.specs_seen[-1].system == "BASE RULES"


async def test_tool_guidance_can_be_switched_off():
    """``tool_guidance: false`` leaves the contributed lines out of the prompt;
    the fragments themselves still join."""
    await scripted_turn(
        Message.agent("ok"),
        tool_plugin=GuidedTools,
        system_plugins=(BaseSystem,),
        loop_config={"tool_guidance": False},
    )

    system = ScriptedModel.specs_seen[-1].system or ""
    assert system == "BASE RULES"


async def test_an_excluded_tool_is_absent_from_every_rounds_toolset():
    """``tools_exclude`` filters the aggregated toolset by name: the removed
    tool's schema never reaches the model, while the rest stay."""
    await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
        loop_config={"tools_exclude": ["write_thing"]},
    )

    assert len(ScriptedModel.tools_seen) == 2
    for tools in ScriptedModel.tools_seen:
        assert {tool.name for tool in tools or ()} == {"read_thing"}


async def test_a_call_to_an_excluded_tool_answers_as_an_unknown_tool():
    """The filter is the only door: a ledger call naming the removed tool
    resolves to nothing and gets the loop's unknown-tool result."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing"),)),
        Message.agent("done"),
        loop_config={"tools_exclude": ["write_thing"]},
    )

    assert outcome.session.messages[2].content == "(unknown tool: write_thing)"
    assert WriteTool.ran_with == []
    assert outcome.session.messages[-1].content == "done"


async def test_unknown_excluded_names_are_ignored():
    """A profile may name a tool the current assembly never contributes; that
    is not an error, and it removes nothing."""
    await scripted_turn(
        Message.agent("ok"),
        loop_config={"tools_exclude": ["no_such_tool"]},
    )

    [tools] = ScriptedModel.tools_seen
    assert {tool.name for tool in tools or ()} == {"read_thing", "write_thing"}


async def test_the_tools_listing_names_the_tools_the_model_may_call():
    """``/tools`` lists the effective toolset: the loop owns it, so a tool
    the profile excluded does not appear -- the model cannot call it."""
    app = AppConfig(plugin_config={"agent-loop": {"tools_exclude": ["write_thing"]}})
    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        "thing-tools": entry("thing-tools", ThingTools),
        "agent-commands": entry("agent-commands", BuiltinCommands),
    }
    async with assembly(plan_from(found, config=app), config=app) as (ctx, asm):
        await asm.setup_all()
        [command] = [
            command
            for batch in ctx.hook.commands()
            for command in batch
            if command.name == "tools"
        ]
        listing = await command.run(ctx, "")

    assert listing is not None
    assert "write_thing" not in listing
    assert "read_thing" in listing


async def test_the_system_prompt_reaches_every_model_call_of_the_turn():
    """The loop joins the ``system_context`` fragments into the spec it hands
    the provider -- every round of the turn, not only the first."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
        system_plugins=(BaseSystem,),
    )

    assert outcome.failure is None
    assert [spec.system for spec in ScriptedModel.specs_seen] == ["BASE RULES"] * 2


async def test_system_fragments_join_with_a_blank_line():
    """Two contributors compose: both fragments ride, one blank line apart."""
    ExtraSystem.fragment = "EXTRA RULES"
    try:
        await scripted_turn(Message.agent("done"), system_plugins=(BaseSystem, ExtraSystem))
    finally:
        ExtraSystem.fragment = None

    [spec] = ScriptedModel.specs_seen
    assert set(spec.system.split("\n\n")) == {"BASE RULES", "EXTRA RULES"}


class RootSpy(BaseSystem):
    """A ``system_context`` contributor recording the ``root`` it is handed,
    so a test can assert which tree the prompt was composed from."""

    roots: ClassVar[list[Path]] = []

    @hookimpl
    def system_context(self, root, session):
        RootSpy.roots.append(root)
        return "BASE RULES"


async def test_system_context_receives_the_session_root_not_the_assembly_root(
    tmp_path, monkeypatch
):
    """A session whose ``cwd`` differs from the assembly root gets its project
    guidance from ``session.cwd`` -- the same tree its tools and command rules
    resolve against."""
    project = tmp_path / "project"
    launcher = tmp_path / "launcher"
    project.mkdir()
    launcher.mkdir()
    monkeypatch.chdir(launcher)
    RootSpy.roots = []

    outcome = await scripted_turn(
        Message.agent("done"),
        system_plugins=(RootSpy,),
        session_cwd=str(project),
    )

    assert outcome.failure is None
    assert RootSpy.roots == [project.resolve()]


async def test_a_declining_system_contributor_leaves_no_system_prompt():
    """``None`` contributes nothing; with only a decline the spec is the
    driver's, untouched."""
    ExtraSystem.fragment = None
    await scripted_turn(Message.agent("done"), system_plugins=(ExtraSystem,))

    assert ScriptedModel.specs_seen == [ModelSpec(id="scripted")]


NOTE = "[project memory]\n- use pytest"


class HistoryNote(Plugin):
    """A ``history_messages`` contributor: one context message, or two copies
    when ``twice`` is set -- the idempotence probe."""

    provides = ()
    twice: ClassVar[bool] = False

    async def setup(self, ctx):
        ctx.register_hookspecs(HistorySpec)
        ctx.register_hooks(self)

    @hookimpl
    def history_messages(self, session, spec):
        message = Message.context(NOTE)
        return [message, message] if type(self).twice else [message]


class BadHistory(Plugin):
    """A registration the loop must refuse: the class says which."""

    provides = ()
    message: ClassVar[Message] = Message.agent("not history")

    async def setup(self, ctx):
        ctx.register_hookspecs(HistorySpec)
        ctx.register_hooks(self)

    @hookimpl
    def history_messages(self, session, spec):
        return [type(self).message]


async def test_registered_history_follows_the_turns_request():
    """A contributor's message enters the ledger after the request the turn
    answers: the tail is the only insert the session store's delta cursor can
    land without replaying an older message. The event audits the registration
    with counts, and provenance says an agent authored it."""
    outcome = await scripted_turn(Message.agent("done"), history_plugins=(HistoryNote,))

    assert [(m.role, m.text, m.provenance) for m in outcome.session.messages] == [
        ("user", "hi", Provenance.HUMAN),
        ("user", NOTE, Provenance.AGENT),
        ("assistant", "done", Provenance.AGENT),
    ]
    assert ScriptedModel.messages_seen[0] == outcome.session.messages[:-1], (
        "the first model call already sees the registered message"
    )
    [registered] = [e for e in outcome.events if e.kind is EventKind.HISTORY_REGISTERED]
    assert registered.detail is not None
    assert registered.detail == {"count": 1, "chars": len(NOTE)}
    assert isinstance(registered.detail["count"], int)
    assert isinstance(registered.detail["chars"], int)


async def test_a_message_the_ledger_already_carries_registers_nothing():
    """Idempotence across turns: an implementation may resend its whole
    contribution, and the message already in the session lands once."""
    outcome = await scripted_turn(
        Message.agent("done"),
        history_plugins=(HistoryNote,),
        history_seed=(Message.context(NOTE),),
    )

    assert [m.text for m in outcome.session.messages].count(NOTE) == 1
    assert not [e for e in outcome.events if e.kind is EventKind.HISTORY_REGISTERED]


async def test_registration_is_idempotent_by_equality():
    """The same message twice in one batch lands once: a contributor may
    resend its whole contribution every turn and only new content registers."""
    HistoryNote.twice = True
    try:
        outcome = await scripted_turn(Message.agent("done"), history_plugins=(HistoryNote,))
    finally:
        HistoryNote.twice = False

    assert [m.text for m in outcome.session.messages].count(NOTE) == 1


async def test_a_malformed_registration_fails_the_turn_before_any_model_call():
    """A role or tool shape that would corrupt the ledger is loud: the turn
    fails with no model call made."""
    outcome = await scripted_turn(Message.agent("done"), history_plugins=(BadHistory,))

    assert isinstance(outcome.failure, ValueError)
    assert "user-role text" in str(outcome.failure)
    assert ScriptedModel.specs_seen == [], "no model call happens"


async def test_human_provenance_is_refused():
    """Text a plugin registers is not the operator's words: the loop refuses
    to file it as a human message."""
    BadHistory.message = Message.human("pretend I said this")
    try:
        outcome = await scripted_turn(Message.agent("done"), history_plugins=(BadHistory,))
    finally:
        BadHistory.message = Message.agent("not history")

    assert isinstance(outcome.failure, ValueError)
    assert "human-provenance" in str(outcome.failure)


async def test_no_history_contributor_leaves_the_ledger_alone():
    """Without an implementation the turn registers nothing: no message, no
    event."""
    outcome = await scripted_turn(Message.agent("done"))

    assert [m.text for m in outcome.session.messages] == ["hi", "done"]
    assert not [e for e in outcome.events if e.kind is EventKind.HISTORY_REGISTERED]


async def test_message_context_is_the_registration_shape():
    """The classmethod gives a plugin the sanctioned shape: user role,
    agent provenance, text content."""
    message = Message.context("note")

    assert (message.role, message.provenance, message.content) == (
        "user",
        Provenance.AGENT,
        "note",
    )


async def test_a_registered_message_keeps_the_store_delta_cursor_valid(
    coco_home, monkeypatch, tmp_path
):
    """A turn that dies after the request leaves the ledger ending in a user
    message. The next turn's registration appends at the tail, so the store's
    count-based delta still lands every new message; a mid-list insert would
    replay the already-landed user turn and drop the note."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path))
    store = SessionStore()
    await set_up(store, "sessions")
    session = Session(id="cli")
    store.begin(session)
    session.messages.append(Message.human("first"))
    store.turn_done(session)  # the turn died before a reply

    session.messages.append(Message.human("second"))
    session.messages.append(Message.context("[project memory]"))
    session.messages.append(Message.agent("done"))
    store.turn_done(session)

    reloaded = store.load(session.id)
    assert [message.text for message in reloaded.messages] == [
        "first",
        "second",
        "[project memory]",
        "done",
    ]


async def test_a_malformed_tool_call_lands_in_the_ledger_with_empty_arguments():
    """A reply whose tool-call arguments are not a JSON object is refused as
    invalid arguments, but the assistant message must stay replayable: the
    call lands with empty arguments so the provider converters accept the
    next turn's replay of the ledger."""
    outcome = await scripted_turn(
        Message.agent(
            "", tool_calls=(ToolCall(id="t1", name="read_thing", arguments="not json"),)
        ),
        Message.agent("done"),
    )

    messages = outcome.session.messages
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    [call] = messages[1].tool_calls
    assert call.arguments == "{}", "the malformed arguments must not land verbatim"
    assert messages[2].text.startswith("(invalid arguments")
    assert messages[3].text == "done"
    assert outcome.failure is None
    # The next model call replays the sanitized ledger.
    replayed = ScriptedModel.messages_seen[1][1].tool_calls[0]
    assert replayed.arguments == "{}"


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
    assert ScriptedModel.specs_seen == [ModelSpec(id="scripted")] * 2, (
        "the driver's spec reaches every model call unchanged"
    )
    assert ThingTool.ran_with == [{"x": 1}]
    assert [(e.kind, settled(e.detail)) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t"}),
        # The tool-only round finishes before the call it belongs to starts.
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
        (EventKind.TOOL_STARTED, {"call": "t1", "tool": "read_thing", "args": '{"x": 1}'}),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "read_thing", "result": "the content"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]
    [finish] = [e for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finish.detail is not None
    assert float(finish.detail["duration"]) >= 0.0, "the executed call is timed"
    assert ScriptedModel.on_delta_seen == [True, True], "every model call gets a sink"
    assert len({e.trace_id for e in outcome.events}) == 1, "the turn is one causal chain"


async def test_tool_hooks_receive_the_turn_context():
    """A contributor that declares ``session`` and ``spec`` is handed the
    turn's conversation and resolved model -- on the tools hook and on the
    guidance hook -- so it can specialize its contribution on either."""
    ContextTools.contexts = []

    outcome = await scripted_turn(Message.agent("done"), tool_plugin=ContextTools)

    assert ContextTools.contexts == [
        ("tools", "t", "scripted"),
        ("guidance", "t", "scripted"),
        ("tools", "t", "scripted"),
    ]
    assert "use it on scripted" in (ScriptedModel.specs_seen[0].system or "")
    assert outcome.session.messages[-1].text == "done"


async def test_tools_aggregate_context_aware_and_zero_argument_implementations():
    """The loop's call passes the context to every implementation; a
    zero-argument contributor still lands in the aggregation, because pluggy
    hands each implementation only the arguments it declares."""
    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        "context-tools": entry("context-tools", ContextTools),
        "plain-tools": entry("plain-tools", ThingTools),
    }
    plan = solve(list(found), found, AppConfig(), TEST_PROFILE)

    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        tools = list(
            ctx.hook.tools(session=Session(id="s"), spec=ModelSpec(id="m"))
        )

    assert {tool.name for batch in tools for tool in batch} == {
        "ctx_thing",
        "read_thing",
        "write_thing",
    }


async def test_the_turn_snapshot_sums_the_tokens_every_call_reported():
    """The snapshot carries the turn's cumulative accounting: the main call,
    the discarded incomplete-reply retry and every later call, so a cost guard
    reads the whole spend rather than the surviving reply's."""
    outcome = await scripted_turn(
        replace(
            Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
            usage={"input_tokens": 5, "output_tokens": 1},
        ),
        replace(
            Message.agent(""),
            finish_reason="stop",
            usage={"input_tokens": 7, "output_tokens": 2},
        ),
        replace(
            Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
            usage={"input_tokens": 11, "output_tokens": 3},
        ),
        Message.agent("done"),
        guard=RecordingGuard,
    )

    assert outcome.failure is None
    first, second = RecordingGuard.snapshots
    assert (first.input_tokens, first.output_tokens) == (5, 1)
    assert (second.input_tokens, second.output_tokens) == (23, 6), (
        "the discarded incomplete retry's accounting is counted too"
    )


async def test_a_call_without_usage_contributes_zero_tokens():
    await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
        guard=RecordingGuard,
    )

    [snapshot] = RecordingGuard.snapshots
    assert (snapshot.input_tokens, snapshot.output_tokens) == (0, 0)


async def test_the_capilogue_reports_each_reply_to_the_token_accountant():
    """The capilogue owns its two model calls, so it hands each returned reply
    to the caller's accountant; the close and its strict-final retry both
    count."""

    class WrapModel:
        async def complete(self, messages, *, spec, tools=(), on_delta=None):
            return replace(
                Message.agent("wrapping up"),
                usage={"input_tokens": 3, "output_tokens": 4},
            )

    loop = AgentLoop()
    reported: list[Message] = []
    recorder = SimpleNamespace(emit=lambda event: None)

    text = await loop._capilogue(
        cast(Context, recorder),
        Session(id="t"),
        WrapModel(),
        ModelSpec(id="m"),
        base=Session(id="t"),
        on_reply=reported.append,
    )

    assert text == "wrapping up"
    assert [message.usage for message in reported] == [
        {"input_tokens": 3, "output_tokens": 4}
    ]


async def test_a_rejected_finish_never_lands_and_the_gate_is_asked_again():
    """A gate rejection is a transaction: the candidate emits no
    ``ASSISTANT_FINISHED`` and never reaches the ledger, its corrective text
    rides the next call only, and the reply that passes commits."""
    FinishReview.corrections = ["quote the source"]
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("an answer"),
        Message.agent("an answer with a source"),
        finish_plugins=(FinishReview,),
        loop_config={"finish_retries": 2},
    )

    assert [m.text for m in outcome.session.messages] == [
        "hi",
        "an answer with a source",
    ]
    assert FinishReview.seen == [
        ("t", "scripted", "an answer"),
        ("t", "scripted", "an answer with a source"),
    ]
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": "quote the source", "reason": "finish_gate"}]
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [{"reason": "finish_gate", "attempt": "1"}]
    assert ScriptedModel.messages_seen[1][-1].text == "quote the source"
    finishes = [
        e.detail for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED
    ]
    assert finishes == [{"reply": "an answer with a source", "model": "scripted"}], (
        "the rejected reply emits no finish"
    )


async def test_a_finish_gate_rejection_is_capped_by_finish_retries():
    """The budget bounds the corrective calls; once it is spent the gate is
    not consulted again and the reply commits anyway, so the gate cannot hold
    the turn."""
    FinishReview.corrections = ["still no", "still no"]
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("first"),
        Message.agent("second"),
        Message.agent("unused"),
        finish_plugins=(FinishReview,),
        loop_config={"finish_retries": 1},
    )

    assert len(ScriptedModel.messages_seen) == 2, "one corrective call, then accept"
    assert outcome.session.messages[-1].text == "second"
    assert FinishReview.seen == [("t", "scripted", "first")], (
        "a spent budget does not consult the gate again"
    )
    retries = [e.detail for e in outcome.events if e.kind is EventKind.RETRY]
    assert retries == [{"reason": "finish_gate", "attempt": "1"}]


async def test_a_committed_tool_round_re_arms_the_finish_gate():
    """The budget is per attempt pair, not per turn: a committed round arms
    the gate again, so a later candidate still earns its corrective call."""
    FinishReview.corrections = ["fix one", "fix two"]
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("bad one"),
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("bad two"),
        Message.agent("good"),
        finish_plugins=(FinishReview,),
        loop_config={"finish_retries": 1},
    )

    assert outcome.session.messages[-1].text == "good"
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [
        {"text": "fix one", "reason": "finish_gate"},
        {"text": "fix two", "reason": "finish_gate"},
    ]
    assert [m.text for m in outcome.session.messages].count("bad one") == 0
    assert [m.text for m in outcome.session.messages].count("bad two") == 0


async def test_a_broken_finish_gate_reports_and_accepts_the_reply():
    """A gate that raises is fail-open: the reply commits, and the failure
    lands as an ``ERROR`` with category ``finish_gate`` -- never as a
    correction."""
    FinishReview.corrections = []
    FinishReview.raises = True
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("answer"), finish_plugins=(FinishReview,)
    )
    FinishReview.raises = False

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "answer"
    errors = [e.detail for e in outcome.events if e.kind is EventKind.ERROR]
    assert errors == [
        {
            "category": "finish_gate",
            "text": "(finish review unavailable: broken gate)",
        }
    ]
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


async def test_finish_retries_zero_skips_the_gate():
    """``0`` disables the review: the gate is never asked and every reply
    commits as it did before the extension point existed."""
    FinishReview.corrections = ["no"]
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("answer"),
        finish_plugins=(FinishReview,),
        loop_config={"finish_retries": 0},
    )

    assert FinishReview.seen == []
    assert outcome.session.messages[-1].text == "answer"


async def test_a_finish_rejection_restarts_the_strict_final_pass():
    """A rejected answer leaves the replacement a fresh candidate: with
    ``strict_final_answer`` on, the new answer earns its own bare-form
    correction even though the rejected one already spent the pass."""
    FinishReview.corrections = ["cite the source"]
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("first\nsecond"),
        Message.agent("terse"),
        Message.agent("third\nfourth"),
        Message.agent("final"),
        finish_plugins=(FinishReview,),
        loop_config={"strict_final_answer": True},
    )

    assert outcome.session.messages[-1].text == "final"
    reasons = [
        e.detail.get("reason")
        for e in outcome.events
        if e.kind is EventKind.CORRECTION and e.detail
    ]
    assert reasons == [
        "final_answer_multiline",
        "finish_gate",
        "final_answer_multiline",
    ]


async def test_a_committed_tool_round_restarts_the_strict_final_pass():
    """A tool round from a strict corrective call is progress: the pass
    re-arms, so a later wrapped candidate earns its own bare-form correction
    and the bare answer commits."""
    outcome = await scripted_turn(
        Message.agent("first\nsecond"),
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("third\nfourth"),
        Message.agent("final"),
        loop_config={"strict_final_answer": True},
    )

    assert outcome.session.messages[-1].text == "final"
    reasons = [
        e.detail.get("reason")
        for e in outcome.events
        if e.kind is EventKind.CORRECTION and e.detail
    ]
    assert reasons == ["final_answer_multiline", "final_answer_multiline"]


async def test_the_capilogue_close_is_offered_to_the_finish_gate():
    """A turn that spends its round budget closes with one tool-less call; the
    closing answer is offered to the gate with ``closing=True`` and commits
    when the gate declines."""
    FinishReview.corrections = [None]
    FinishReview.seen = []
    FinishReview.closing_seen = []

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
        Message.agent("closing"),
        finish_plugins=(FinishReview,),
        loop_config={"max_rounds": 1},
    )

    assert FinishReview.seen == [("t", "scripted", "closing")]
    assert FinishReview.closing_seen == [True]
    assert outcome.session.messages[-1].text == "closing"


async def test_a_rejected_closing_reply_lands_the_marker():
    """A closing correction rejects the close: the reply never lands, the turn
    closes on its marker, one empty finish and a ``review_rejected`` rollback
    record the verdict, and no repair call follows."""
    FinishReview.corrections = ["the file is still too large"]
    FinishReview.seen = []
    FinishReview.closing_seen = []

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
        Message.agent("closing"),
        finish_plugins=(FinishReview,),
        loop_config={"max_rounds": 1},
    )

    assert FinishReview.closing_seen == [True]
    assert "closing" not in [m.text for m in outcome.session.messages]
    assert outcome.session.messages[-1].text == "(round limit reached)"
    assert [e.detail for e in outcome.events if e.kind is EventKind.ROLLBACK] == [
        {"reason": "review_rejected"}
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert [e.detail for e in finishes if e.detail == {"reply": ""}] == [
        {"reply": ""}
    ], "one empty finish closes the rejected close"
    assert len(ScriptedModel.messages_seen) == 3, "the close is not retried"
    turn = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert turn and turn[-1].detail == {"reply": "(round limit reached)"}


async def test_a_broken_closing_gate_fails_open():
    """A closing gate that raises is reported as ``finish_gate`` and the close
    commits -- fail-open, like any other gate failure."""
    FinishReview.raises = True
    FinishReview.seen = []
    FinishReview.closing_seen = []
    try:
        outcome = await scripted_turn(
            Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
            Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
            Message.agent("closing"),
            finish_plugins=(FinishReview,),
            loop_config={"max_rounds": 1},
        )
    finally:
        FinishReview.raises = False

    assert FinishReview.closing_seen == [True]
    assert outcome.session.messages[-1].text == "closing"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [(e.detail or {}).get("category") for e in errors] == ["finish_gate"]
    assert not [e for e in outcome.events if e.kind is EventKind.ROLLBACK]


async def test_a_normal_finish_gate_consultation_is_not_closing():
    """The ordinary tool-less reply is judged with ``closing=False``; a decline
    commits it as usual."""
    FinishReview.corrections = [None]
    FinishReview.seen = []
    FinishReview.closing_seen = []

    outcome = await scripted_turn(
        Message.agent("answer"), finish_plugins=(FinishReview,)
    )

    assert FinishReview.seen == [("t", "scripted", "answer")]
    assert FinishReview.closing_seen == [False]
    assert outcome.session.messages[-1].text == "answer"


async def test_finish_retries_zero_skips_the_closing_review():
    """``finish_retries: 0`` disables the gate, the capilogue's close
    included."""
    FinishReview.corrections = ["no"]
    FinishReview.seen = []
    FinishReview.closing_seen = []

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
        Message.agent("closing"),
        finish_plugins=(FinishReview,),
        loop_config={"max_rounds": 1, "finish_retries": 0},
    )

    assert FinishReview.closing_seen == []
    assert outcome.session.messages[-1].text == "closing"


async def test_a_subset_finish_gate_still_rejects_a_close():
    """A gate declaring only ``reply`` is still consulted for the close; its
    correction rejects the reply and the marker lands."""
    RejectsFinish.seen = []

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("", tool_calls=(ToolCall(id="t2", name="read_thing"),)),
        Message.agent("closing"),
        finish_plugins=(RejectsFinish,),
        loop_config={"max_rounds": 1},
    )

    assert RejectsFinish.seen == ["closing"]
    assert "closing" not in [m.text for m in outcome.session.messages]
    assert outcome.session.messages[-1].text == "(round limit reached)"
    rollbacks = [e.detail for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert rollbacks == [{"reason": "review_rejected"}]


async def test_an_empty_finish_answer_declines():
    """An empty string is a decline, not a correction: the reply commits and
    nothing rides the next call."""
    FinishReview.corrections = [""]
    FinishReview.seen = []

    outcome = await scripted_turn(
        Message.agent("answer"), finish_plugins=(FinishReview,)
    )

    assert FinishReview.seen == [("t", "scripted", "answer")]
    assert outcome.session.messages[-1].text == "answer"
    assert not [e for e in outcome.events if e.kind is EventKind.CORRECTION]


async def test_the_first_finish_gate_answer_wins():
    """Implementations are awaited in delivery order and the first non-None
    answer wins: a declining gate moves the review on, and the answering
    gate's correction rides the next call."""
    FinishReview.corrections = ["fix it"]
    FinishReview.seen = []
    DeclinesFinish.seen = []

    outcome = await scripted_turn(
        Message.agent("first"),
        Message.agent("second"),
        finish_plugins=(FinishReview, DeclinesFinish),
        loop_config={"finish_retries": 2},
    )

    assert DeclinesFinish.seen == ["first", "second"]
    assert FinishReview.seen == [
        ("t", "scripted", "first"),
        ("t", "scripted", "second"),
    ]
    corrections = [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION]
    assert corrections == [{"text": "fix it", "reason": "finish_gate"}]
    assert outcome.session.messages[-1].text == "second"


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
    assert "duration" not in finished[0].detail, "a refusal never ran, so there is nothing to time"
    assert [e.kind for e in outcome.events] == [
        EventKind.TURN_STARTED,
        EventKind.ASSISTANT_FINISHED,
        EventKind.TOOL_STARTED,
        EventKind.TOOL_FINISHED,
        EventKind.ASSISTANT_FINISHED,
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

    assert StubSeat.asked == [("read_thing", "read_thing · x=1")]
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

    assert StubSeat.asked == [("read_thing", "read_thing · x=1")]
    assert ThingTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"
    assert outcome.session.messages[-1].content == "done"
    reviews = [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert [e.detail for e in reviews] == [
        {"call": "t1", "text": "approval required: read_thing"},
        {"call": "t1", "text": "(denied by operator)"},
    ], "the gate path leaves a consultation line and a denial line"


async def test_an_ask_policy_refusal_with_a_note_reaches_the_model():
    """The operator's note on a denial rides the tool result the model reads
    next, inside the same ``(denied`` refusal wrapper."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"read_thing": "ask"}},
        gate=True,
        gate_answer=False,
        gate_note="use the read_file tool",
    )

    assert StubSeat.asked == [("read_thing", "read_thing · x=1")]
    assert ThingTool.ran_with == []
    assert outcome.session.messages[2].content == (
        "(denied by operator: use the read_file tool)"
    )
    assert ScriptedModel.messages_seen[1][-1].content == (
        "(denied by operator: use the read_file tool)"
    )
    assert outcome.session.messages[-1].content == "done"
    reviews = [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert [e.detail for e in reviews] == [
        {"call": "t1", "text": "approval required: read_thing"},
        {"call": "t1", "text": "(denied by operator: use the read_file tool)"},
    ]


async def test_a_builtin_allow_rule_runs_the_command_without_review_or_gate(monkeypatch: pytest.MonkeyPatch):
    """``ls -la`` sits in the built-in inspection set: it executes with no
    reviewer round-trip and no gate ask -- the rule is the approval, and one
    REVIEW line names it."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "ls -la"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
    )

    assert CommandTool.ran_with == [{"command": "ls -la"}]
    assert StubSeat.asked == []
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by rule ls:*"}]


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        ("pyright .", "pyright:*"),
        ("mypy pkg/", "mypy:*"),
        ("pylint src", "pylint:*"),
        ("flake8 app.py", "flake8:*"),
        ("uv run pyright .", "uv run pyright:*"),
        ("uv run mypy pkg/", "uv run mypy:*"),
        ("uv run pylint src", "uv run pylint:*"),
        ("uv run flake8 app.py", "uv run flake8:*"),
    ],
)
async def test_the_type_checkers_join_the_built_in_allow_set(command: str, rule: str) -> None:
    """pyright, mypy, pylint and flake8 -- bare and under ``uv run`` -- join
    the built-in inspection set: each executes with no gate ask and one
    REVIEW line naming the rule. Convenience, not a boundary: ``pylint
    --init-hook`` executes code, so the review and the gate stay the fence."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments=json.dumps({"command": command})),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
    )

    assert CommandTool.ran_with == [{"command": command}]
    assert StubSeat.asked == []
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": f"allowed by rule {rule}"}]


async def test_python_dash_m_matches_the_rules_by_its_tool():
    """``python -m pytest -q`` matches as ``pytest -q``: a configured
    ``pytest:*`` head admits it. ``uv run python -m pytest -q`` matches as
    ``uv run pytest -q``: the built-in ``uv run pytest:*`` head admits it.
    The REVIEW line names the rule; the command that runs is the one the
    model wrote."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "python -m pytest -q"}'),)),
        Message.agent("done"),
        loop_config={"allow": ["pytest:*"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "python -m pytest -q"}]
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by rule pytest:*"}]

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "uv run python -m pytest -q"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "uv run python -m pytest -q"}]
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by rule uv run pytest:*"}]


async def test_a_deny_on_the_launcher_still_refuses_python_dash_m():
    """``deny: python:*`` matches the raw form, so it still refuses ``python
    -m pytest``; deny runs before any allow view."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "python -m pytest"}'),)),
        Message.agent("done"),
        loop_config={"allow": ["pytest:*"], "deny": ["python:*"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied: run_command by rule python:*)"


async def test_a_deny_on_the_tool_now_refuses_python_dash_m():
    """``deny: pytest:*`` matches the module form, so ``python -m pytest`` is
    refused where only the bare head used to be."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "python -m pytest"}'),)),
        Message.agent("done"),
        loop_config={"deny": ["pytest:*"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied: run_command by rule pytest:*)"


async def test_an_allow_on_the_launcher_still_admits_python_dash_m():
    """``allow: python:*`` matches the raw form: ``python -m pytest`` stays
    admitted through the launcher head."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "python -m pytest"}'),)),
        Message.agent("done"),
        loop_config={"allow": ["python:*"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "python -m pytest"}]
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by rule python:*"}]


async def test_an_unlisted_module_walks_the_normal_path():
    """``python -m x``: no rule speaks for ``x`` in either view, so the call
    walks the normal path -- the gate decides, and the operator's no is the
    result."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "python -m x"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · python -m x")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_review_line_still_clips_at_the_identification_width():
    """REVIEW texts keep the subscriber clip while tool arguments keep more:
    the REVIEW line names the call, it does not carry its payload."""
    long_reason = "the project policy says so: " + "r" * 220
    RuleHook.calls = []
    RuleHook.verdict = ToolVerdict("allow", long_reason)
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make world"}'),)),
        Message.agent("done"),
        system_plugins=(RuleHook,),
        tool_plugin=CommandTools,
    )

    [review] = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert review is not None
    assert review["text"] == f"allowed by hook: {long_reason}"[:200] + "…(clipped)"


async def test_a_deny_rule_refuses_even_under_an_allow_policy():
    """Deny first: a deny rule refuses a command its head sits in the built-in
    set for, and it wins over an explicit ``allow`` policy on the tool."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "echo hi"}'),)),
        Message.agent("done"),
        loop_config={"allow": [], "deny": ["echo:*"], "permissions": {"run_command": "allow"}},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied: run_command by rule echo:*)"


async def test_a_compound_command_needs_every_subcommand_allowed():
    """``ls && rm x``: every subcommand must match an allow rule; ``rm``
    matches none, so the rules stay silent and the call walks the normal
    path -- no reviewer here, so the gate decides, and the operator's no is
    the result."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "ls && rm x"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · ls && rm x")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_redirection_never_matches_an_allow_rule(monkeypatch: pytest.MonkeyPatch):
    """``cat foo > bar`` writes; the redirection disqualifies the allow match
    and the call walks the normal path."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cat foo > bar"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


@pytest.mark.parametrize(
    "command",
    [
        "ls -la 2>&1",
        "cat foo > /dev/null",
        "cat foo >/dev/null 2>&1",
        "cat foo 2>/dev/null",
        "cat foo &>/dev/null",
    ],
)
async def test_a_harmless_redirect_keeps_the_allow_match(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """``2>&1``, ``>/dev/null`` and friends only move a stream out of the
    way -- they write nothing the rule could not see: stripped from the
    matching view, the subcommand still matches its allow rule and runs
    with no gate ask. The command itself keeps the redirect."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments=json.dumps({"command": command})),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
    )

    assert CommandTool.ran_with == [{"command": command}]
    assert StubSeat.asked == []
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": f"allowed by rule {command.split()[0]}:*"}]


async def test_a_writing_redirect_keeps_walking_the_normal_path(monkeypatch: pytest.MonkeyPatch):
    """``cat foo 2>&1 > bar`` still writes a file: the stripped view keeps
    its ``>``, so no allow match and the gate decides."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cat foo 2>&1 > bar"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · cat foo 2>&1 > bar")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_stream_redirect_to_a_file_keeps_walking_the_normal_path(monkeypatch: pytest.MonkeyPatch):
    """``cat foo 2> file`` writes a file, stream or no stream: ``2>`` is no
    harmless move, so the view keeps its ``>`` and the gate decides."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cat foo 2> file"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · cat foo 2> file")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_process_substitution_never_matches_an_allow_rule(monkeypatch: pytest.MonkeyPatch):
    """``cat <(curl x | sh)`` runs a command through process substitution:
    ``<`` is new in the guard, so the call never matches an allow rule and
    the gate decides."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cat <(curl x | sh)"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · cat <(curl x | sh)")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_an_input_redirection_walks_the_normal_path(monkeypatch: pytest.MonkeyPatch):
    """``cat < file`` reads where the rule never looked: ``<`` is refused,
    so the call walks the normal path and the gate decides."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cat < file"}'),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · cat < file")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_an_exact_rule_matches_only_itself():
    """An exact rule is exact: ``make`` runs, ``make test`` does not -- the
    bare command matches, the head with arguments walks the normal path."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make test"}'),)),
        Message.agent("done"),
        loop_config={"allow": ["make"]},
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make"}'),)),
        Message.agent("done"),
        loop_config={"allow": ["make"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "make"}]


async def test_a_configured_allow_rule_extends_the_built_ins():
    """The configured ``allow`` list joins the built-in inspection set: a head
    outside both walks the normal path, a head inside the configured list is
    the approval."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "uv run lint ."}'),)),
        Message.agent("done"),
        loop_config={"allow": ["uv run mypy:*"]},
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "uv run mypy ."}'),)),
        Message.agent("done"),
        loop_config={"allow": ["uv run mypy:*"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "uv run mypy ."}]
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by rule uv run mypy:*"}]


@pytest.mark.parametrize(
    "config",
    [{}, {"builtin_rules": True}],
    ids=["absent", "explicit-true"],
)
async def test_builtin_rules_default_keeps_the_built_ins(
    monkeypatch: pytest.MonkeyPatch, config: dict
) -> None:
    """Without the key -- or with it true -- the built-in inspection set stays
    on: ``ls -la`` is the approval, no gate ask."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "ls -la"}'),)),
        Message.agent("done"),
        loop_config=config,
        tool_plugin=CommandTools,
        gate=True,
    )

    assert CommandTool.ran_with == [{"command": "ls -la"}]
    assert StubSeat.asked == []


async def test_builtin_rules_false_leaves_the_builtin_heads_to_the_gate():
    """``builtin_rules: false`` switches the built-in inspection set off:
    ``ls -la`` matches nothing, so the gate decides."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "ls -la"}'),)),
        Message.agent("done"),
        loop_config={"builtin_rules": False},
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert StubSeat.asked == [("run_command", "run_command · ls -la")]
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_builtin_rules_false_keeps_the_configured_allow():
    """With the built-ins off, a configured ``allow`` rule still approves:
    the switch only removes the inspection set, never the operator's own
    rules."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cat foo"}'),)),
        Message.agent("done"),
        loop_config={"builtin_rules": False, "allow": ["cat:*"]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "cat foo"}]
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by rule cat:*"}]


def test_ansi_c_quoting_does_not_hide_a_chained_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``$'...'`` is one quoted word: the chain after its closing quote
    splits, so the visible ``echo`` head never auto-allows the line, and a
    deny rule on the hidden ``rm`` segment refuses it. When the ANSI-C word
    is the whole command, its allow head still matches."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    loop = AgentLoop()
    loop._shell = "bash"
    loop._allows = ()
    loop._denies = (CommandRule(command="rm:*"),)
    assert loop._command_verdict("echo $'\\''; rm -rf /", cwd=Path.cwd()) == ("deny", "rm:*")
    loop._denies = ()
    assert loop._command_verdict("echo $'\\''; rm -rf /", cwd=Path.cwd()) is None
    assert loop._command_verdict("echo $'\\''", cwd=Path.cwd()) == ("allow", "echo:*")
    assert loop._command_verdict("echo $'it\\'s; x'", cwd=Path.cwd()) == ("allow", "echo:*")


def test_a_quote_inside_a_substitution_does_not_hide_a_chained_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``$(...)`` body is scanned as its own quote context: a quote inside
    it does not close the surrounding double-quoted span, so the ``;`` after
    the span starts a new subcommand, the hidden ``rm`` meets the deny rule,
    and the visible ``echo`` never auto-allows the line."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    command = 'echo "$(printf "%s" "\'")" ; rm -rf /'
    loop = AgentLoop()
    loop._shell = "bash"
    loop._allows = ()
    loop._denies = (CommandRule(command="rm:*"),)
    assert loop._command_verdict(command, cwd=Path.cwd()) == ("deny", "rm:*")
    loop._denies = ()
    assert loop._command_verdict(command, cwd=Path.cwd()) is None


def test_a_quote_inside_a_backtick_substitution_does_not_hide_a_chained_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backtick substitution inside double quotes is its own context: a
    quote inside it does not close the surrounding double-quoted span, so
    the ``;`` after the span starts a new subcommand, the hidden ``rm`` meets
    the deny rule, and the visible ``echo`` never auto-allows the line."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    command = 'echo "`echo "\'"`" ; rm -rf /'
    loop = AgentLoop()
    loop._shell = "bash"
    loop._allows = (CommandRule(command="echo:*"),)
    loop._denies = (CommandRule(command="rm:*"),)
    assert loop._command_verdict(command, cwd=Path.cwd()) == ("deny", "rm:*")
    loop._denies = ()
    assert loop._command_verdict(command, cwd=Path.cwd()) is None


@pytest.mark.parametrize(
    "command",
    [
        r"echo \2>&1; rm -rf /",
        r"echo \2>/dev/null; rm -rf /tmp/x",
        r"echo \&>/dev/null; rm -rf /tmp/x",
        r"echo \>/dev/null; rm -rf /tmp/x",
    ],
)
def test_an_escaped_harmless_redirect_does_not_hide_a_chained_command(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """An escaped redirect is shell text, not a stream move: the splitter
    keeps the shell's escape state, so the semicolon still starts a new
    subcommand, the hidden ``rm`` matches the deny rule, and the visible
    ``echo`` never approves the line."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    loop = AgentLoop()
    loop._shell = "bash"
    loop._allows = ()
    loop._denies = (CommandRule(command="rm:*"),)
    assert loop._command_verdict(command, cwd=Path.cwd()) == ("deny", "rm:*")
    loop._denies = ()
    assert loop._command_verdict(command, cwd=Path.cwd()) is None


def test_a_quoted_redirect_is_text_not_a_stream_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """A redirect inside quotes or behind an escape is ordinary text: it is
    not skipped by the scanner, so the disqualifying operator stays visible."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    loop = AgentLoop()
    loop._shell = "bash"
    loop._allows = ()
    loop._denies = ()
    assert loop._command_verdict('echo "2>&1"', cwd=Path.cwd()) is None
    assert loop._command_verdict("echo '>/dev/null'", cwd=Path.cwd()) is None
    assert loop._command_verdict(r"echo \>&1", cwd=Path.cwd()) is None
    assert loop._command_verdict("cat foo 2>&1", cwd=Path.cwd()) == ("allow", "cat:*")


def _loop_plan(loop_config: Mapping[str, Any]) -> Any:
    """The plan ``scripted_turn`` solves, unassembled: a section the spec
    refuses fails here, before any setup runs."""
    found = {"agent-loop": entry("agent-loop", AgentLoop)}
    return solve(list(found), found, AppConfig(plugin_config={"agent-loop": dict(loop_config)}), "p")


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"strict_final_answer": "yes"}, "$.strict_final_answer"),
        ({"max_rounds": 0}, "$.max_rounds"),
        ({"tool_result_chars": True}, "$.tool_result_chars"),
        ({"reply_tool_calls": 0}, "$.reply_tool_calls"),
        ({"reply_retries": -1}, "$.reply_retries"),
        ({"finish_retries": -1}, "$.finish_retries"),
        ({"permissions": {"x": "maybe"}}, "$.permissions"),
        ({"allow": "ls:*"}, "$.allow"),
        ({"allow": ["ok", 5]}, "$.allow[1]"),
        ({"allow": [{"command": ""}]}, "$.allow[0].command"),
        ({"deny": [{"command": "rm:*", "path": 7}]}, "$.deny[0].path"),
        ({"unknown_key": 1}, "unknown_key"),
    ],
    ids=[
        "bool-as-word",
        "rounds-below-one",
        "bool-as-number",
        "cap-below-one",
        "retries-below-zero",
        "finish-retries-below-zero",
        "policy-outside-the-three",
        "rule-list-as-string",
        "junk-rule-entry",
        "empty-command",
        "path-not-text",
        "unknown-key",
    ],
)
def test_a_loop_section_the_spec_refuses_is_a_configuration_error(section: dict, field: str) -> None:
    """The section converts through ``LoopConfig`` at plan time: a value under
    a constraint, a junk rule entry or an unknown key fails before any setup,
    naming the plugin and the field -- where the old reader silently fell
    back to its default, or dropped the rule."""
    with pytest.raises(ConfigError) as exc:
        _loop_plan(section)

    assert "plugin 'agent-loop' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


class RuleHook(FacadePlugin):
    """A ``command_rule`` double: the scripted verdict answers every consult;
    ``None`` declines; ``failure`` raises like a broken plugin. Records the
    commands it saw."""

    provides = ()

    calls: ClassVar[list[str]] = []
    verdict: ClassVar[ToolVerdict | None] = None
    failure: ClassVar[Exception | None] = None

    async def setup(self, ctx):
        ctx.register_hookspecs(CommandRuleSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def command_rule(self, command: str) -> ToolVerdict | None:
        RuleHook.calls.append(command)
        if RuleHook.failure is not None:
            raise RuleHook.failure
        return RuleHook.verdict


class LeftoverRule(FacadePlugin):
    """A second ``command_rule`` implementation that holds the coroutine it
    hands pluggy, so a test can assert the walk closed the one it never
    awaited. Registered before ``RuleHook``, pluggy delivers it after."""

    provides = ()

    pending: ClassVar[Any] = None
    reached: ClassVar[bool] = False

    async def setup(self, ctx):
        ctx.register_hookspecs(CommandRuleSpec)
        ctx.register_hooks(self)

    async def _answer(self, command: str) -> ToolVerdict | None:
        LeftoverRule.reached = True
        return ToolVerdict("allow", "too late")

    @hookimpl
    @inspect.markcoroutinefunction
    def command_rule(self, command: str):
        LeftoverRule.pending = coroutine = self._answer(command)
        return coroutine


async def test_a_path_scoped_allow_rule_needs_its_directory():
    """``{command: "rm:*", path: "/tmp"}`` admits ``rm`` only inside /tmp:
    ``cd /tmp && rm x`` walks the cd and lands in scope -- the rule is the
    approval; ``rm x`` at the project root is out of scope and walks the
    normal path."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cd /tmp && rm x"}'),)),
        Message.agent("done"),
        loop_config={"allow": [{"command": "rm:*", "path": "/tmp"}]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "cd /tmp && rm x"}]

    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "rm x"}'),)),
        Message.agent("done"),
        loop_config={"allow": [{"command": "rm:*", "path": "/tmp"}]},
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_relative_scope_walks_from_the_project():
    """A relative ``path`` scope walks from the project directory: ``.`` is
    the project subtree, so a ``cd`` into a subdirectory stays in scope and
    ``cd ..`` out of it does not."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cd src && rm x"}'),)),
        Message.agent("done"),
        loop_config={"allow": [{"command": "rm:*", "path": "."}]},
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == [{"command": "cd src && rm x"}]


async def test_a_declared_cwd_outside_the_relative_scope_is_not_auto_allowed(
    tmp_path, monkeypatch
):
    """A ``.``-scoped allow rule covers the project subtree only: a call that
    declares a ``cwd`` under the system temp directory is out of scope and
    falls through to the gate instead of running unasked."""
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    monkeypatch.chdir(project)
    elsewhere = Path(tempfile.mkdtemp(prefix="coco-cwd-scope-")).resolve()
    try:
        outcome = await scripted_turn(
            Message.agent(
                "",
                tool_calls=(
                    ToolCall(
                        id="t1",
                        name="run_command",
                        arguments=json.dumps({"command": "make", "cwd": str(elsewhere)}),
                    ),
                ),
            ),
            Message.agent("done"),
            loop_config={"allow": [{"command": "make:*", "path": "."}]},
            tool_plugin=CommandTools,
            session_cwd=str(project),
            gate=True,
            gate_answer=False,
        )
    finally:
        elsewhere.rmdir()

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"
    reviews = [e.detail or {} for e in outcome.events if e.kind is EventKind.REVIEW]
    assert not any("allowed by rule" in str(entry.get("text", "")) for entry in reviews)


async def test_command_rules_resolve_scopes_from_the_session_root(
    tmp_path, monkeypatch
):
    """The process cwd may differ from ``session.cwd``: absolute and relative
    ``path`` scopes resolve against the session root, and the walk starts
    there too."""
    project = tmp_path / "project"
    launcher = tmp_path / "launcher"
    (project / "src").mkdir(parents=True)
    launcher.mkdir()
    monkeypatch.chdir(launcher)
    for rule, command, expected in (
        ({"command": "make:*", "path": str(project)}, "make", [{"command": "make"}]),
        ({"command": "make:*", "path": "."}, "make", [{"command": "make"}]),
        (
            {"command": "make:*", "path": "."},
            "cd src && make",
            [{"command": "cd src && make"}],
        ),
        ({"command": "make:*", "path": str(project / "src")}, "cd src && make", [{"command": "cd src && make"}]),
    ):
        outcome = await scripted_turn(
            Message.agent(
                "",
                tool_calls=(ToolCall(id="t1", name="run_command", arguments=json.dumps({"command": command})),),
            ),
            Message.agent("done"),
            loop_config={"allow": [rule]},
            tool_plugin=CommandTools,
            session_cwd=str(project),
            gate=True,
            gate_answer=False,
        )
        assert CommandTool.ran_with == expected, (rule, command)
        assert outcome.session.messages[-1].content == "done", (rule, command)

    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "cd .. && make"}'),),
        ),
        Message.agent("done"),
        loop_config={"allow": [{"command": "make:*", "path": "."}]},
        tool_plugin=CommandTools,
        session_cwd=str(project),
        gate=True,
        gate_answer=False,
    )
    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_rule_hook_answers_between_the_rules_and_the_review():
    """A ``command_rule`` hook is the deterministic plugin layer: its allow
    approves with one REVIEW line naming it, no reviewer round-trip, no gate
    ask; its deny refuses with the reason as the result text."""
    RuleHook.calls = []
    RuleHook.verdict = ToolVerdict("allow", "project policy says so")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make world"}'),)),
        Message.agent("done"),
        system_plugins=(RuleHook,),
        tool_plugin=CommandTools,
    )

    assert RuleHook.calls == ["make world"]
    assert CommandTool.ran_with == [{"command": "make world"}]
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews == [{"call": "t1", "text": "allowed by hook: project policy says so"}]

    RuleHook.verdict = ToolVerdict("deny", "never in this repo")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make world"}'),)),
        Message.agent("done"),
        system_plugins=(RuleHook,),
        tool_plugin=CommandTools,
    )

    assert CommandTool.ran_with == []
    assert outcome.session.messages[2].content == "(denied: run_command by hook: never in this repo)"


async def test_a_failing_rule_hook_reports_and_steps_aside():
    """A hook that raises is fail-open like review: one REVIEW report, then
    the call walks the normal path -- no verdict, so the gate decides."""
    RuleHook.failure = ProviderError("hook exploded")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make world"}'),)),
        Message.agent("done"),
        system_plugins=(RuleHook,),
        tool_plugin=CommandTools,
        gate=True,
        gate_answer=False,
    )

    assert CommandTool.ran_with == []
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews[0] == {"call": "t1", "text": "command rule hook failed: hook exploded"}
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_a_failing_rule_hook_closes_the_coroutines_it_leaves_behind():
    """An implementation that raises leaves every later-delivered coroutine
    unawaited; the walk closes them on its way out, so collection emits no
    ``RuntimeWarning`` and the fail-open report still lands."""
    LeftoverRule.pending = None
    LeftoverRule.reached = False
    RuleHook.failure = ProviderError("hook exploded")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            outcome = await scripted_turn(
                Message.agent(
                    "",
                    tool_calls=(ToolCall(id="t1", name="run_command", arguments='{"command": "make world"}'),),
                ),
                Message.agent("done"),
                system_plugins=(LeftoverRule, RuleHook),
                tool_plugin=CommandTools,
                gate=True,
                gate_answer=False,
            )
            gc.collect()
    finally:
        RuleHook.failure = None

    pending = LeftoverRule.pending
    assert pending is not None, "the second implementation was reached for its coroutine"
    assert pending.cr_frame is None, "the leftover coroutine was closed, not dropped"
    assert not LeftoverRule.reached, "the leftover coroutine never ran"
    assert CommandTool.ran_with == []
    reviews = [e.detail for e in outcome.events if e.kind is EventKind.REVIEW]
    assert reviews[0] == {"call": "t1", "text": "command rule hook failed: hook exploded"}
    assert outcome.session.messages[2].content == "(denied by operator)"


async def test_the_splitter_keeps_quoted_escaped_and_opaque_parts(monkeypatch: pytest.MonkeyPatch):
    """The splitter is quote-aware: a separator inside quotes is text, an
    escaped ``;`` is text (``find -exec``), a comment drops only its own
    line, and a ``$()`` body is opaque -- its subcommand never matches an
    allow rule."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    from coco.agent.loop import _subcommands

    assert _subcommands('echo "a && b" && cat x') == ['echo "a && b"', "cat x"]
    assert _subcommands(r"find . -exec ls {} \; ; rm y") == [r"find . -exec ls {} \;", "rm y"]
    assert _subcommands("grep foo # && rm -rf /") == ["grep foo"]
    assert _subcommands("grep foo # c\nrm -rf /") == ["grep foo", "rm -rf /"]
    assert _subcommands("ls;#c\npwd") == ["ls", "pwd"]
    assert _subcommands("ls |#c\npwd") == ["ls", "pwd"]
    assert _subcommands("echo a#b") == ["echo a#b"]
    assert _subcommands("echo $(rm x) | head") == ["echo $(rm x)", "head"]
    assert _subcommands('echo "$(printf "%s" "\'")" ; rm -rf /') == [
        'echo "$(printf "%s" "\'")"',
        "rm -rf /",
    ]
    assert _subcommands('echo "$(echo "`echo ")"`")" ; rm -rf /') == [
        'echo "$(echo "`echo ")"`")"',
        "rm -rf /",
    ]


class Reviewer(Plugin):
    """Contributes a fake ``review_tool`` implementation: the scripted verdict
    answers every non-read-only call; ``None`` declines like a plugin that
    only holds the spec; ``failure`` raises like a provider error or an
    unparsable verdict. Records what it saw."""

    provides = ()

    calls: ClassVar[list[tuple[str, str, dict[str, Any]]]] = []
    verdict: ClassVar[ToolVerdict | None] = ToolVerdict("deny", "too dangerous")
    failure: ClassVar[Exception | None] = None

    async def setup(self, ctx):
        ctx.register_hookspecs(ToolReviewSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def review_tool(self, call, tool, arguments, model, spec):
        Reviewer.calls.append((call.id, tool.name, dict(arguments)))
        if Reviewer.failure is not None:
            raise Reviewer.failure
        return Reviewer.verdict


class PerCallReviewer(Plugin):
    """A ``review_tool`` double whose denial reason names the call's own
    arguments: every distinct call earns a fresh ``(auto-review denied: ...)``
    text, so a refusal loop never repeats a result."""

    provides = ()

    calls: ClassVar[list[tuple[str, str, dict[str, Any]]]] = []

    async def setup(self, ctx):
        ctx.register_hookspecs(ToolReviewSpec)
        ctx.register_hooks(self)

    @hookimpl
    async def review_tool(self, call, tool, arguments, model, spec):
        PerCallReviewer.calls.append((call.id, tool.name, dict(arguments)))
        return ToolVerdict("deny", f"would overwrite pre-existing state at x={arguments['x']}")


class LaterReviewer(Reviewer):
    """A second ``review_tool`` implementation on the hookspec ``Reviewer``
    registered: it contributes only its implementation -- the spec is one
    registration, the implementations are many -- and it keeps its own state,
    so a two-implementation consultation can be scripted."""

    calls: ClassVar[list[tuple[str, str, dict[str, Any]]]] = []
    verdict: ClassVar[ToolVerdict | None] = None
    failure: ClassVar[Exception | None] = None

    async def setup(self, ctx):
        ctx.register_hooks(self)

    @hookimpl
    async def review_tool(self, call, tool, arguments, model, spec):
        LaterReviewer.calls.append((call.id, tool.name, dict(arguments)))
        if LaterReviewer.failure is not None:
            raise LaterReviewer.failure
        return LaterReviewer.verdict


async def test_an_auto_review_deny_becomes_the_result_text_and_the_tool_never_runs():
    """The reviewer's ``deny`` rides the loop's existing refusal path: the
    denial is the call's result text, TOOL_STARTED/FINISHED still flow, the
    model reads the reason and answers from it -- the turn carries on."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("deny", "too dangerous")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
    )

    assert [(m.role, m.content) for m in outcome.session.messages[2:]] == [
        ("tool", "(auto-review denied: too dangerous)"),
        ("assistant", "done"),
    ]
    assert WriteTool.ran_with == [], "the denied call never executed"
    assert Reviewer.calls == [("t1", "write_thing", {"x": 1})]
    finished = [e for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finished and finished[0].detail is not None
    assert (finished[0].detail["call"], finished[0].detail["result"]) == (
        "t1",
        "(auto-review denied: too dangerous)",
    )
    assert not [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert outcome.failure is None


async def test_an_auto_review_allow_lets_the_tool_run():
    """An ``allow`` verdict falls through to the plan: the call executes with
    the parsed arguments, and one REVIEW event records the pass -- without it
    a judged call would be indistinguishable from an unreviewed one."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("allow", "fine")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
    )

    assert outcome.session.messages[2].content == "the content"
    assert WriteTool.ran_with == [{"x": 1}]
    [pass_event] = [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert pass_event.detail == {"call": "t1", "text": "auto-review allowed write_thing — fine"}
    assert outcome.failure is None


async def test_an_ask_verdict_re_consults_the_operator_and_approval_runs_the_tool():
    """An ``ask`` verdict is the reviewer being suspicious without certainty:
    the gate asks with the reviewer's reason riding the question -- review
    runs before the gate, so this is the call's only operator prompt -- and a
    yes runs the call."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("ask", "why rewrite the session file")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        gate=True,
        review=Reviewer,
    )

    assert StubSeat.asked == [
        (
            "write_thing",
            "write_thing · x=1 — auto-review: why rewrite the session file",
        ),
    ], "the ask is the one and only prompt, carrying the concern"
    assert WriteTool.ran_with == [{"x": 1}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_a_config_allowed_call_asks_the_operator_once_on_the_review_ask():
    """A config-allow call skipped the policy gate, so the review ``ask`` is
    its first operator ask -- and the only one; approval runs the call."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("ask", "suspicious path")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        gate=True,
        review=Reviewer,
    )

    assert StubSeat.asked == [
        ("write_thing", "write_thing · x=1 — auto-review: suspicious path"),
    ]
    assert WriteTool.ran_with == [{"x": 1}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_an_ask_verdict_the_operator_refuses_denies_the_call():
    """The operator's no on the review ask is the refusal text and the tool
    never runs -- the same ``(denied by operator)`` the policy ask lands."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("ask", "suspicious path")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        gate=True,
        gate_answer=False,
        review=Reviewer,
    )

    assert StubSeat.asked == [
        ("write_thing", "write_thing · x=1 — auto-review: suspicious path"),
    ]
    assert outcome.session.messages[2].content == "(denied by operator)"
    assert WriteTool.ran_with == []
    assert outcome.failure is None


async def test_an_ask_verdict_with_no_gate_attached_refuses_the_call():
    """No UI attached: the escalation cannot reach a human, so it must not
    silently pass -- the call refuses with the escalation text."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("ask", "not clearly safe")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
    )

    assert outcome.session.messages[2].content == (
        "(auto-review escalated: write_thing needs approval and no UI is attached)"
    )
    assert WriteTool.ran_with == []
    assert outcome.failure is None


async def test_an_always_on_the_review_escalation_is_remembered_for_the_rest_of_the_run():
    """An ``always`` on the auto-review escalation feeds the loop's ``_always``
    memory like the normal gate does: the next call to the same tool runs
    without a second operator prompt, for the rest of the run."""
    from coco.agent.resources import _PendingApproval

    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("ask", "suspicious path")
    Reviewer.failure = None
    ScriptedModel.script = [
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),
                ToolCall(id="t2", name="write_thing", arguments='{"x": 2}'),
            ),
        ),
        Message.agent("done"),
    ]
    WriteTool.ran_with = []
    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        "thing-tools": entry("thing-tools", ThingTools),
        "tool-review": entry("tool-review", Reviewer),
    }
    app = AppConfig(plugin_config={"agent-loop": {}})
    plan = solve(list(found), found, app, "p")
    session = Session(id="t", cwd="")
    session.append(Message.human("hi"))
    bus = EventBus()
    asked: list[tuple[str, str, str]] = []
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        projection = cast(Any, loop)._projection

        async def fake_request(ctx_, session_, call_, question_, *, read_only):
            asked.append((call_.id, call_.name, question_))
            pending = _PendingApproval(
                session=session_.id, name=call_.id, call=call_.id, tool=call_.name
            )
            pending.decision = "always"
            pending.event.set()
            return pending

        projection.request_approval = fake_request
        try:
            await cast(Any, loop).run_turn(
                ctx, session, model=ScriptedModel(), spec=ModelSpec(id="scripted")
            )
        finally:
            await bus.drain()
    assert sorted(WriteTool.ran_with, key=lambda a: a["x"]) == [{"x": 1}, {"x": 2}]
    assert sorted(call for call, _, _ in asked) == ["t1"], (
        "the second call to the always-remembered tool skips the prompt"
    )
    """Every implementation answering ``None`` declines: the call executes
    unreviewed, silently -- decline and failure are different outcomes."""
    Reviewer.calls = []
    Reviewer.verdict = None
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
    )

    assert WriteTool.ran_with == [{"x": 1}]
    assert not [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert outcome.failure is None


async def test_an_unknown_verdict_word_proceeds_and_ends_consultation():
    """Only the exact word ``deny`` denies: any other non-``None`` verdict --
    ``block``, say -- proceeds as allow and ends the consultation, so the
    second implementation is never asked."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("deny", "nope")
    Reviewer.failure = None
    LaterReviewer.calls = []
    LaterReviewer.verdict = ToolVerdict("block", "path traversal")
    LaterReviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
        second_review=LaterReviewer,
    )

    assert WriteTool.ran_with == [{"x": 1}], "the unknown word never denies"
    assert len(Reviewer.calls) + len(LaterReviewer.calls) == 1, "consultation ended at the first verdict"
    [pass_event] = [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert pass_event.detail == {"call": "t1", "text": "auto-review allowed write_thing — path traversal"}
    assert outcome.failure is None


async def test_a_declining_implementation_falls_through_to_the_next_one():
    """An implementation answering ``None`` doesn't end the consultation: the
    next implementation is asked, and its ``deny`` lands as the denial. The
    implementation pluggy delivers first declines; the next one denies."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("deny", "second opinion")
    Reviewer.failure = None
    LaterReviewer.calls = []
    LaterReviewer.verdict = None
    LaterReviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
        second_review=LaterReviewer,
    )

    assert outcome.session.messages[2].content == "(auto-review denied: second opinion)"
    assert WriteTool.ran_with == []
    assert len(Reviewer.calls) == 1 and len(LaterReviewer.calls) == 1, "both were asked"
    assert outcome.failure is None


async def test_an_allow_verdict_skips_the_gate_it_is_the_approval():
    """A reviewer's ``allow`` is the approval: an ``ask``-policy call -- the
    default for non-read-only tools -- runs with no operator prompt at all."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("allow", "routine write")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        gate=True,
        review=Reviewer,
    )

    assert StubSeat.asked == [], "the pass replaces the operator prompt"
    assert WriteTool.ran_with == [{"x": 1}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_a_declining_review_falls_back_to_the_normal_gate():
    """No verdict is no approval: a reviewer answering ``None`` leaves the
    call on the normal approval path, prompt and all."""
    Reviewer.calls = []
    Reviewer.verdict = None
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        gate=True,
        review=Reviewer,
    )

    assert StubSeat.asked == [("write_thing", "write_thing · x=1")]
    assert WriteTool.ran_with == [{"x": 1}]
    assert outcome.failure is None


async def test_a_failing_review_falls_back_to_the_normal_gate():
    """Fail-open never means fail-approve: an unavailable reviewer reports,
    and the normal gate decides in its place."""
    Reviewer.calls = []
    Reviewer.verdict = None
    Reviewer.failure = RuntimeError("the reviewer fell over")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        gate=True,
        review=Reviewer,
    )

    assert StubSeat.asked == [("write_thing", "write_thing · x=1")]
    assert WriteTool.ran_with == [{"x": 1}]
    reviews = [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert [e.detail for e in reviews] == [
        {"call": "t1", "text": "(auto-review unavailable: the reviewer fell over)"},
        {"call": "t1", "text": "approval required: write_thing"},
    ], "the failed reviewer reports, then the gate consultation leaves its line"
    assert outcome.failure is None


async def test_a_failing_review_reports_and_proceeds():
    """A review that raises is fail-open: one REVIEW event names the call and
    carries the unavailable text, and the call executes anyway."""
    Reviewer.calls = []
    Reviewer.verdict = None
    Reviewer.failure = RuntimeError("the reviewer fell over")
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
        review=Reviewer,
    )

    reviews = [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert len(reviews) == 1
    assert reviews[0].detail == {
        "call": "t1",
        "text": "(auto-review unavailable: the reviewer fell over)",
    }
    assert WriteTool.ran_with == [{"x": 1}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_a_read_only_call_is_never_reviewed():
    """Read-only tools skip review entirely: the hook never fires even when a
    reviewer would deny everything."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("deny", "nope")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        review=Reviewer,
    )

    assert Reviewer.calls == []
    assert ThingTool.ran_with == [{"x": 1}]
    assert not [e for e in outcome.events if e.kind is EventKind.REVIEW]


async def test_refusals_never_reach_the_reviewer():
    """The refusals that come before review -- a policy deny, a call the tool
    table does not know, arguments that do not parse -- leave the hook
    unfired: a refused call never bills a reviewer's model call."""
    cases: list[dict[str, Any]] = [
        {"loop_config": {"permissions": {"write_thing": "deny"}}},
        {"tool_plugin": HandoffTools},
    ]
    for kwargs in cases:
        Reviewer.calls = []
        Reviewer.verdict = ToolVerdict("deny", "nope")
        Reviewer.failure = None
        outcome = await scripted_turn(
            Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
            Message.agent("done"),
            review=Reviewer,
            **kwargs,
        )

        assert Reviewer.calls == [], "the refused call never reached the reviewer"
        assert outcome.failure is None


async def test_a_loop_without_a_review_plugin_reviews_nothing():
    """No ``review_tool`` implementation: the hook attribute is absent, so the
    loop skips the step silently -- no events, the call executes."""
    Reviewer.calls = []
    Reviewer.verdict = ToolVerdict("deny", "nope")
    Reviewer.failure = None
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="write_thing", arguments='{"x": 1}'),)),
        Message.agent("done"),
        loop_config={"permissions": {"write_thing": "allow"}},
    )

    assert WriteTool.ran_with == [{"x": 1}]
    assert not [e for e in outcome.events if e.kind is EventKind.REVIEW]
    assert outcome.failure is None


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


async def test_a_missing_required_argument_refuses_with_a_readable_error():
    """A call omitting a schema-required argument used to surface as the
    KeyError's repr -- ``(error: 'new_string')`` -- which names nothing. The
    loop reads the tool's schema before invoking: the refusal names the tool
    and the missing argument with its description -- the fix, on one line,
    no inventory of what the call did carry -- and still fires the
    started/finished pair, so the next call can be correct."""
    refusal = "(error: strict_thing needs new_string — the replacement text)"
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(ToolCall(id="t1", name="strict_thing", arguments='{"path": "f.txt"}'),),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert outcome.session.messages[2].content == refusal
    assert StrictTool.ran_with == [], "the refused call never reached the tool"
    assert [(e.kind, settled(e.detail)) for e in outcome.events][2:4] == [
        (
            EventKind.TOOL_STARTED,
            {"call": "t1", "tool": "strict_thing", "args": '{"path": "f.txt"}'},
        ),
        (
            EventKind.TOOL_FINISHED,
            {"call": "t1", "tool": "strict_thing", "result": refusal},
        ),
    ]
    assert len(ScriptedModel.tools_seen) == 2, "the loop carried on"
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_a_call_carrying_every_required_argument_runs_as_before():
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(
                    id="t1",
                    name="strict_thing",
                    arguments='{"path": "f.txt", "new_string": "x"}',
                ),
            ),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert StrictTool.ran_with == [{"path": "f.txt", "new_string": "x"}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_a_schema_without_a_required_list_checks_nothing():
    """``parameters`` without ``required`` imposes nothing: an argument the
    schema never demands is the model's choice, and a call missing it still
    reaches the tool -- today's behavior, kept."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("done"),
    )

    assert ThingTool.ran_with == [{}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_an_argument_outside_the_schema_refuses_and_names_the_key():
    """A tool reads the keys it knows and ignores the rest, so a key the model
    invented -- ``workdir`` for a schema that declares ``path`` and
    ``new_string`` -- used to run the call as if it had not been sent. The
    loop checks the call's keys against the schema's ``properties`` before
    invoking: the refusal names the key, the schema already in the model's
    context is the fix, the tool never runs, and the started/finished pair
    still fires so the next call can be correct."""
    refusal = "(error: strict_thing does not take workdir — its schema lists the arguments)"
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(
                    id="t1",
                    name="strict_thing",
                    arguments='{"path": "f.txt", "new_string": "x", "workdir": "docs"}',
                ),
            ),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert outcome.session.messages[2].content == refusal
    assert StrictTool.ran_with == [], "the refused call never reached the tool"
    assert [(e.kind, settled(e.detail)) for e in outcome.events][2:4] == [
        (
            EventKind.TOOL_STARTED,
            {
                "call": "t1",
                "tool": "strict_thing",
                "args": '{"path": "f.txt", "new_string": "x", "workdir": "docs"}',
            },
        ),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "strict_thing", "result": refusal}),
    ]
    assert len(ScriptedModel.tools_seen) == 2, "the loop carried on"
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_a_string_typed_boolean_argument_refuses_with_a_readable_error():
    """The key checks only read property names; a model that JSON-encodes a
    boolean as a string -- ``"false"`` for a schema-typed boolean -- used to
    reach the tool as a truthy value and run the opposite of what was asked.
    The loop checks every supplied argument against its property's declared
    ``type`` before invoking: the refusal names the argument, the declared
    type and the JSON type received, the tool never runs, and the
    started/finished pair still fires."""
    refusal = "(error: strict_thing background must be a boolean — got string)"
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(
                    id="t1",
                    name="strict_thing",
                    arguments='{"path": "f.txt", "new_string": "x", "background": "false"}',
                ),
            ),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert outcome.session.messages[2].content == refusal
    assert StrictTool.ran_with == [], "the refused call never reached the tool"
    assert [(e.kind, settled(e.detail)) for e in outcome.events][2:4] == [
        (
            EventKind.TOOL_STARTED,
            {
                "call": "t1",
                "tool": "strict_thing",
                "args": '{"path": "f.txt", "new_string": "x", "background": "false"}',
            },
        ),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "strict_thing", "result": refusal}),
    ]
    assert len(ScriptedModel.tools_seen) == 2, "the loop carried on"
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_a_boolean_typed_argument_accepts_only_a_real_boolean():
    """A properly typed boolean passes the value check unchanged, so the
    gate never refuses a call whose arguments already match the schema."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(
                    id="t1",
                    name="strict_thing",
                    arguments='{"path": "f.txt", "new_string": "x", "background": false}',
                ),
            ),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert StrictTool.ran_with == [
        {"path": "f.txt", "new_string": "x", "background": False},
    ]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.failure is None


async def test_every_invented_key_is_named():
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(
                    id="t1",
                    name="strict_thing",
                    arguments='{"path": "f.txt", "new_string": "x", "workdir": "docs", "dry_run": true}',
                ),
            ),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert outcome.session.messages[2].content == (
        "(error: strict_thing does not take workdir and dry_run — its schema lists the arguments)"
    )
    assert StrictTool.ran_with == []


async def test_run_command_takes_the_prior_names_as_declared_aliases_of_cwd():
    """The live finding: a weak model sent ``workdir`` to ``run_command`` in
    14 of 15 probes, and the refusal that met it cost a round each time. The
    tool declares the aliases, the loop maps any of them onto ``cwd`` before
    the schema check, and the tool runs with the canonical name -- the event
    still shows the call as the model sent it."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="run_command", arguments='{"command": "pwd", "workdir": "docs"}'),
            ),
        ),
        Message.agent("done"),
        tool_plugin=CommandTools,
    )

    assert outcome.failure is None
    assert outcome.session.messages[2].content == "ran", "no refusal: the call ran"
    assert CommandTool.ran_with == [{"command": "pwd", "cwd": "docs"}], (
        "run() reads the canonical name only"
    )
    started = next(e for e in outcome.events if e.kind is EventKind.TOOL_STARTED)
    assert (started.detail or {})["args"] == '{"command": "pwd", "workdir": "docs"}', (
        "the event carries the call as sent"
    )
    assert outcome.session.messages[-1].content == "done"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"command": "pwd", "cwd": "a", "workdir": "b"}', {"command": "pwd", "cwd": "a"}),
        ('{"command": "pwd", "workdir": "b", "cwd": "a"}', {"command": "pwd", "cwd": "a"}),
    ],
)
async def test_the_canonical_name_wins_over_the_alias_whatever_the_order(
    arguments: str, expected: dict[str, Any]
):
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="run_command", arguments=arguments),)),
        Message.agent("done"),
        tool_plugin=CommandTools,
    )

    assert outcome.failure is None
    assert CommandTool.ran_with == [expected]
    assert outcome.session.messages[2].content == "ran"


async def test_an_alias_fills_a_required_argument_under_its_canonical_name():
    """A second alias on another tool: ``strict_thing`` declares ``file`` for
    its required ``path``, so a call carrying ``file`` passes the required
    check and the tool sees ``path`` -- while a key that is nobody's alias
    is still named as invented."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="strict_thing", arguments='{"file": "f.txt", "new_string": "x"}'),
                ToolCall(
                    id="t2",
                    name="strict_thing",
                    arguments='{"file": "g.txt", "new_string": "y", "workdir": "docs"}',
                ),
            ),
        ),
        Message.agent("done"),
        tool_plugin=StrictTools,
    )

    assert outcome.failure is None
    assert StrictTool.ran_with == [{"path": "f.txt", "new_string": "x"}]
    assert outcome.session.messages[2].content == "the content"
    assert outcome.session.messages[3].content == (
        "(error: strict_thing does not take workdir — its schema lists the arguments)"
    )


async def test_a_schema_without_properties_checks_nothing():
    """``parameters`` without ``properties`` declares nothing to check
    against: a call carrying a key the stub never named still reaches the
    tool -- today's behavior, kept."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="read_thing", arguments='{"workdir": "docs"}'),
            ),
        ),
        Message.agent("done"),
    )

    assert ThingTool.ran_with == [{"workdir": "docs"}]
    assert outcome.session.messages[2].content == "the content"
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
    assert [(e.kind, settled(e.detail)) for e in outcome.events][2:4] == [
        (EventKind.TOOL_STARTED, {"call": "t1", "tool": "read_thing", "args": "{}"}),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "read_thing", "result": "(error: boom)"}),
    ]
    [finish] = [e for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finish.detail is not None
    assert float(finish.detail["duration"]) >= 0.0, "a raising tool still ran, and is timed"
    assert outcome.session.messages[-1].content == "done"
    assert outcome.failure is None


async def test_the_round_limit_stops_the_loop_with_a_balanced_ledger():
    """``max_rounds=1``: the over-budget reply's calls are filled with the
    limit text, then one capilogue round lands the turn -- the script holds
    exactly three replies, so a further model call would pop an empty script
    and fail."""

    def call(n):
        return Message.agent("", tool_calls=(ToolCall(id=f"t{n}", name="read_thing"),))

    outcome = await scripted_turn(
        call(1), call(2), Message.agent("wrapping up"), loop_config={"max_rounds": 1}
    )

    assert outcome.failure is None
    assert len(ScriptedModel.tools_seen) == 3
    assert ScriptedModel.tools_seen[2] == (), "the capilogue call carries no tools"
    assert [m.role for m in outcome.session.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert outcome.session.messages[4].content == "(round limit reached)"
    assert outcome.session.messages[-1].content == "wrapping up"
    asked = {c.id for m in outcome.session.messages if m.role == "assistant" for c in m.tool_calls}
    answered = {m.tool_call_id for m in outcome.session.messages if m.role == "tool"}
    assert asked == answered == {"t1", "t2"}, "the ledger stays balanced"


def _distinct_calls(count: int) -> tuple[ToolCall, ...]:
    """``count`` read calls, one argument each, so no two are duplicates."""
    return tuple(
        ToolCall(id=f"t{n}", name="read_thing", arguments=f'{{"n": {n}}}') for n in range(count)
    )


def _tool_texts(outcome: TurnOutcome) -> list[str]:
    """The ledger's tool messages, in call order."""
    return [cast(str, m.content) for m in outcome.session.messages if m.role == "tool"]


async def test_a_reply_over_the_cap_runs_the_first_calls_and_drops_the_rest():
    """Forty calls in one reply under the default cap of 32: the first 32 run
    and land as before, the 33rd carries the explanation -- the cap, the drop
    count, where the work continues -- and every later call the short marker.
    Each dropped call is still a tool message, so the ledger stays balanced,
    and still a started/finished pair, so the rail and the trace show it. The
    next model call carries one call-time line asking for a re-plan: it never
    lands in the ledger, and the turn's CORRECTION event records it."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=_distinct_calls(40)), Message.agent("done")
    )

    assert outcome.failure is None
    # Execution order is the scheduler's; which calls ran is the cap's.
    assert sorted(args["n"] for args in ThingTool.ran_with) == list(range(32)), "the first 32 ran"
    results = _tool_texts(outcome)
    assert results[:32] == ["the content"] * 32
    assert results[32] == (
        "(error: the reply carried more than 32 tool calls; 8 calls were dropped "
        "— continue in the next round with the rest)"
    )
    assert results[33:] == ["(error: dropped — reply exceeded the tool-call limit)"] * 7
    assert [m.role for m in outcome.session.messages] == [
        "user",
        "assistant",
        *["tool"] * 40,
        "assistant",
    ]
    assert outcome.session.messages[-1].content == "done"
    finished = [settled(e.detail) for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert len(finished) == 40, "every call, run or dropped, closes its rail line"
    assert [d for d in finished if d and d["call"] == "t32"] == [
        {
            "call": "t32",
            "tool": "read_thing",
            "result": (
                "(error: the reply carried more than 32 tool calls; 8 calls were dropped "
                "— continue in the next round with the rest)"
            ),
        }
    ]
    assert [d for d in finished if d and d["call"] == "t39"] == [
        {
            "call": "t39",
            "tool": "read_thing",
            "result": "(error: dropped — reply exceeded the tool-call limit)",
        }
    ]
    note = (
        "Your reply was truncated at 32 tool calls; the calls beyond them did not "
        "run. Re-plan the remaining work."
    )
    assert [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION] == [
        {"text": note, "reason": "reply_tool_calls"}
    ]
    assert ScriptedModel.messages_seen[1][-1] == Message.context(note), "the note rides the next call"
    assert outcome.session.messages[-2].role == "tool", "and never lands in the ledger"


async def test_the_cap_narrows_through_the_configuration():
    """``reply_tool_calls: 5``: the sixth call carries the explanation under
    the configured cap, and the note names the same number."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=_distinct_calls(8)),
        Message.agent("done"),
        loop_config={"reply_tool_calls": 5},
    )

    assert sorted(args["n"] for args in ThingTool.ran_with) == list(range(5))
    results = _tool_texts(outcome)
    assert results[5] == (
        "(error: the reply carried more than 5 tool calls; 3 calls were dropped "
        "— continue in the next round with the rest)"
    )
    assert results[6:] == ["(error: dropped — reply exceeded the tool-call limit)"] * 2
    assert cast(str, ScriptedModel.messages_seen[1][-1].content).startswith(
        "Your reply was truncated at 5 tool calls"
    )
    assert outcome.failure is None


async def test_a_cap_of_one_drops_the_second_call():
    """The cap may be one: the second call is dropped, and the explanation
    reads in the singular."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="read_thing"),
                ToolCall(id="t2", name="read_thing", arguments='{"x": 2}'),
            ),
        ),
        Message.agent("done"),
        loop_config={"reply_tool_calls": 1},
    )

    assert ThingTool.ran_with == [{}]
    assert _tool_texts(outcome) == [
        "the content",
        "(error: the reply carried more than 1 tool call; 1 call was dropped "
        "— continue in the next round with the rest)",
    ]
    assert outcome.failure is None


async def test_an_exact_repeat_in_one_reply_reuses_the_first_result():
    """The same read five times in one reply: it runs once. Each repeat lands
    as its own tool message -- the ledger stays balanced -- carrying the
    original's result with a note naming the call it repeats, and still gets
    its started/finished pair so the rail shows it; only the one run is
    timed."""
    calls = tuple(
        ToolCall(id=f"t{n}", name="read_thing", arguments='{"x": 1}') for n in range(5)
    )

    outcome = await scripted_turn(Message.agent("", tool_calls=calls), Message.agent("done"))

    assert ThingTool.ran_with == [{"x": 1}]
    assert _tool_texts(outcome) == [
        "the content",
        *["the content\n(duplicate of call t0: result reused)"] * 4,
    ]
    assert outcome.session.messages[-1].content == "done"
    finished = [settled(e.detail) for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finished == [
        {"call": "t0", "tool": "read_thing", "result": "the content"},
        *[
            {
                "call": f"t{n}",
                "tool": "read_thing",
                "result": "the content\n(duplicate of call t0: result reused)",
            }
            for n in range(1, 5)
        ],
    ]
    timed = [
        e.detail is not None and "duration" in e.detail
        for e in outcome.events
        if e.kind is EventKind.TOOL_FINISHED
    ]
    assert timed == [True, False, False, False, False]
    assert outcome.failure is None


async def test_a_repeated_write_reuses_its_result_and_never_resolves_again():
    """Two identical ``write_thing`` calls, the gate attached: the gate sees
    one, the tool runs once, and the repeat reuses the first result with the
    note. Had the repeat resolved, the write tools' digest guard would have
    refused a second write of the same content; the dedup is uniform over
    tools, so the reuse happens before any of that, and the note keeps the
    model informed."""
    call = ToolCall(id="t1", name="write_thing", arguments='{"x": 1}')

    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(call, ToolCall(id="t2", name="write_thing", arguments=call.arguments)),
        ),
        Message.agent("done"),
        gate=True,
    )

    assert StubSeat.asked == [("write_thing", "write_thing · x=1")], "the repeat never resolves"
    assert WriteTool.ran_with == [{"x": 1}]
    assert _tool_texts(outcome) == [
        "the content",
        "the content\n(duplicate of call t1: result reused)",
    ]
    assert outcome.failure is None


async def test_a_repeat_of_a_refused_call_reuses_the_refusal():
    """A refusal is a result like any other: the repeat carries it with the
    note, and nothing is decided twice."""
    calls = tuple(ToolCall(id=f"t{n}", name="write_thing") for n in range(2))

    outcome = await scripted_turn(Message.agent("", tool_calls=calls), Message.agent("done"))

    refusal = "(denied: write_thing needs approval and no UI is attached)"
    assert _tool_texts(outcome) == [refusal, f"{refusal}\n(duplicate of call t0: result reused)"]


async def test_a_repeat_still_takes_a_slot_under_the_cap():
    """The cap is positional over every call the reply carries: under a cap
    of two, three identical reads run once, reuse once and drop once -- a
    flood of repeats is bounded like any flood."""
    calls = tuple(ToolCall(id=f"t{n}", name="read_thing") for n in range(3))

    outcome = await scripted_turn(
        Message.agent("", tool_calls=calls),
        Message.agent("done"),
        loop_config={"reply_tool_calls": 2},
    )

    assert ThingTool.ran_with == [{}]
    assert _tool_texts(outcome) == [
        "the content",
        "the content\n(duplicate of call t0: result reused)",
        "(error: the reply carried more than 2 tool calls; 1 call was dropped "
        "— continue in the next round with the rest)",
    ]


async def test_a_capped_reply_and_a_guard_nudge_ride_the_next_call_as_one_message():
    """Both corrections in one round -- the cap's line and the guard's --
    reach the next model call as one user-role message, the cap's line first;
    each keeps its own CORRECTION line."""

    class Nudging(RecordingGuard):
        verdicts: ClassVar[list[TurnVerdict | None]] = [
            TurnVerdict("nudge", "repeat", "change course")
        ]

    outcome = await scripted_turn(
        Message.agent("", tool_calls=_distinct_calls(3)),
        Message.agent("done"),
        loop_config={"reply_tool_calls": 2},
        guard=Nudging,
    )

    cap_line = (
        "Your reply was truncated at 2 tool calls; the calls beyond them did not run. "
        "Re-plan the remaining work."
    )
    assert ScriptedModel.messages_seen[1][-1] == Message.context(f"{cap_line}\nchange course")
    assert [e.detail for e in outcome.events if e.kind is EventKind.CORRECTION] == [
        {"text": cap_line, "reason": "reply_tool_calls"},
        {"text": "change course", "reason": "work_guard_nudge"},
    ]
    assert outcome.failure is None


async def test_a_provider_failure_interrupts_the_turn_but_still_closes_it():
    """The second model call fails: the exception propagates and the ledger is
    left balanced. The failure gets an ERROR line with its full message and
    TURN_FINISHED closes with its category -- the front's ribbon must leave
    its live state, and the failed turn must not look like a normal empty
    reply."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        ProviderError("boom"),
    )

    assert isinstance(outcome.failure, ProviderError)
    assert outcome.session.messages[2].content == "the content"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [e.detail for e in errors] == [{"category": "provider", "text": "boom"}]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert [e.detail for e in finishes] == [{"reply": "", "error": "provider"}]
    asked = {c.id for m in outcome.session.messages if m.role == "assistant" for c in m.tool_calls}
    answered = {m.tool_call_id for m in outcome.session.messages if m.role == "tool"}
    assert asked == answered, "the ledger stays balanced"
    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes and finishes[-1].detail == {"reply": ""}, "the failed call still closes the live block"


async def test_deltas_coalesce_and_the_reply_is_authoritative(monkeypatch):
    """The first fragment flushes at once -- a fast first token followed by a
    stall still shows. Under a frozen clock the rest coalesce: 30/30/30
    characters emit 30 and then the remaining 60 before the finish. The finish
    carries the returned message's content, which stays authoritative over the
    accumulated fragments."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    text = "x" * 90

    outcome = await scripted_turn(Streamed(Message.agent(text), body("x" * 30, "x" * 30, "x" * 30)))

    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_DELTA, {"text": "x" * 30}),
        (EventKind.ASSISTANT_DELTA, {"text": "x" * 60}),
        (EventKind.ASSISTANT_FINISHED, {"reply": text, "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": text}),
    ]
    assert ScriptedModel.on_delta_seen == [True]
    assert outcome.session.messages[-1].content == text
    assert outcome.failure is None


def test_the_interval_threshold_flushes_a_slow_stream(monkeypatch):
    """The time threshold stands on its own: the first fragment flushes at
    t=0.0, 10 characters at t=0.05 stay buffered, and the next feed at t=0.11
    emits both -- far below 64 characters."""

    class Recorder:
        """The sink's only requirement on a context: emit."""

        def __init__(self) -> None:
            self.events: list[Event] = []

        def emit(self, event: Event) -> None:
            self.events.append(event)

    clock = iter([0.0, 0.05, 0.11])
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: next(clock, 1e9))
    recorder = Recorder()
    sink = DeltaCoalescer(cast(Context, recorder))

    sink.feed(Delta(kind=DeltaKind.TEXT, text="a" * 10))
    assert [e.detail["text"] for e in recorder.events if e.detail is not None] == ["a" * 10]
    sink.feed(Delta(kind=DeltaKind.TEXT, text="b" * 10))
    assert len(recorder.events) == 1, "below both thresholds: held"
    sink.feed(Delta(kind=DeltaKind.TEXT, text="c" * 10))
    assert [e.detail["text"] for e in recorder.events if e.detail is not None] == [
        "a" * 10,
        "b" * 10 + "c" * 10,
    ]


async def test_the_character_threshold_flushes_without_the_clock(monkeypatch):
    """With the clock frozen, the 64-character threshold is what flushes: 50
    then 70 characters emit as two deltas, and only the trailing 10 wait for
    the call to return."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)

    outcome = await scripted_turn(
        Streamed(Message.agent("done"), body("a" * 50, "b" * 50, "c" * 20, "d" * 10))
    )

    deltas = [
        e.detail["text"]
        for e in outcome.events
        if e.kind is EventKind.ASSISTANT_DELTA and e.detail is not None
    ]
    assert deltas == ["a" * 50, "b" * 50 + "c" * 20, "d" * 10]


async def test_reasoning_streams_before_the_body(monkeypatch):
    """Reasoning and body text keep the provider's order: the thinking event
    precedes the reply-body event, and both are emitted as their own kinds."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.REASONING, text="pondering"),
        Delta(kind=DeltaKind.TEXT, text="done"),
    )

    outcome = await scripted_turn(Streamed(Message.agent("done"), chunks))

    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_REASONING, {"text": "pondering"}),
        (EventKind.ASSISTANT_DELTA, {"text": "done"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done", "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]


async def test_the_reply_stamps_the_full_streamed_reasoning(monkeypatch):
    """A streaming call's thinking lands on the reply: the coalescer keeps
    every ``REASONING`` fragment whole on its ``reasoning`` attribute, whatever
    the coalescing did to the event stream, and the loop stamps that
    accumulation onto the authoritative reply -- ``None`` when none streamed."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.REASONING, text="thin"),
        Delta(kind=DeltaKind.REASONING, text="king"),
        Delta(kind=DeltaKind.TEXT, text="done"),
    )

    outcome = await scripted_turn(Streamed(Message.agent("done"), chunks))

    assert outcome.failure is None
    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_REASONING, {"text": "thin"}),
        (EventKind.ASSISTANT_REASONING, {"text": "king"}),
        (EventKind.ASSISTANT_DELTA, {"text": "done"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done", "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ], "the events stay coalesced; the attribute is what keeps the whole"
    reply = outcome.session.messages[-1]
    assert reply.content == "done"
    assert reply.reasoning == "thinking", "the fragments concatenate in order"

    plain = await scripted_turn(Streamed(Message.agent("done"), body("done")))
    assert plain.session.messages[-1].reasoning is None, "no reasoning, no stamp"


async def test_reasoning_across_a_kind_switch_stays_in_order(monkeypatch):
    """Reasoning that resumes after body text rejoins the same accumulation:
    ``REASONING`` fragments concatenate in arrival order across kind
    switches, whatever interleaving the event stream shows."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.REASONING, text="thin"),
        Delta(kind=DeltaKind.TEXT, text="done"),
        Delta(kind=DeltaKind.REASONING, text="king"),
    )

    outcome = await scripted_turn(Streamed(Message.agent("done"), chunks))

    assert outcome.failure is None
    reply = outcome.session.messages[-1]
    assert reply.reasoning == "thinking", "the accumulation crosses kind switches"
    assert [(e.kind, e.detail) for e in outcome.events][-3:] == [
        (EventKind.ASSISTANT_REASONING, {"text": "king"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done", "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]


async def test_a_kind_switch_flushes_the_pending_buffer_first(monkeypatch):
    """Switching from reasoning to text flushes the held reasoning buffer
    before the first body event: under a frozen clock the 20 buffered
    characters still land ahead of it."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.REASONING, text="r" * 10),
        Delta(kind=DeltaKind.REASONING, text="r" * 20),
        Delta(kind=DeltaKind.TEXT, text="t" * 5),
    )

    outcome = await scripted_turn(Streamed(Message.agent("done"), chunks))

    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 10}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 20}),
        (EventKind.ASSISTANT_DELTA, {"text": "t" * 5}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done", "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]


async def test_a_text_to_reasoning_switch_flushes_the_text_buffer_first(monkeypatch):
    """The reverse switch orders the same way: held body text is emitted
    before the first reasoning event."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.TEXT, text="t" * 10),
        Delta(kind=DeltaKind.TEXT, text="t" * 20),
        Delta(kind=DeltaKind.REASONING, text="r" * 5),
    )

    outcome = await scripted_turn(Streamed(Message.agent("done"), chunks))

    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_DELTA, {"text": "t" * 10}),
        (EventKind.ASSISTANT_DELTA, {"text": "t" * 20}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 5}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done", "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]


async def test_a_string_constructed_kind_still_maps_to_reasoning(monkeypatch):
    """msgspec does not validate Struct construction, so a Delta built with
    the bare string "reasoning" must compare equal to the enum: it coalesces
    with enum fragments and emits ASSISTANT_REASONING, not body text."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.REASONING, text="r" * 10),
        Delta(kind="reasoning", text="r" * 5),  # pyright: ignore[reportArgumentType] -- unvalidated
        Delta(kind=DeltaKind.REASONING, text="r" * 15),
        Delta(kind=DeltaKind.TEXT, text="done"),
    )

    outcome = await scripted_turn(Streamed(Message.agent("done"), chunks))

    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 10}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 20}),
        (EventKind.ASSISTANT_DELTA, {"text": "done"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done", "model": "scripted"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]


async def test_a_failure_flushes_buffered_reasoning_before_the_empty_finish(monkeypatch):
    """The failure path flushes the reasoning channel too: a held fragment
    reaches the front as ASSISTANT_REASONING before the empty finish."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    chunks = (
        Delta(kind=DeltaKind.REASONING, text="r" * 10),
        Delta(kind=DeltaKind.REASONING, text="r" * 50),
    )

    outcome = await scripted_turn(Streamed(ProviderError("boom"), chunks))

    assert isinstance(outcome.failure, ProviderError)
    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 10}),
        (EventKind.ASSISTANT_REASONING, {"text": "r" * 50}),
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
        (EventKind.ERROR, {"category": "provider", "text": "boom"}),
        (EventKind.TURN_FINISHED, {"reply": "", "error": "provider"}),
    ]


class HangingModel:
    """A model double that never finishes: only the wall can end its call."""

    async def complete(self, messages, *, spec, tools=(), on_delta=None) -> Message:
        await anyio.sleep(30)
        return Message.agent("late")


async def test_a_model_call_over_the_wall_deadline_aborts_the_turn():
    """A call still streaming when ``call_timeout_seconds`` passes is cut: the
    turn closes with its own ``timeout`` category instead of holding the
    session, and the failure reaches the events the front reads."""
    app = AppConfig(plugin_config={"AgentLoop": {"call_timeout_seconds": 0.05}})
    bus = EventBus()
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    async with assembly(plan_of(AgentLoop, config=app), bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        bus.subscribe(collect, name="audit")
        session = Session(id="wall")
        session.append(Message.human("hi"))
        started = anyio.current_time()
        with pytest.raises(ProviderError) as caught:
            await ctx.select(Loop).run_turn(
                ctx, session, model=HangingModel(), spec=ModelSpec(id="hang")
            )
        elapsed = anyio.current_time() - started
        await bus.drain()

    assert caught.value.reason == "timeout"
    assert elapsed < 5.0, "the wall fired, not the double's sleep"
    assert any(
        event.kind == EventKind.ERROR and (event.detail or {}).get("category") == "timeout"
        for event in events
    )
    assert any(
        event.kind == EventKind.TURN_FINISHED and (event.detail or {}).get("error") == "timeout"
        for event in events
    )


class SlowFirstModel:
    """Hangs on its first call, answers on the second."""

    calls: ClassVar[int] = 0

    async def complete(self, messages, *, spec, tools=(), on_delta=None) -> Message:
        type(self).calls += 1
        if type(self).calls == 1:
            await anyio.sleep(30)
        return Message.agent("recovered")


async def test_a_wall_timeout_can_retry_the_call():
    """With ``call_timeout_retries`` the cut call starts over, bounded again;
    the second attempt's reply lands and a RETRY event names the timeout."""
    app = AppConfig(
        plugin_config={"AgentLoop": {"call_timeout_seconds": 0.05, "call_timeout_retries": 1}}
    )
    bus = EventBus()
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    SlowFirstModel.calls = 0
    session = Session(id="retry")
    session.append(Message.human("hi"))
    async with assembly(plan_of(AgentLoop, config=app), bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        bus.subscribe(collect, name="audit")
        await ctx.select(Loop).run_turn(
            ctx, session, model=SlowFirstModel(), spec=ModelSpec(id="slow")
        )
        await bus.drain()

    assert SlowFirstModel.calls == 2
    assert any(
        message.role == "assistant" and message.text == "recovered" for message in session.messages
    )
    assert any(
        event.kind == EventKind.RETRY and (event.detail or {}).get("reason") == "timeout"
        for event in events
    )


class DraftingHangingModel:
    """Streams fragments then hangs on its first call; answers cleanly on the second."""

    calls: ClassVar[int] = 0

    async def complete(self, messages, *, spec, tools=(), on_delta=None) -> Message:
        type(self).calls += 1
        if type(self).calls == 1:
            if on_delta is not None:
                on_delta(Delta(kind=DeltaKind.REASONING, text="draft-thought"))
                on_delta(Delta(kind=DeltaKind.TEXT, text="draft-answer"))
            await anyio.sleep(30)
        if on_delta is not None:
            on_delta(Delta(kind=DeltaKind.REASONING, text="final-thought"))
            on_delta(Delta(kind=DeltaKind.TEXT, text="final-answer"))
        return Message.agent("final-answer")


async def test_a_timeout_retry_rearms_the_sink_so_the_discarded_attempt_does_not_leak():
    """The timed-out attempt's stream state must not reach the committed
    reply: the retry starts on a re-armed sink, so ``reasoning`` holds only
    the successful attempt's thinking instead of concatenating both."""
    app = AppConfig(
        plugin_config={"AgentLoop": {"call_timeout_seconds": 0.05, "call_timeout_retries": 1}}
    )
    bus = EventBus()

    DraftingHangingModel.calls = 0
    session = Session(id="drafting")
    session.append(Message.human("hi"))
    async with assembly(plan_of(AgentLoop, config=app), bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        await ctx.select(Loop).run_turn(
            ctx, session, model=DraftingHangingModel(), spec=ModelSpec(id="drafting")
        )
        await bus.drain()

    assert DraftingHangingModel.calls == 2
    last = session.messages[-1]
    assert last.role == "assistant"
    assert last.text == "final-answer"
    assert last.reasoning == "final-thought"


async def test_a_failed_model_call_flushes_and_closes_with_an_empty_reply():
    """A call that dies mid-stream still closes the front's live block: the
    text it streamed is flushed, one ASSISTANT_FINISHED carries an empty
    reply, and the original exception propagates. The turn closes with
    TURN_FINISHED as well -- the ribbon must not keep running for it."""
    outcome = await scripted_turn(Streamed(ProviderError("boom"), body("partial")))

    assert isinstance(outcome.failure, ProviderError)
    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_DELTA, {"text": "partial"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
        (EventKind.ERROR, {"category": "provider", "text": "boom"}),
        (EventKind.TURN_FINISHED, {"reply": "", "error": "provider"}),
    ]
    assert outcome.session.messages[-1].content == "hi", "the failed reply never lands"


class RefusingDeltaBus(EventBus):
    """Allows the live stream's first delta and refuses later ones: the failure
    path's flush is best-effort and must not replace the model's exception."""

    def __init__(self) -> None:
        super().__init__()
        self._deltas = 0

    def emit(self, event: Event) -> None:
        if event.kind is EventKind.ASSISTANT_DELTA:
            self._deltas += 1
            if self._deltas > 1:
                raise BusOverflow("the bus is full")
        super().emit(event)


async def test_a_refused_flush_does_not_mask_the_model_exception(monkeypatch):
    """The failed call's flush is best-effort: a bus that refuses the streamed
    text must not replace the provider's own exception. The finish is still
    attempted, so the front can close its live block."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    outcome = await scripted_turn(
        Streamed(ProviderError("boom"), body("first", "second")),
        bus=RefusingDeltaBus(),
    )

    assert isinstance(outcome.failure, ProviderError)
    assert str(outcome.failure) == "boom"
    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_DELTA, {"text": "first"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
        (EventKind.ERROR, {"category": "provider", "text": "boom"}),
        (EventKind.TURN_FINISHED, {"reply": "", "error": "provider"}),
    ]


async def test_a_streamed_tool_round_keeps_its_explanatory_text(monkeypatch):
    """A tool-calling round streams its explanation first: the finish closes it
    before the tool events, then the round runs, then the final reply streams
    and closes before TURN_FINISHED."""
    monkeypatch.setattr("coco.api.provider.time.monotonic", lambda: 0.0)
    first = Message.agent("Let me look", tool_calls=(ToolCall(id="t1", name="read_thing"),))

    outcome = await scripted_turn(
        Streamed(first, body("Let me look")),
        Streamed(Message.agent("done"), body("do", "ne")),
    )

    assert [(e.kind, settled(e.detail)) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t"}),
        (EventKind.ASSISTANT_DELTA, {"text": "Let me look"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "Let me look"}),
        (EventKind.TOOL_STARTED, {"call": "t1", "tool": "read_thing", "args": "{}"}),
        (EventKind.TOOL_FINISHED, {"call": "t1", "tool": "read_thing", "result": "the content"}),
        (EventKind.ASSISTANT_DELTA, {"text": "do"}),
        (EventKind.ASSISTANT_DELTA, {"text": "ne"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": "done"}),
        (EventKind.TURN_FINISHED, {"reply": "done"}),
    ]
    [finish] = [e for e in outcome.events if e.kind is EventKind.TOOL_FINISHED]
    assert finish.detail is not None
    assert float(finish.detail["duration"]) >= 0.0, "the executed call is timed"
    assert [m.content for m in outcome.session.messages] == [
        "hi",
        "Let me look",
        "the content",
        "done",
    ]
    assert outcome.failure is None


class Cancelled(BaseException):
    """Stands in for the backend's cancellation: trio's ``Cancelled`` has no
    public constructor outside a real cancel scope, and the loop treats every
    ``BaseException`` the same way."""


async def test_a_cancelled_model_call_flushes_and_closes_with_an_empty_reply():
    """Cancellation is a BaseException, not an Exception: the failure path
    still flushes the streamed text, emits one empty finish, and the original
    cancellation propagates unmasked. The turn then closes with TURN_FINISHED
    too -- without it the ribbon would keep its clock running for a turn no
    longer behind it, which reads as a hung app."""
    outcome = await scripted_turn(Streamed(Cancelled("cancelled"), body("partial")))

    assert isinstance(outcome.failure, Cancelled)
    assert [(e.kind, e.detail) for e in outcome.events] == [
        (EventKind.TURN_STARTED, {"session": "t", "model": "scripted"}),
        (EventKind.ASSISTANT_DELTA, {"text": "partial"}),
        (EventKind.ASSISTANT_FINISHED, {"reply": ""}),
        (EventKind.TURN_FINISHED, {"reply": ""}),
    ]
    assert outcome.session.messages[-1].content == "(turn interrupted)"
    assert outcome.session.messages[-2].content == "hi", "the cancelled reply never lands"
    assert outcome.session.messages[-1].role == "assistant"


async def test_a_cancel_before_the_first_reply_closes_the_prompt():
    """Cancelling while the model is still thinking leaves the human prompt
    as the ledger's last message; the next request would carry it as pending
    work and the model would resume the cancelled task. The turn closes the
    prompt with a placeholder assistant message so the next prompt stands
    alone."""
    outcome = await scripted_turn(Streamed(Cancelled("cancelled"), body()))

    assert isinstance(outcome.failure, Cancelled)
    assert [m.content for m in outcome.session.messages] == [
        "hi",
        "(turn interrupted)",
    ]
    assert outcome.session.messages[-1].role == "assistant"


async def test_an_interrupt_mid_round_fills_the_open_call_and_still_closes():
    """A gate dying mid-approval leaves the tool call unanswered; the repair
    fills it with ``(turn interrupted)``. The turn still closes with an empty
    TURN_FINISHED so the front leaves its live state."""
    outcome = await scripted_turn(
        Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
        Message.agent("unreached"),
        loop_config={"permissions": {"read_thing": "ask"}},
        gate=True,
        gate_raises=True,
    )

    assert isinstance(outcome.failure, ProviderError)
    assert outcome.session.messages[2].content == "(turn interrupted)"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [e.detail for e in errors] == [
        {"category": "provider", "text": "the UI died mid-approval"}
    ]
    finishes = [e for e in outcome.events if e.kind is EventKind.TURN_FINISHED]
    assert [e.detail for e in finishes] == [{"reply": "", "error": "provider"}]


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

    assert StubSeat.asked == [
        ("write_thing", "write_thing · x=1"),
        ("write_thing", "write_thing · y=2"),
    ], "the gate saw the calls one at a time, in call order"
    # Execution order is the scheduler's: parallel children start in either order.
    assert sorted(WriteTool.ran_with, key=sorted) == [{"x": 1}, {"y": 2}]
    assert [m.content for m in outcome.session.messages[2:4]] == ["the content", "the content"]
    assert outcome.session.messages[-1].content == "done"


async def test_a_mixed_batch_lands_the_ledger_in_call_order():
    """Three calls -- approved, refused by policy, approved: the round's tool
    messages read in call position, the executed results and the denial
    interleaved by where each call sits. The two reads carry different
    arguments: an exact repeat would be deduplicated."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="t1", name="read_thing"),
                ToolCall(id="t2", name="write_thing"),
                ToolCall(id="t3", name="read_thing", arguments='{"x": 3}'),
            ),
        ),
        Message.agent("done"),
    )

    assert [m.content for m in outcome.session.messages[2:5]] == [
        "the content",
        "(denied: write_thing needs approval and no UI is attached)",
        "the content",
    ]
    # Execution order is the scheduler's: the two reads ran, each with its own arguments.
    assert sorted(ThingTool.ran_with, key=sorted) == [{}, {"x": 3}]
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
    StubSeat.asked = []
    events: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx):
            async def handler(event: Event) -> None:
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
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
        turn = partial(
            loop.run_turn, ctx, outcome.session, model=ScriptedModel(), spec=ModelSpec(id="scripted")
        )
        async with anyio.create_task_group() as tg:
            tg.start_soon(turn)
            started = anyio.Event()
            ParkTool.started = started
            await started.wait()
            tg.cancel_scope.cancel()
        await bus.drain()

    assert [(e.kind, e.detail) for e in events if e.kind is EventKind.TURN_FINISHED] == [
        (EventKind.TURN_FINISHED, {"reply": ""})
    ], "the cancelled turn still closes the front's live state"
    assert [(m.role, m.tool_call_id, m.content) for m in outcome.session.messages[2:4]] == [
        ("tool", "t2", "the content"),
        ("tool", "t1", "(turn interrupted)"),
    ]


async def test_two_calls_sharing_an_id_keep_their_own_results_in_call_order():
    """Two different-argument calls carrying the same wire id: each runs and
    its own result lands as its own tool message, in call order, both still
    carrying the wire id."""
    outcome = await scripted_turn(
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="c1", name="echo_arg", arguments='{"v": 1}'),
                ToolCall(id="c1", name="echo_arg", arguments='{"v": 2}'),
            ),
        ),
        Message.agent("done"),
        tool_plugin=EchoTools,
    )

    assert outcome.failure is None
    assert [(m.role, m.tool_call_id, m.content) for m in outcome.session.messages[2:4]] == [
        ("tool", "c1", "echoed 1"),
        ("tool", "c1", "echoed 2"),
    ]
    assert sorted(d["v"] for d in EchoArgTool.ran_with) == [1, 2]
    assert outcome.session.messages[-1].content == "done"


async def test_a_cancelled_batch_with_shared_ids_keeps_distinct_results_and_fills_the_rest():
    """Cancelling mid-batch when every call shares one id: the two completed
    calls keep their distinct results in call order, and the parked call fills
    with ``(turn interrupted)``."""
    reply = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="c1", name="echo_arg", arguments='{"v": 1}'),
            ToolCall(id="c1", name="echo_arg", arguments='{"v": 2}'),
            ToolCall(id="c1", name="park_thing"),
        ),
    )
    ScriptedModel.script = [reply, Message.agent("unreached")]
    ScriptedModel.tools_seen = []
    EchoArgTool.ran_with = []
    ParkTool.ran_with = []
    ParkTool.started = anyio.Event()
    events: list[Event] = []

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx):
            async def handler(event: Event) -> None:
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        "agent-audit": entry("agent-audit", Audit),
        "park-tools": entry("park-tools", ParkTools),
        "echo-tools": entry("echo-tools", EchoTools),
    }
    app = AppConfig()
    plan = solve(list(found), found, app, "p")
    outcome = TurnOutcome(Session(id="t"), events, None)
    outcome.session.append(Message.human("hi"))
    bus = EventBus()

    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        turn = partial(
            loop.run_turn, ctx, outcome.session, model=ScriptedModel(), spec=ModelSpec(id="scripted")
        )
        async with anyio.create_task_group() as tg:
            tg.start_soon(turn)
            await ParkTool.started.wait()
            while len(EchoArgTool.ran_with) < 2:
                await anyio.sleep(0)
            tg.cancel_scope.cancel()
        await bus.drain()

    assert [(e.kind, e.detail) for e in events if e.kind is EventKind.TURN_FINISHED] == [
        (EventKind.TURN_FINISHED, {"reply": ""})
    ], "the cancelled turn still closes the front's live state"
    assert [(m.tool_call_id, m.content) for m in outcome.session.messages[2:5]] == [
        ("c1", "echoed 1"),
        ("c1", "echoed 2"),
        ("c1", "(turn interrupted)"),
    ]


def test_fill_answers_a_dangling_call_whose_id_matches_an_earlier_round():
    """An id answered in an earlier round never marks a later call with the
    same id answered: the dangling call fills with the reason."""
    loop = AgentLoop()
    session = Session(id="t")
    session.append(Message.human("earlier"))
    session.append(Message.agent("old", tool_calls=(ToolCall(id="call_1", name="read_thing"),)))
    session.append(Message.tool("call_1", "old result"))
    session.append(Message.human("new"))
    session.append(Message.agent("again", tool_calls=(ToolCall(id="call_1", name="read_thing"),)))

    loop._fill(session, "(turn interrupted)")

    assert [(m.role, m.tool_call_id, m.content) for m in session.messages] == [
        ("user", None, "earlier"),
        ("assistant", None, "old"),
        ("tool", "call_1", "old result"),
        ("user", None, "new"),
        ("assistant", None, "again"),
        ("tool", "call_1", "(turn interrupted)"),
    ]


def test_a_short_approval_preview_summarizes_unknown_arguments():
    """A call with no known scalar argument reads as ``name · key=value``
    rather than raw JSON."""
    args = {"x": 1}

    assert _approval_preview("write_thing", args, '{"x": 1}') == "write_thing · x=1"
    mixed = {"x": 1, "flag": True}
    assert _approval_preview("write_thing", mixed, json.dumps(mixed)) == "write_thing · x=1, flag=true"
    assert _approval_preview("noop", {}, "{}") == "noop"


def test_a_long_argument_value_is_capped_in_the_summary():
    """One long argument does not crowd out the rest of the summary."""
    args = {"content": "a" * 200, "x": 1}

    text = _approval_preview("write_thing", args, json.dumps(args))

    assert text == "write_thing · content=" + "a" * 79 + "…, x=1"


def test_a_short_call_with_a_known_scalar_speaks_the_value():
    """A command the operator can read beats JSON: the compact preview names
    the tool, then the value itself -- same for the other scalar shapes."""
    assert (
        _approval_preview("run_command", {"command": "rm -rf build/"}, '{"command": "rm -rf build/"}')
        == "run_command · rm -rf build/"
    )
    assert _approval_preview("read_file", {"path": "a.txt"}, '{"path": "a.txt"}') == "read_file · a.txt"


def test_a_multiline_scalar_keeps_the_one_line_form():
    """A multi-line command collapses onto one readable line."""
    args = {"command": "echo one\necho two"}

    assert _approval_preview("run_command", args, json.dumps(args)) == "run_command · echo one echo two"


def test_a_long_edit_preview_renders_the_change_as_a_diff():
    """An edit's approval shows the hunks rather than a JSON line clipped
    mid-token: the operator decides on the change itself. Head and tail both
    survive the clip."""
    old = "def f():\n    return 1\n" + "stable = 0\n" * 40 + "last = 1\n"
    new = "def f():\n    return 2\n" + "stable = 0\n" * 40 + "last = 2\n"
    args = {"path": "src/mod.py", "old_string": old, "new_string": new}

    text = _approval_preview("edit_file", args, json.dumps(args))

    assert text.startswith("edit_file\n--- a/src/mod.py\n+++ b/src/mod.py\n")
    assert "-    return 1" in text
    assert "+    return 2" in text
    assert "+last = 2" in text, "the tail of the hunk survives the clip"


def test_a_long_command_preview_stays_the_readable_line():
    """A long call without edit pairs keeps the readable command line, clipped
    head-and-tail at the approval clip instead of switching to JSON."""
    args = {"command": "uv run pytest -q " + "tests/test_core.py " * 40}

    text = _approval_preview("run_command", args, json.dumps(args))

    assert text.startswith("run_command · uv run pytest -q tests/test_core.py ")
    assert "\n…(clipped " in text, "one head-and-tail clip on the readable line"
    assert text.endswith("tests/test_core.py")


def test_an_old_state_file_migrates_to_the_state_home(coco_home, tmp_path, monkeypatch):
    """A pre-state-home state.yaml moves on the first read: the remembered
    selection lands intact in the state home, the old file is gone."""
    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path / "state"))
    (coco_home / "state.yaml").write_text("chat:\n  model: a/b\n  history:\n  - hello\n")

    assert read_selection() == "a/b"
    assert not (coco_home / "state.yaml").exists()
    assert (tmp_path / "state" / "state.yaml").exists()


def test_the_front_walks_the_plugin_ring():
    """The front reads and writes through the adapters the plugin hands over:
    a submitted line lands in the plugin's ring and the walk sees it."""
    ring = ["older"]
    saved: list[str] = []

    def current() -> list[str]:
        return list(ring)

    def append(line: str) -> None:
        ring.append(line)
        saved.append(line)

    app = ChatApp(Bridge(), history_of=current, on_history=append)

    app._remember("x")

    assert saved == ["x"]
    assert ring == ["older", "x"]
    assert app._ring() == ["older", "x"]
    assert app._cursor == 2


def test_a_changed_plugin_ring_resets_the_walk():
    """A session switch that happened plugin-side shows up as a different
    ring; the walk resets to the bottom instead of pointing into the old one."""
    rings = iter([["older"], ["newer"]])
    app = ChatApp(Bridge(), history_of=lambda: next(rings))
    app._history = ["older"]
    app._cursor = 0

    assert app._ring() == ["older"], "the same ring keeps the walk"
    assert app._ring() == ["newer"], "a different ring resets it"
    assert app._cursor == 1


def test_an_absent_plugin_keeps_a_process_local_ring():
    """No adapters: the ring lives and walks in this process, and the adjacent
    dupe collapses as usual."""
    app = ChatApp(Bridge())

    app._remember("one")
    app._remember("two")
    app._remember("two")

    assert app._ring() == ["one", "two"]
    assert app._cursor == 2


def test_a_failing_history_write_keeps_the_submitted_line_in_the_ring():
    """Persistence is best-effort: an unwritable file must not crash the
    front or lose the line the user just submitted."""
    def explode(_line):
        raise OSError("disk full")

    app = ChatApp(Bridge(), on_history=explode)

    app._remember("still here")

    assert app._ring() == ["still here"]


async def test_cache_usage_rides_finish_detail_snapshot_and_guard():
    """Anthropic-style additive cache accounting sums to the full prompt in
    ASSISTANT_FINISHED, the turn snapshot and GUARD detail; the cache portions
    stay visible beside the total."""
    cached_usage = {
        "input_tokens": 10,
        "output_tokens": 2,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20,
    }

    class Stopping(RecordingGuard):
        verdicts: ClassVar[list[TurnVerdict | None]] = [
            TurnVerdict("stop", "progress", "enough")
        ]

    outcome = await scripted_turn(
        replace(
            Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing"),)),
            usage=cached_usage,
        ),
        Message.agent("done"),
        guard=Stopping,
        loop_config={"max_rounds": 5},
    )

    finishes = [e for e in outcome.events if e.kind is EventKind.ASSISTANT_FINISHED]
    assert finishes[0].detail == {
        "reply": "",
        "model": "scripted",
        "input_tokens": 130,
        "output_tokens": 2,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20,
    }
    [snapshot] = Stopping.snapshots
    assert snapshot.input_tokens == 130
    assert snapshot.output_tokens == 2
    assert snapshot.cache_read_input_tokens == 100
    assert snapshot.cache_creation_input_tokens == 20
    guards = [e for e in outcome.events if e.kind is EventKind.GUARD]
    assert guards[0].detail is not None
    assert guards[0].detail["input_tokens"] == 130
    assert guards[0].detail["cache_read_input_tokens"] == 100
    assert guards[0].detail["cache_creation_input_tokens"] == 20


async def test_a_session_cache_policy_gets_the_session_id_as_its_cache_key():
    from coco.agent.loop import _cache_keyed_spec

    session = Session(id="session-9")
    spec = ModelSpec(id="m", cache=CachePolicy(enabled=True))
    keyed = _cache_keyed_spec(session, spec)
    assert keyed.cache is not None and keyed.cache.key == "session-9"
    explicit = ModelSpec(id="m", cache=CachePolicy(enabled=True, key="fixed"))
    fixed = _cache_keyed_spec(session, explicit).cache
    assert fixed is not None and fixed.key == "fixed"
    disabled = ModelSpec(id="m", cache=CachePolicy(enabled=False))
    assert _cache_keyed_spec(session, disabled) is disabled
