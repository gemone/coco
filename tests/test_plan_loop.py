"""The plan-executor-review scenario: phases grown on the loop's own valves.

The loop is untouched: one turn, one TURN_STARTED/TURN_FINISHED. The plugin
adds call-time phase notes, a read-only plan phase, a plan file, and a review
call behind the finish gate. The tests drive a real assembly with the shipped
``agent-loop`` plus ``plan-loop`` and scripted replies.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from coco.agent.capabilities import Loop
from coco.agent.loop import AgentLoop
from coco.agent.plan import (
    _REVIEW_SYSTEM,
    PlanLoop,
)
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.models import Event, EventKind, Message, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import ModelSpec
from coco.core.bus import EventBus
from coco.core.resolve import solve

from conftest import assembly, entry
from test_agent import (
    CommandTool,
    CommandTools,
    ScriptedModel,
    ThingTool,
    ThingTools,
    WriteTool,
)

pytestmark = pytest.mark.anyio


class Outcome:
    """What one scripted run produced: the session, the events, the failure."""

    def __init__(self, session: Session, events: list[Event]) -> None:
        self.session = session
        self.events = events
        self.failure: BaseException | None = None

    def kinds(self, kind: EventKind) -> list[Event]:
        return [event for event in self.events if event.kind is kind]


@asynccontextmanager
async def plan_assembly(
    *,
    loop_config: dict[str, Any] | None = None,
    plan_config: dict[str, Any] | None = None,
) -> AsyncGenerator[tuple[Context, Outcome, Any]]:
    """Assemble ``agent-loop`` + ``plan-loop`` + tool stubs over a live bus.

    Yields ``(ctx, outcome, run)``; ``run(*replies)`` drives one turn with the
    given script, drains the bus, and returns the outcome. The plan section is
    enabled unless the caller says otherwise, so a test that wants the inert
    plugin passes ``{"enabled": False}``.
    """
    ScriptedModel.script = []
    ScriptedModel.specs_seen = []
    ScriptedModel.tools_seen = []
    ScriptedModel.on_delta_seen = []
    ScriptedModel.messages_seen = []
    ThingTool.ran_with = []
    WriteTool.ran_with = []
    CommandTool.ran_with = []
    ThingTool.raises = None

    events: list[Event] = []
    bus = EventBus()

    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx: Context) -> None:
            async def handler(event: Event) -> None:
                events.append(event)

            ctx.subscribe(handler, name="audit")

    found = {
        "agent-loop": entry("agent-loop", AgentLoop),
        "plan-loop": entry("plan-loop", PlanLoop),
        "thing-tools": entry("thing-tools", ThingTools),
        "command-tools": entry("command-tools", CommandTools),
        "agent-audit": entry("agent-audit", Audit),
    }
    plan_cfg = {"enabled": True, **(plan_config or {})}
    app = AppConfig(
        plugin_config={
            "agent-loop": dict(loop_config or {}),
            "plan-loop": plan_cfg,
        }
    )
    plan = solve(list(found), found, app, "p")
    outcome = Outcome(Session(id="t"), events)
    outcome.session.append(Message.human("hi"))

    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)

        async def run(*replies: Message) -> Outcome:
            ScriptedModel.script = list(replies)
            try:
                await loop.run_turn(
                    ctx, outcome.session, model=ScriptedModel(), spec=ModelSpec(id="scripted")
                )
            except BaseException as exc:  # a test may script a provider failure
                outcome.failure = exc
            await bus.drain()
            return outcome

        yield ctx, outcome, run


def commands(ctx: Context) -> dict[str, Any]:
    """The plugin commands, keyed by name."""
    caller = getattr(ctx.hook, "commands", None)
    table: dict[str, Any] = {}
    if caller is None:
        return table
    for batch in caller() or ():
        for command in batch:
            table[command.name] = command
    return table


def detail(event: Event) -> Mapping[str, Any]:
    """An event's detail, empty when the event carries none."""
    return event.detail or {}


def exception_text(exc: BaseException) -> str:
    """Every message in an exception group, nested ones included."""
    parts = [str(exc)]
    if isinstance(exc, BaseExceptionGroup):
        parts.extend(exception_text(child) for child in exc.exceptions)
    return "\n".join(parts)


def text(value: str) -> Message:
    return Message.agent(value)


def plan_file(root: Path) -> Path:
    """The one plan file written under ``root``."""
    [path] = list((Path(root) / ".agents" / "plans").glob("*.md"))
    return path


async def test_auto_approval_captures_the_plan_and_executes_it(tmp_path, monkeypatch):
    """Auto approval: the first tool-less reply is the plan, discarded by the
    finish gate; the correction carries it into execution in the same turn;
    the review call passes and only the execution reply lands."""
    monkeypatch.chdir(tmp_path)
    plan = Message.agent("# Plan\n1. do the thing")
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(plan, text("done"), text('{"verdict": "pass"}'))

    assert outcome.failure is None
    assert [m.role for m in outcome.session.messages] == ["user", "assistant"]
    assert outcome.session.messages[-1].text == "done"
    assert len(ScriptedModel.messages_seen) == 3, "plan, execution, review"
    assert ScriptedModel.on_delta_seen == [True, True, False], "the review is not streamed"
    assert ScriptedModel.specs_seen[2].system == _REVIEW_SYSTEM
    assert "Candidate final reply:\ndone" in ScriptedModel.messages_seen[2][-1].text

    corrections = outcome.kinds(EventKind.CORRECTION)
    assert [detail(c)["reason"] for c in corrections] == ["finish_gate"]
    assert "# Plan" in detail(corrections[0])["text"]

    written = plan_file(tmp_path)
    assert written.is_file()
    assert "# Plan" in written.read_text()
    phases = [e for e in outcome.events if e.kind == "plan-loop.phase"]
    assert phases and detail(phases[0])["phase"] == "execute"
    reviews = [e for e in outcome.events if e.kind == "plan-loop.review"]
    assert [detail(r)["verdict"] for r in reviews] == ["pass"]

    # The execution call carried the plan, both as a note and as the correction.
    execute_call = ScriptedModel.messages_seen[1]
    assert "EXECUTION PHASE" in execute_call[-1].text
    assert "# Plan" in execute_call[-1].text


async def test_review_gaps_runs_one_corrective_round(tmp_path, monkeypatch):
    """A gaps verdict rejects the first execution reply and one corrective run
    follows; with review_rounds=1 the corrected reply commits unreviewed."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(
            text("# Plan\n1. fix it"),
            text("first try"),
            text('{"verdict": "gaps", "gaps": "the file was not written"}'),
            text("fixed"),
        )

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "fixed"
    assert len(ScriptedModel.messages_seen) == 4
    corrections = outcome.kinds(EventKind.CORRECTION)
    assert [detail(c)["reason"] for c in corrections] == ["finish_gate", "finish_gate"]
    assert "the file was not written" in detail(corrections[1])["text"]
    assert [detail(r)["verdict"] for r in outcome.events if r.kind == "plan-loop.review"] == ["gaps"]


async def test_manual_approval_waits_for_execute(tmp_path, monkeypatch):
    """Manual approval: the plan commits as the turn's answer; ``/execute``
    moves the next turn into execution, where the review runs."""
    monkeypatch.chdir(tmp_path)
    plan = "# Plan\n1. write it"
    async with plan_assembly(
        loop_config={"finish_retries": 1}, plan_config={"approval": "manual"}
    ) as (ctx, outcome, run):
        await run(text(plan))
        assert outcome.session.messages[-1].text == plan
        assert not outcome.kinds(EventKind.CORRECTION), "manual approval does not reject"
        assert plan_file(Path.cwd()).is_file()

        table = commands(ctx)
        assert (await table["plan"].run(ctx, "show")) == plan
        assert "execution on" in (await table["execute"].run(ctx, ""))

        await run(text("done"), text('{"verdict": "pass"}'))

    assert outcome.session.messages[-1].text == "done"
    execute_call = ScriptedModel.messages_seen[1]
    assert "EXECUTION PHASE" in execute_call[-1].text
    assert plan in execute_call[-1].text


async def test_plan_phase_denies_write_tools_and_shell_commands(tmp_path, monkeypatch):
    """The plan phase refuses non-read-only tools and shell commands that the
    static rules did not approve; read-only tools still run."""
    monkeypatch.chdir(tmp_path)
    denied = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="t1", name="write_thing", arguments="{}"),
            ToolCall(id="t2", name="run_command", arguments='{"command": "touch /tmp/side"}'),
            ToolCall(id="t3", name="read_thing", arguments="{}"),
        ),
    )
    async with plan_assembly(
        loop_config={"finish_retries": 2, "permissions": {"write_thing": "allow"}}
    ) as (_ctx, outcome, run):
        await run(denied, text("# Plan\n1. it"), text("done"), text('{"verdict": "pass"}'))

    assert WriteTool.ran_with == [], "the write never ran"
    assert CommandTool.ran_with == [], "the shell command never ran"
    assert ThingTool.ran_with == [{}], "the read-only tool ran"
    tool_texts = [m.text for m in outcome.session.messages if m.role == "tool"]
    assert any("read-only" in t for t in tool_texts)
    assert any("no shell commands" in t for t in tool_texts)


async def test_a_write_tool_runs_after_the_plan_is_approved(tmp_path, monkeypatch):
    """The denial is a phase rule, not a session-wide one: once execution
    starts the same tool runs."""
    monkeypatch.chdir(tmp_path)
    write = Message.agent(
        "", tool_calls=(ToolCall(id="t1", name="write_thing", arguments="{}"),)
    )
    async with plan_assembly(
        loop_config={"finish_retries": 2, "permissions": {"write_thing": "allow"}}
    ) as (_ctx, _outcome, run):
        await run(text("# Plan\n1. write"), write, text("done"), text('{"verdict": "pass"}'))

    assert WriteTool.ran_with == [{}]


async def test_disabled_plugin_is_inert(tmp_path, monkeypatch):
    """An assembly that lists the plugin but leaves it disabled behaves like
    the plain loop: no phase note, no plan file, no review call."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(plan_config={"enabled": False}) as (_ctx, outcome, run):
        await run(text("hello"))

    assert outcome.session.messages[-1].text == "hello"
    assert len(ScriptedModel.messages_seen) == 1
    assert not [e for e in outcome.events if e.kind.startswith("plan-loop.")]
    assert not (Path.cwd() / ".agents" / "plans").exists()
    assert commands(_ctx) == {}, "a disabled plugin contributes no commands"


async def test_review_failure_is_fail_open(tmp_path, monkeypatch):
    """A review call that raises is reported and the execution reply commits,
    exactly as the finish gate's fail-open contract states."""
    from coco.api.errors import ProviderError

    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(text("# Plan\n1. it"), text("done"), ProviderError("review boom"))

    assert outcome.session.messages[-1].text == "done"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]
    reviews = [e for e in outcome.events if e.kind == "plan-loop.review"]
    assert reviews and detail(reviews[-1])["verdict"] == "error"


async def test_plan_commands_without_a_plan(tmp_path, monkeypatch):
    """Before any turn the commands answer helpfully instead of raising."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (ctx, _outcome, _run):
        table = commands(ctx)
        assert (await table["plan"].run(ctx, "show")) == "(no plan recorded)"
        assert "no plan to execute" in (await table["execute"].run(ctx, ""))


async def test_the_plan_turn_has_one_event_pair(tmp_path, monkeypatch):
    """The phases do not fork the turn: one TURN_STARTED, one TURN_FINISHED,
    one trace."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), text('{"verdict": "pass"}'))

    started = outcome.kinds(EventKind.TURN_STARTED)
    finished = outcome.kinds(EventKind.TURN_FINISHED)
    assert len(started) == len(finished) == 1
    traces = {event.trace_id for event in outcome.events}
    assert len(traces) == 1


async def test_a_revised_plan_in_manual_mode_replaces_the_file(tmp_path, monkeypatch):
    """While the plan waits for approval, a later turn may revise it; the file
    is rewritten and the phase stays pending."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 1}, plan_config={"approval": "manual"}
    ) as (_ctx, _outcome, run):
        await run(text("# Plan v1"))
        await run(text("# Plan v2"))

    written = plan_file(Path.cwd())
    assert "# Plan v2" in written.read_text()
    assert "# Plan v1" not in written.read_text()


async def test_auto_approval_refuses_an_insufficient_finish_budget(tmp_path, monkeypatch):
    """Auto + review with the shipped finish_retries=1 would spend the only
    gate unit on the plan and silently skip the review; setup refuses."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ExceptionGroup) as caught:
        async with plan_assembly(loop_config={"finish_retries": 1}):
            pass
    assert "finish_retries" in exception_text(caught.value)


async def test_the_review_call_keeps_the_turn_params(tmp_path, monkeypatch):
    """The review spec swaps only the system prompt: no provider-specific cap
    key is invented for it."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, _outcome, run):
        await run(text("# Plan"), text("done"), text('{"verdict": "pass"}'))

    assert ScriptedModel.specs_seen[2].params == ScriptedModel.specs_seen[0].params


async def test_a_fenced_review_verdict_is_accepted(tmp_path, monkeypatch):
    """A verdict wrapped in a code fence still counts; the parser tolerates
    fences and prose like the project's own reviewer."""
    monkeypatch.chdir(tmp_path)
    fenced = '```json\n{"verdict": "pass"}\n```'
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), text(fenced))

    assert outcome.session.messages[-1].text == "done"
    assert [detail(r)["verdict"] for r in outcome.events if r.kind == "plan-loop.review"] == [
        "pass"
    ]


async def test_review_budget_resets_on_a_new_turn(tmp_path, monkeypatch):
    """A gaps verdict spends the round for that turn only; the next user turn
    is reviewed afresh."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 3}) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            text("first"),
            text('{"verdict": "gaps", "gaps": "missing"}'),
            text("fixed"),
        )
        outcome.session.append(Message.human("again"))
        await run(text("second"), text('{"verdict": "pass"}'))

    assert outcome.session.messages[-1].text == "second"
    verdicts = [detail(r)["verdict"] for r in outcome.events if r.kind == "plan-loop.review"]
    assert verdicts == ["gaps", "pass"]


async def test_plan_command_resets_after_execution(tmp_path, monkeypatch):
    """``/plan`` enters planning even when the section starts in execution,
    and a following turn captures a fresh plan."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2}, plan_config={"plan": False}
    ) as (ctx, _outcome, run):
        await run(text("first"), text('{"verdict": "pass"}'))
        table = commands(ctx)
        assert "plan phase on" in (await table["plan"].run(ctx, ""))
        await run(text("# Fresh plan"), text("done"), text('{"verdict": "pass"}'))

    assert plan_file(Path.cwd()).read_text().startswith("# plan")
    assert "# Fresh plan" in plan_file(Path.cwd()).read_text()
