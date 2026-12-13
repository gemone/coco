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
    ThingTool.result = "the content"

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


# --- the reviewer's tool loop -------------------------------------------------------


def tool_call(call_id: str, name: str, arguments: str = "{}") -> Message:
    """One assistant reply carrying a single tool call."""
    return Message.agent("", tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),))


def reviews(outcome: Outcome) -> list[Mapping[str, Any]]:
    """The review events' details, in delivery order."""
    return [detail(event) for event in outcome.events if event.kind == "plan-loop.review"]


async def test_the_reviewer_inspects_the_artifacts_with_read_tools(tmp_path, monkeypatch):
    """The reviewer gets the turn's read-only tools and the statically allowed
    command tool; a tool round is fed back before the verdict call."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(
            text("# Plan\n1. do the thing"),
            text("done"),
            tool_call("r1", "read_thing"),
            text('{"verdict": "pass"}'),
        )

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    assert ThingTool.ran_with == [{}], "the reviewer read the artifact"
    review_tools = ScriptedModel.tools_seen[2]
    assert review_tools is not None
    names = [tool.name for tool in review_tools]
    assert "read_thing" in names
    assert "run_command" in names
    assert "write_thing" not in names, "non-read-only, non-command tools stay out"
    follow_up = ScriptedModel.messages_seen[3]
    assert follow_up[-1].role == "tool"
    assert follow_up[-1].text == "the content"
    tools_used = [e for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert len(tools_used) == 1
    assert detail(tools_used[0])["tool"] == "read_thing"
    assert detail(tools_used[0])["allowed"] is True
    assert detail(tools_used[0])["chars"] == len("the content")
    assert reviews(outcome)[-1]["tool_calls"] == 1


async def test_the_reviewer_runs_only_statically_allowed_commands(tmp_path, monkeypatch):
    """A statically allowed command runs; one no rule settles is refused as
    result text, so the reviewer sees why."""
    monkeypatch.chdir(tmp_path)
    calls = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="r1", name="run_command", arguments='{"command": "ls"}'),
            ToolCall(
                id="r2",
                name="run_command",
                arguments='{"command": "touch /tmp/plan-loop-side"}',
            ),
        ),
    )
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), calls, text('{"verdict": "pass"}'))

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [{"command": "ls"}], "only the allowed command ran"
    review_tools = ScriptedModel.tools_seen[2]
    assert review_tools is not None
    assert "run_command" in [tool.name for tool in review_tools]
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert "ran" in tool_texts
    assert any(text.startswith("(denied:") for text in tool_texts)
    used = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert [entry["allowed"] for entry in used] == [True, False]
    assert "no static allow rule" in used[1]["reason"]


async def test_a_policy_denied_tool_is_not_offered_to_the_reviewer(tmp_path, monkeypatch):
    """A tool the permission table denies is absent from the reviewer's toolset
    entirely, not merely refused when called."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "permissions": {"read_thing": "deny"}}
    ) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), text('{"verdict": "pass"}'))

    assert outcome.session.messages[-1].text == "done"
    review_tools = ScriptedModel.tools_seen[2]
    assert review_tools is not None
    names = [tool.name for tool in review_tools]
    assert "read_thing" not in names
    assert "run_command" in names


async def test_review_tools_false_restores_the_tool_less_call(tmp_path, monkeypatch):
    """``review_tools: false`` is the original single tool-less review call."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2}, plan_config={"review_tools": False}
    ) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), text('{"verdict": "pass"}'))

    assert outcome.session.messages[-1].text == "done"
    assert len(ScriptedModel.messages_seen) == 3
    assert ScriptedModel.tools_seen[2] is None
    assert "read-only tools" not in ScriptedModel.specs_seen[2].system, (
        "the tool-less review is not told to use tools it was not given"
    )


async def test_a_tool_call_on_the_last_review_call_fails_open(tmp_path, monkeypatch):
    """The last review call is tool-less and must answer; a tool call there is
    an over-budget error, reported and fail-open."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2}, plan_config={"review_tool_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), tool_call("r1", "read_thing"))

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    assert ScriptedModel.tools_seen[2] is None, "the only review call is tool-less"
    assert ThingTool.ran_with == [], "the late call never ran"
    assert reviews(outcome)[-1]["verdict"] == "error"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


async def test_the_review_tool_call_budget_caps_execution(tmp_path, monkeypatch):
    """``review_tool_calls`` bounds the attempts that run; the rest answer with
    the budget marker and the review continues to its verdict."""
    monkeypatch.chdir(tmp_path)
    calls = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="r1", name="read_thing", arguments="{}"),
            ToolCall(id="r2", name="read_thing", arguments="{}"),
        ),
    )
    async with plan_assembly(
        loop_config={"finish_retries": 2}, plan_config={"review_tool_calls": 1}
    ) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), calls, text('{"verdict": "pass"}'))

    assert outcome.session.messages[-1].text == "done"
    assert ThingTool.ran_with == [{}], "only the first attempt ran"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert any("budget exhausted" in text for text in tool_texts)
    assert [detail(e)["allowed"] for e in outcome.events if e.kind == "plan-loop.review_tool"] == [
        True,
        False,
    ]


async def test_a_review_tool_error_is_fed_back_as_text(tmp_path, monkeypatch):
    """A tool that raises becomes ``(error: ...)`` in the review conversation;
    the review itself still lands a verdict."""
    monkeypatch.chdir(tmp_path)
    try:
        async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
            ThingTool.raises = RuntimeError
            await run(
                text("# Plan"),
                text("done"),
                tool_call("r1", "read_thing"),
                text('{"verdict": "pass"}'),
            )
    finally:
        ThingTool.raises = None

    assert outcome.session.messages[-1].text == "done"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert tool_texts == ["(error: boom)"]
    assert reviews(outcome)[-1]["verdict"] == "pass"


async def test_invalid_review_arguments_are_refused_as_text(tmp_path, monkeypatch):
    """Malformed arguments never raise out of the review: the reviewer reads
    the refusal and answers the verdict."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            text("done"),
            tool_call("r1", "read_thing", "not json"),
            text('{"verdict": "pass"}'),
        )

    assert outcome.session.messages[-1].text == "done"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert tool_texts and tool_texts[0].startswith("(invalid arguments:")
    used = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert used[0]["allowed"] is False
    assert used[0]["reason"] == "invalid arguments"


async def test_review_results_clip_to_the_configured_budget(tmp_path, monkeypatch):
    """``review_tool_chars`` head-and-tail clips one result fed back, keeping
    both edges around a marker that names the dropped count."""
    monkeypatch.chdir(tmp_path)
    try:
        async with plan_assembly(
            loop_config={"finish_retries": 2}, plan_config={"review_tool_chars": 10}
        ) as (_ctx, outcome, run):
            ThingTool.result = "abcdefghij" * 10
            await run(
                text("# Plan"),
                text("done"),
                tool_call("r1", "read_thing"),
                text('{"verdict": "pass"}'),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    [clipped] = tool_texts
    assert clipped.startswith("abcde")
    assert clipped.endswith("fghij")
    assert "clipped 90 chars" in clipped
    assert ThingTool.result not in clipped
    [used] = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert used["chars"] == 100, "the event records the raw result size"


async def test_an_unparsable_review_verdict_is_fail_open(tmp_path, monkeypatch):
    """A verdict that carries no usable JSON is reported and the execution
    reply commits, like a provider failure."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(text("# Plan"), text("done"), text("not a verdict"))

    assert outcome.session.messages[-1].text == "done"
    assert reviews(outcome)[-1]["verdict"] == "error"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


# --- the closing review -------------------------------------------------------------


def closing_script(closing_reply: str, verdict: str) -> tuple[Message, ...]:
    """The over-budget execution script: plan, two tool rounds, close, verdict."""
    return (
        text("# Plan\n1. do the thing"),
        tool_call("t1", "read_thing"),
        tool_call("t2", "read_thing"),
        text(closing_reply),
        text(verdict),
    )


async def test_a_closing_gaps_verdict_rejects_the_close(tmp_path, monkeypatch):
    """A guard stop / round limit close is reviewed with ``closing=True``; gaps
    reject it -- the reply never lands, the marker does, and no repair call
    follows."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(
            *closing_script(
                "closing", '{"verdict": "gaps", "gaps": "the output is wrong"}'
            )
        )

    assert outcome.failure is None
    assert "closing" not in [m.text for m in outcome.session.messages]
    assert outcome.session.messages[-1].text == "(round limit reached)"
    assert [detail(e) for e in outcome.events if e.kind is EventKind.ROLLBACK] == [
        {"reason": "review_rejected"}
    ]
    closing_reviews = reviews(outcome)
    assert closing_reviews[-1]["verdict"] == "gaps"
    assert closing_reviews[-1]["closing"] is True
    assert len(ScriptedModel.messages_seen) == 5, "no repair call follows the rejection"
    assert "# Plan" in plan_file(tmp_path).read_text(), "the plan file is untouched"


async def test_a_closing_pass_commits_the_reply(tmp_path, monkeypatch):
    """A closing review that passes commits the capilogue's reply as usual."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(*closing_script("closing", '{"verdict": "pass"}'))

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "closing"
    assert not [e for e in outcome.events if e.kind is EventKind.ROLLBACK]
    closing_reviews = reviews(outcome)
    assert closing_reviews[-1]["verdict"] == "pass"
    assert closing_reviews[-1]["closing"] is True
    assert len(ScriptedModel.messages_seen) == 5


async def test_a_plan_phase_close_is_not_captured(tmp_path, monkeypatch):
    """A capilogue close while planning is not a plan: the trace records
    ``skipped`` and no plan file is written."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            text("I could not finish the plan"),
        )

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "I could not finish the plan"
    assert not (Path.cwd() / ".agents" / "plans").exists(), "no plan was captured"
    [skipped] = reviews(outcome)
    assert skipped["verdict"] == "skipped"
    assert skipped["closing"] is True


async def test_a_pending_phase_close_is_not_captured(tmp_path, monkeypatch):
    """A close while the plan waits for approval is not a revised plan: the
    plan file keeps the approved text and the trace records ``skipped``."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 1, "max_rounds": 1},
        plan_config={"approval": "manual"},
    ) as (_ctx, outcome, run):
        await run(text("# Plan\n1. do the thing"))
        written = plan_file(Path.cwd()).read_text()

        outcome.session.append(Message.human("more"))
        await run(
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            text("stopped while pending"),
        )

    assert outcome.session.messages[-1].text == "stopped while pending"
    assert plan_file(Path.cwd()).read_text() == written, "the plan file is untouched"
    [skipped] = reviews(outcome)
    assert skipped["verdict"] == "skipped"
    assert skipped["closing"] is True


async def test_the_reviewer_may_not_start_a_background_job(tmp_path, monkeypatch):
    """The reviewer inspects; it does not leave jobs running after the turn."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            text("done"),
            tool_call("r1", "run_command", '{"command": "ls", "background": true}'),
            text('{"verdict": "pass"}'),
        )

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [], "the background call never ran"
    [used] = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert used["allowed"] is False
    assert "background" in used["reason"]
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert any("background" in text for text in tool_texts)


async def test_an_unlisted_reviewer_tool_call_is_unknown(tmp_path, monkeypatch):
    """A tool outside the reviewer's read-only/command set is not offered, so a
    call to it answers as an unknown tool and never runs."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 2}) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            text("done"),
            tool_call("r1", "write_thing"),
            text('{"verdict": "pass"}'),
        )

    assert outcome.session.messages[-1].text == "done"
    assert WriteTool.ran_with == [], "the write tool never ran"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert any(text.startswith("(unknown tool:") for text in tool_texts)


async def test_a_review_can_use_more_than_one_tool_round(tmp_path, monkeypatch):
    """The reviewer may inspect across two rounds; the last call is tool-less
    and must answer."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2}, plan_config={"review_tool_rounds": 3}
    ) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            text("done"),
            tool_call("r1", "read_thing"),
            tool_call("r2", "read_thing"),
            text('{"verdict": "pass"}'),
        )

    assert outcome.session.messages[-1].text == "done"
    assert ThingTool.ran_with == [{}, {}]
    assert len([e for e in outcome.events if e.kind == "plan-loop.review_tool"]) == 2
    assert ScriptedModel.tools_seen[2] is not None
    assert ScriptedModel.tools_seen[3] is not None
    assert ScriptedModel.tools_seen[4] is None, "the last call is tool-less"


async def test_review_tool_char_zero_disables_clipping(tmp_path, monkeypatch):
    """``review_tool_chars: 0`` feeds the full result back; the event still
    records its raw size."""
    monkeypatch.chdir(tmp_path)
    try:
        async with plan_assembly(
            loop_config={"finish_retries": 2}, plan_config={"review_tool_chars": 0}
        ) as (_ctx, outcome, run):
            ThingTool.result = "y" * 500
            await run(
                text("# Plan"),
                text("done"),
                tool_call("r1", "read_thing"),
                text('{"verdict": "pass"}'),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    [tool_message] = [
        m for m in ScriptedModel.messages_seen[3] if m.role == "tool"
    ]
    assert tool_message.text == "y" * 500
    [used] = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert used["chars"] == 500


async def test_a_closing_review_ignores_a_spent_review_budget(tmp_path, monkeypatch):
    """A natural gaps spends ``review_rounds``; the close is still reviewed,
    because it cannot repair and is the last chance to reject."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 2},
        plan_config={"review_rounds": 1},
    ) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            tool_call("t1", "read_thing"),
            text("first"),
            text('{"verdict": "gaps", "gaps": "missing"}'),
            tool_call("t2", "read_thing"),
            tool_call("t3", "read_thing"),
            text("closing"),
            text('{"verdict": "pass"}'),
        )

    assert outcome.session.messages[-1].text == "closing"
    assert [review["verdict"] for review in reviews(outcome)] == ["gaps", "pass"]
    assert reviews(outcome)[-1]["closing"] is True


async def test_a_closing_review_failure_fails_open(tmp_path, monkeypatch):
    """A provider failure during the closing review is reported and the close
    commits, like every other broken gate."""
    from coco.api.errors import ProviderError

    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            text("closing"),
            ProviderError("review boom"),
        )

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "closing"
    assert reviews(outcome)[-1]["verdict"] == "error"
    assert reviews(outcome)[-1]["closing"] is True
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


async def test_a_closing_review_respects_review_false(tmp_path, monkeypatch):
    """``review: false`` disables the closing review too; the close commits and
    no review event is emitted."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1},
        plan_config={"review": False},
    ) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            text("closing"),
        )

    assert outcome.session.messages[-1].text == "closing"
    assert reviews(outcome) == []
    assert len(ScriptedModel.messages_seen) == 4, "no closing review call"


async def test_the_reviewer_sees_the_files_the_turn_wrote(tmp_path, monkeypatch):
    """The harness pre-reads each written path and puts it in the prompt, so a
    reviewer that calls no tools still judges the actual artifact."""
    monkeypatch.chdir(tmp_path)
    try:
        async with plan_assembly(
            loop_config={
                "finish_retries": 2,
                "permissions": {"write_thing": "allow"},
            }
        ) as (_ctx, outcome, run):
            ThingTool.result = "the artifact"
            await run(
                text("# Plan"),
                tool_call("t1", "write_thing", '{"path": "out.txt"}'),
                text("done"),
                text('{"verdict": "pass"}'),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    assert {"path": "out.txt"} in ThingTool.ran_with, "the evidence read ran"
    review_prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "Files the turn wrote (checked now):" in review_prompt
    assert "out.txt" in review_prompt
    assert "the artifact" in review_prompt
    assert reviews(outcome)[-1]["tool_calls"] == 0, "the reviewer did not need its own read"
    evidence = [e for e in outcome.events if e.kind == "plan-loop.review_evidence"]
    assert len(evidence) == 1
    assert detail(evidence[0])["paths"] == ["out.txt"]


async def test_an_empty_close_is_still_reviewed(tmp_path, monkeypatch):
    """The capilogue's empty reply is offered too: the review runs, its gaps
    reject the close, and the marker lands."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            Message.agent(""),
            text('{"verdict": "gaps", "gaps": "the work is incomplete"}'),
        )

    assert outcome.session.messages[-1].text == "(round limit reached)"
    assert reviews(outcome)[-1]["verdict"] == "gaps"
    assert reviews(outcome)[-1]["closing"] is True
    rollbacks = [e.detail for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert rollbacks == [{"reason": "review_rejected"}]


async def test_an_empty_close_that_passes_still_falls_back_to_the_marker(
    tmp_path, monkeypatch
):
    """A pass on an empty close does not make the empty reply land; the marker
    still closes the turn, but the review verdict is recorded."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2, "max_rounds": 1}
    ) as (_ctx, outcome, run):
        await run(
            text("# Plan"),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            Message.agent(""),
            text('{"verdict": "pass"}'),
        )

    assert outcome.session.messages[-1].text == "(round limit reached)"
    assert reviews(outcome)[-1]["verdict"] == "pass"
    assert reviews(outcome)[-1]["closing"] is True
    rollbacks = [e.detail for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert rollbacks == [{"reason": "empty_capilogue"}]


