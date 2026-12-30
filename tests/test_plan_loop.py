"""The plan-executor-review scenario: phases grown on the loop's own valves.

The loop is untouched: one turn, one TURN_STARTED/TURN_FINISHED. The plugin
adds call-time phase notes, a read-only plan phase over a structured YAML
plan, a measured work log, a strict review report, and a fixed
``PLAN -> EXECUTE -> REVIEW`` state machine. The tests drive a real assembly
with the shipped ``agent-loop`` plus ``plan-loop`` and scripted replies.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest
from coco.agent.capabilities import Loop
from coco.agent.loop import AgentLoop
from coco.agent.plan import (
    _REVIEW_SYSTEM,
    PlanLoop,
    _parse_plan,
    _stat_path,
)
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.models import Event, EventKind, Message, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import ModelSpec
from coco.api.tools import Tool, ToolPlugin
from coco.api.yaml import dumps
from coco.core.bus import EventBus
from coco.core.resolve import solve
from coco.tools.builtin import ReadFile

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


class PlanReaderTool(ThingTool):
    """The path-reading stub, named and shaped like the shipped ``read_file``.

    It inherits ThingTool's shared state (``result``, ``ran_with``, ``missing``,
    ``raises``), so the plan tests keep using those knobs; only the name and
    the ``path`` schema differ, which is what the harness's reader selection
    looks for.
    """

    name = "read_file"
    description = "reads one path"
    parameters: Mapping[str, Any] = MappingProxyType(
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "the path to read"},
            },
        }
    )


class PlanReaderTools(ToolPlugin):
    """Contributes the path-reading stub through the tools extension point."""

    read_file = PlanReaderTool()

    @hookimpl
    def tools(self) -> list[Tool]:
        return [PlanReaderTools.read_file]


class Outcome:
    """What one scripted run produced: the session, the events, the failure."""

    def __init__(self, session: Session, events: list[Event]) -> None:
        self.session = session
        self.events = events
        self.failure: BaseException | None = None

    def kinds(self, kind: EventKind) -> list[Event]:
        return [event for event in self.events if event.kind is kind]

    def own(self, kind: str) -> list[Event]:
        return [event for event in self.events if event.kind == kind]


@asynccontextmanager
async def plan_assembly(
    *,
    loop_config: dict[str, Any] | None = None,
    plan_config: dict[str, Any] | None = None,
    reader: bool | Tool = True,
) -> AsyncGenerator[tuple[Context, Outcome, Any]]:
    """Assemble ``agent-loop`` + ``plan-loop`` + tool stubs over a live bus.

    Yields ``(ctx, outcome, run)``; ``run(*replies)`` drives one turn with the
    given script, drains the bus, and returns the outcome. The plan section is
    enabled unless the caller says otherwise, so a test that wants the inert
    plugin passes ``{"enabled": False}``. The loop's ``finish_retries``
    defaults to the minimum the auto plan flow needs (``2 + 2*review_rounds``).
    ``reader=False`` omits the path-reading stub to exercise measurement
    without a content head; a ``Tool`` is contributed as the reader in place
    of the stub.
    """
    ScriptedModel.script = []
    ScriptedModel.specs_seen = []
    ScriptedModel.tools_seen = []
    ScriptedModel.on_delta_seen = []
    ScriptedModel.messages_seen = []
    ThingTool.ran_with = []
    ThingTool.missing = set()
    WriteTool.ran_with = []
    CommandTool.ran_with = []
    CommandTool.result = "ran"
    CommandTool.exits = {}
    CommandTool.raises = None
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
    if isinstance(reader, bool):
        if reader:
            found["plan-reader"] = entry("plan-reader", PlanReaderTools)
    else:
        tool = reader

        class FixedReaderTools(ToolPlugin):
            """Contributes one given tool as the harness's reader."""

            @hookimpl
            def tools(self) -> list[Tool]:
                return [tool]

        found["plan-reader"] = entry("plan-reader", FixedReaderTools)
    plan_cfg = {"enabled": True, **(plan_config or {})}
    loop_cfg = {"finish_retries": 6, **(loop_config or {})}
    app = AppConfig(
        plugin_config={
            "agent-loop": loop_cfg,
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


def reviews(outcome: Outcome) -> list[Mapping[str, Any]]:
    """The review events' details, in delivery order."""
    return [detail(event) for event in outcome.events if event.kind == "plan-loop.review"]


def phases(outcome: Outcome) -> list[Mapping[str, Any]]:
    """The phase events' details, in delivery order."""
    return [detail(event) for event in outcome.events if event.kind == "plan-loop.phase"]


# -- plan and report helpers ---------------------------------------------------


def plan_doc(
    *,
    goal: str = "do it",
    requirements: list[dict[str, Any]] | None = None,
    steps: list[dict[str, Any]] | None = None,
    acceptance: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A plan mapping; the default is one step that does the thing."""
    doc: dict[str, Any] = {"goal": goal}
    if requirements is not None:
        doc["requirements"] = requirements
    doc["steps"] = (
        steps if steps is not None else [{"id": "S1", "action": "do the thing"}]
    )
    if acceptance is not None:
        doc["acceptance"] = acceptance
    return doc


def plan_yaml(**kwargs: Any) -> str:
    """A fenced YAML plan built from :func:`plan_doc`."""
    return f"```yaml\n{dumps(plan_doc(**kwargs))}```"


def report_json(
    plan: str,
    *,
    verdict: str = "pass",
    requirements: list[dict[str, Any]] | None = None,
    steps: list[dict[str, Any]] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
    checks: list[dict[str, Any]] | None = None,
    gaps: list[dict[str, Any]] | None = None,
) -> str:
    """A complete review report for ``plan`` and the scripted work log.

    Defaults cover every plan step, requirement, artifact and check so a test
    only spells out what it changes. A ``gaps`` verdict with no gaps gets one
    generic gap, since the parser refuses an empty gaps report.
    """
    parsed = _parse_plan(plan, 16000)
    limits = {
        acceptance.artifact: acceptance.max_bytes
        for acceptance in parsed.acceptance
        if acceptance.artifact is not None
    }
    if requirements is None:
        requirements = [
            {"id": requirement.id, "status": "met", "evidence": "ok"}
            for requirement in parsed.requirements
        ]
    if steps is None:
        steps = [
            {"id": step.id, "status": "done", "evidence": "ok"}
            for step in parsed.steps
        ]
    if artifacts is None:
        artifacts = [
            {
                "path": path,
                "exists": True,
                "size": 10,
                "limit": limits.get(path),
                "status": "pass",
            }
            for path in parsed.artifact_paths
        ]
    if checks is None:
        checks = []
        for step in parsed.steps:
            if step.check is not None:
                checks.append(
                    {
                        "id": step.id,
                        "command": step.check,
                        "ran": True,
                        "exit": 0,
                        "status": "pass",
                        "output_head": "",
                    }
                )
        for acceptance in parsed.acceptance:
            if acceptance.check is not None:
                checks.append(
                    {
                        "id": acceptance.id,
                        "command": acceptance.check,
                        "ran": True,
                        "exit": 0,
                        "status": "pass",
                        "output_head": "",
                    }
                )
            elif acceptance.artifact is not None:
                checks.append(
                    {
                        "id": acceptance.id,
                        "command": None,
                        "ran": True,
                        "exit": None,
                        "status": "pass",
                        "output_head": "",
                    }
                )
    if gaps is None:
        gaps = []
    if verdict == "gaps" and not gaps:
        source = parsed.steps[0].id if parsed.steps else "work"
        gaps = [
            {
                "id": "G1",
                "source": source,
                "problem": "the work is incomplete",
                "fix": "complete it",
            }
        ]
    return json.dumps(
        {
            "verdict": verdict,
            "requirements": requirements,
            "steps": steps,
            "artifacts": artifacts,
            "checks": checks,
            "gaps": gaps,
        }
    )


def fenced(report: str) -> str:
    return f"```json\n{report}\n```"


# -- the plan parser -----------------------------------------------------------


def test_the_parser_accepts_prose_numeric_ids_and_round_trips() -> None:
    """Prose around the fence is tolerated; ids may be integers; the canonical
    YAML reloads to the same plan."""
    reply = (
        "Here is the plan you asked for:\n\n"
        "```yaml\n"
        "goal: ship it\n"
        "requirements:\n"
        "  - {id: 1, text: stay under the limit}\n"
        "steps:\n"
        "  - {id: 1, action: inspect}\n"
        "  - {id: 2, action: write, depends_on: [1], files: [/app/out.c]}\n"
        "acceptance:\n"
        "  - {id: 3, artifact: /app/out.c, max_bytes: 5000}\n"
        "```\n"
        "Done."
    )
    plan = _parse_plan(reply, 16000)
    assert plan.goal == "ship it"
    assert plan.requirements[0].id == "1"
    assert plan.step_ids == ("1", "2")
    assert plan.artifact_paths == ("/app/out.c",)
    assert plan.step_for_path("/app/out.c") == "2"
    canonical = plan.as_yaml()
    assert "```" not in canonical
    assert _parse_plan(f"```yaml\n{canonical}```", 16000) == plan


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("no fence here", "```yaml fenced block"),
        (
            "```yaml\ngoal: [unclosed\nsteps:\n  - id: S1\n    action: a\n```",
            "not valid YAML",
        ),
        (
            "```yaml\nsteps:\n  - id: S1\n    action: a\n```",
            "goal",
        ),
        (
            "```yaml\ngoal: g\nsteps: []\n```",
            "steps",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\nbogus: x\n```",
            "unknown keys",
        ),
        (
            "```yaml\ngoal: g\nextra: x\nsteps:\n  - id: S1\n    action: a\n```",
            "unknown keys",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n  - id: S1\n    action: b\n```",
            "duplicate step id",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n    depends_on: [S2]\n"
            "  - id: S2\n    action: b\n```",
            "earlier step",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n    depends_on: [S1]\n```",
            "earlier step",
        ),
        (
            "```yaml\ngoal: g\nrequirements:\n  - {id: R1, text: a}\n"
            "  - {id: R1, text: b}\nsteps:\n  - id: S1\n    action: a\n```",
            "duplicate requirement id",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n"
            "acceptance:\n  - {id: A1}\n```",
            "at least one",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n"
            "acceptance:\n  - {id: A1, max_bytes: 0}\n```",
            "positive integer",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n"
            "acceptance:\n  - {id: A1, max_bytes: 5}\n```",
            "needs an artifact",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n"
            "acceptance:\n  - {id: A1, check: ls, max_bytes: 5}\n```",
            "needs an artifact",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: S1\n    action: a\n"
            "acceptance:\n  - {id: S1, check: ls}\n```",
            "duplicates a step id",
        ),
        (
            "```yaml\ngoal: g\nsteps:\n  - id: 1\n    action: a\n"
            "acceptance:\n  - {id: A1, check: ls}\n  - {id: 1, artifact: x}\n```",
            "duplicates a step id",
        ),
    ],
)
def test_the_parser_rejects_bad_plans(reply: str, message: str) -> None:
    """Every schema violation is a user-facing ValueError naming the field."""
    with pytest.raises(ValueError, match=message):
        _parse_plan(reply, 16000)


def test_the_parser_keeps_yaml_12_core_scalars_as_strings() -> None:
    """YAML 1.2 core scalars stay text: ``yes``/``on`` are not booleans and a
    leading-zero value is not renumbered."""
    reply = (
        "```yaml\n"
        "goal: yes\n"
        "requirements:\n"
        "  - {id: R1, text: on}\n"
        "steps:\n"
        "  - id: 1\n"
        "    action: on\n"
        "    check: 0123\n"
        "```"
    )
    plan = _parse_plan(reply, 16000)
    assert plan.goal == "yes"
    assert plan.requirements[0].text == "on"
    assert plan.step_ids == ("1",)
    assert plan.steps[0].action == "on"
    assert plan.steps[0].check == "0123"


def test_the_parser_refuses_an_oversized_reply() -> None:
    reply = plan_yaml(goal="x" * 200)
    with pytest.raises(ValueError, match="too long"):
        _parse_plan(reply, 50)


def test_stat_path_distinguishes_missing_from_unreadable(
    tmp_path, monkeypatch
) -> None:
    """A missing path is known absent; an unreadable path stays unknown."""
    assert _stat_path(str(tmp_path / "gone.bin")) == (False, None)
    directory = tmp_path / "adir"
    directory.mkdir()
    assert _stat_path(str(directory)) == (False, None)
    present = tmp_path / "present.bin"
    present.write_bytes(b"ok")
    real_stat = Path.stat

    def deny(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == present:
            raise PermissionError("denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", deny)
    assert _stat_path(str(present)) == (None, None)


# -- capture and the basics ----------------------------------------------------


async def test_auto_approval_captures_the_plan_and_executes_it(tmp_path, monkeypatch):
    """Auto approval: the first tool-less reply is the plan, parsed and
    written; the correction carries it into execution in the same turn; the
    review report passes and only the execution reply lands."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(goal="ship it")
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.failure is None
    assert [m.role for m in outcome.session.messages] == ["user", "assistant"]
    assert outcome.session.messages[-1].text == "done"
    assert len(ScriptedModel.messages_seen) == 3, "plan, execution, review"
    assert ScriptedModel.on_delta_seen == [True, True, False], "the review is not streamed"
    assert ScriptedModel.specs_seen[2].system == _REVIEW_SYSTEM
    assert "Candidate final reply:\ndone" in ScriptedModel.messages_seen[2][-1].text

    corrections = outcome.kinds(EventKind.CORRECTION)
    assert [detail(c)["reason"] for c in corrections] == ["finish_gate"]
    assert "Execute the approved plan now" in detail(corrections[0])["text"]

    written = plan_file(tmp_path)
    assert written.is_file()
    assert written.read_text().startswith("# plan")
    assert "goal: ship it" in written.read_text()
    assert "```" not in written.read_text()
    assert phases(outcome)[0]["phase"] == "execute"
    assert phases(outcome)[0]["from"] == "plan"
    assert reviews(outcome) == [
        {
            "session": "t",
            "verdict": "pass",
            "tool_calls": 0,
            "steps_done": 1,
            "steps_total": 1,
            "artifacts_pass": 0,
            "artifacts_total": 0,
            "checks_pass": 0,
            "checks_total": 0,
            "gaps": 0,
            "round": 1,
        }
    ]
    worklogs = outcome.own("plan-loop.worklog")
    assert [detail(event) for event in worklogs] == [
        {"session": "t", "artifacts": 0, "checks": 0, "failed": 0}
    ]

    # The execution call carried the canonical plan, as a note and a correction.
    execute_call = ScriptedModel.messages_seen[1]
    assert "EXECUTION PHASE" in execute_call[-1].text
    assert "goal: ship it" in execute_call[-1].text


async def test_the_plan_file_is_written_with_lf_endings(tmp_path, monkeypatch):
    """The plan file is UTF-8 with LF line endings on every platform."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(goal="ship it")
    async with plan_assembly() as (_ctx, _outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    data = plan_file(tmp_path).read_bytes()
    assert data.startswith(b"# plan")
    assert b"\n" in data
    assert b"\r" not in data


async def test_an_invalid_plan_gets_one_format_correction(tmp_path, monkeypatch):
    """A malformed plan returns the schema and is re-parsed; the valid reply
    then captures and executes."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text("just do it"), text(plan), text("done"), text(report_json(plan)))

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    corrections = outcome.kinds(EventKind.CORRECTION)
    assert [detail(c)["reason"] for c in corrections] == ["finish_gate", "finish_gate"]
    assert "Return only one ```yaml fenced block" in detail(corrections[0])["text"]
    errors = outcome.own("plan-loop.error")
    assert errors and "```yaml fenced block" in detail(errors[0])["text"]
    assert "goal: do it" in plan_file(tmp_path).read_text()


async def test_manual_approval_waits_for_execute(tmp_path, monkeypatch):
    """Manual approval: the plan commits as the turn's answer; ``/execute``
    moves the *next* human turn into execution with the plan intact, where the
    review runs."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(goal="write it")
    async with plan_assembly(
        loop_config={"finish_retries": 5}, plan_config={"approval": "manual"}
    ) as (ctx, outcome, run):
        await run(text(plan))
        assert not outcome.kinds(EventKind.CORRECTION), "manual approval does not reject"
        written = plan_file(Path.cwd()).read_text()
        assert "goal: write it" in written
        assert phases(outcome)[0]["phase"] == "pending"

        table = commands(ctx)
        assert "goal: write it" in (await table["plan"].run(ctx, "show"))
        assert "execution on" in (await table["execute"].run(ctx, ""))
        assert "already executing" in (await table["execute"].run(ctx, ""))

        # The CLI appends a HUMAN message before the next turn; approval must
        # survive that reset.
        outcome.session.append(Message.human("go"))
        await run(text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    execute_call = ScriptedModel.messages_seen[1]
    assert "EXECUTION PHASE" in execute_call[-1].text
    assert "goal: write it" in execute_call[-1].text
    assert reviews(outcome)[-1]["verdict"] == "pass"
    assert plan_file(Path.cwd()).read_text() == written, "execution keeps the plan file"


async def test_plan_phase_denies_write_tools_and_shell_commands(tmp_path, monkeypatch):
    """The plan phase refuses non-read-only tools and shell commands that the
    static rules did not approve; read-only tools still run."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    denied = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="t1", name="write_thing", arguments="{}"),
            ToolCall(id="t2", name="run_command", arguments='{"command": "touch /tmp/side"}'),
            ToolCall(id="t3", name="read_thing", arguments="{}"),
        ),
    )
    async with plan_assembly(
        loop_config={"permissions": {"write_thing": "allow"}}
    ) as (_ctx, outcome, run):
        await run(denied, text(plan), text("done"), text(report_json(plan)))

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
    plan = plan_yaml()
    write = Message.agent(
        "", tool_calls=(ToolCall(id="t1", name="write_thing", arguments="{}"),)
    )
    async with plan_assembly(
        loop_config={"permissions": {"write_thing": "allow"}}
    ) as (_ctx, _outcome, run):
        await run(
            text(plan), write, text("done"), text(report_json(plan))
        )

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
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), ProviderError("review boom"))

    assert outcome.session.messages[-1].text == "done"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]
    assert reviews(outcome)[-1]["verdict"] == "error"


async def test_plan_commands_without_a_plan(tmp_path, monkeypatch):
    """Before any turn the commands answer helpfully instead of raising."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly() as (ctx, _outcome, _run):
        table = commands(ctx)
        assert (await table["plan"].run(ctx, "show")) == "(no plan recorded)"
        assert "no plan to execute" in (await table["execute"].run(ctx, ""))


async def test_session_less_commands_follow_a_sessions_load_switch(
    tmp_path, monkeypatch
):
    """``/sessions <id>`` loads a stored conversation (``sessions.loaded``,
    not ``sessions.begun``); the session-less commands must track the loaded
    session instead of staying pointed at the previous one."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(goal="stale")
    async with plan_assembly(plan_config={"approval": "manual"}) as (ctx, _o, run):
        await run(text(plan))  # session "t" holds a pending manual plan
        table = commands(ctx)
        assert "goal: stale" in (await table["plan"].run(ctx, "show"))

        # The driver runs /sessions sess-b: store.load emits sessions.loaded.
        ctx.emit(Event(kind="sessions.loaded", detail={"id": "sess-b"}))
        await cast(Any, ctx)._bus.drain()

        assert (await table["plan"].run(ctx, "show")) == "(no plan recorded)"
        assert "no plan to execute" in (await table["execute"].run(ctx, ""))

        # The previous session keeps its pending plan untouched.
        plugin = table["plan"]._plugin
        state = plugin._states["t"]
        assert state.phase == "pending" and state.plan is not None


async def test_the_plan_turn_has_one_event_pair(tmp_path, monkeypatch):
    """The phases do not fork the turn: one TURN_STARTED, one TURN_FINISHED,
    one trace."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    started = outcome.kinds(EventKind.TURN_STARTED)
    finished = outcome.kinds(EventKind.TURN_FINISHED)
    assert len(started) == len(finished) == 1
    traces = {event.trace_id for event in outcome.events}
    assert len(traces) == 1


async def test_a_revised_plan_in_manual_mode_replaces_the_file(tmp_path, monkeypatch):
    """While the plan waits for approval, a later reply may revise it; the file
    is rewritten and the phase stays pending."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 5}, plan_config={"approval": "manual"}
    ) as (_ctx, _outcome, run):
        await run(text(plan_yaml(goal="v1")))
        await run(text(plan_yaml(goal="v2")))

    written = plan_file(Path.cwd()).read_text()
    assert "goal: v2" in written
    assert "goal: v1" not in written


async def test_auto_approval_refuses_an_insufficient_finish_budget(tmp_path, monkeypatch):
    """Auto + review needs 2 + 2*review_rounds finish units; the shipped default
    would spend them before the review; setup refuses."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ExceptionGroup) as caught:
        async with plan_assembly(loop_config={"finish_retries": 1}):
            pass
    assert "finish_retries" in exception_text(caught.value)


async def test_review_off_needs_only_the_plan_capture_budget(tmp_path, monkeypatch):
    """With review off, plan-on costs just the capture: 2 with auto, 1 with
    manual; one less is refused."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2}, plan_config={"review": False}
    ):
        pass
    async with plan_assembly(
        loop_config={"finish_retries": 1},
        plan_config={"review": False, "approval": "manual"},
    ):
        pass
    with pytest.raises(ExceptionGroup) as caught:
        async with plan_assembly(
            loop_config={"finish_retries": 1}, plan_config={"review": False}
        ):
            pass
    assert "finish_retries" in exception_text(caught.value)


async def test_manual_approval_refuses_an_insufficient_finish_budget(
    tmp_path, monkeypatch
):
    """Manual + review needs ``1 + 2*review_rounds`` (5 with the default 2)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ExceptionGroup) as caught:
        async with plan_assembly(
            loop_config={"finish_retries": 4},
            plan_config={"approval": "manual"},
        ):
            pass
    assert "finish_retries" in exception_text(caught.value)
    async with plan_assembly(
        loop_config={"finish_retries": 5},
        plan_config={"approval": "manual"},
    ):
        pass


async def test_the_auto_budget_boundary_is_two_plus_twice_the_rounds(
    tmp_path, monkeypatch
):
    """Auto + review with the default rounds=2 needs exactly 6; 5 is refused."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(loop_config={"finish_retries": 6}):
        pass
    with pytest.raises(ExceptionGroup) as caught:
        async with plan_assembly(loop_config={"finish_retries": 5}):
            pass
    assert ">= 6" in exception_text(caught.value)


async def test_plan_off_needs_only_the_review_budget(tmp_path, monkeypatch):
    """With no plan phase the budget is the review iterations: 2 by default."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(
        loop_config={"finish_retries": 2},
        plan_config={"plan": False, "review_rounds": 2},
    ):
        pass
    with pytest.raises(ExceptionGroup) as caught:
        async with plan_assembly(
            loop_config={"finish_retries": 1},
            plan_config={"plan": False, "review_rounds": 2},
        ):
            pass
    assert "finish_retries" in exception_text(caught.value)


async def test_the_review_system_states_the_coverage_rules(tmp_path, monkeypatch):
    """The reviewer is told that every requirement/step/artifact/check needs an
    entry and that a blocked step is a gap."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        _outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report_json(plan)))

    system = " ".join(ScriptedModel.specs_seen[-1].system.split())
    assert "missing entry is a gap" in system
    assert "blocked with its evidence" in system


async def test_execute_is_refused_outside_pending(tmp_path, monkeypatch):
    """``/execute`` approves a pending plan only; without one it answers
    instead of switching the phase."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(plan_config={"approval": "manual"}) as (
        ctx,
        _outcome,
        run,
    ):
        table = commands(ctx)
        assert "no plan to execute" in (await table["execute"].run(ctx, ""))
        await run(text(plan_yaml(goal="v1")))
        assert "plan phase on" in (await table["plan"].run(ctx, ""))
        assert "no plan to execute" in (await table["execute"].run(ctx, ""))


async def test_the_review_call_keeps_the_turn_params(tmp_path, monkeypatch):
    """The review spec swaps only the system prompt: no provider-specific cap
    key is invented for it."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, _outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert ScriptedModel.specs_seen[2].params == ScriptedModel.specs_seen[0].params


async def test_a_fenced_review_report_is_accepted(tmp_path, monkeypatch):
    """A report wrapped in a code fence still counts; the parser tolerates
    fences and prose like the project's own reviewer."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(fenced(report_json(plan))))

    assert outcome.session.messages[-1].text == "done"
    assert reviews(outcome)[-1]["verdict"] == "pass"


async def test_each_review_request_is_traced_before_it_is_made(tmp_path, monkeypatch):
    """The reviewer's request is non-streaming, so it lands an event first: a
    supervisor can tell the call is in flight while the answer is pending."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    [call] = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_call"]
    assert call["call"] == 1
    assert call["calls"] >= 1
    assert isinstance(call["tools"], int)


# -- the work log --------------------------------------------------------------


async def test_the_work_log_measures_the_plan_deliverable_without_a_write_call(
    tmp_path, monkeypatch
):
    """Every plan deliverable is measured by the harness itself, even when the
    model never wrote it through a tool."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        steps=[{"id": "S1", "action": "write it", "deliverable": "art.txt"}]
    )
    (tmp_path / "art.txt").write_bytes(b"artifact body")
    try:
        async with plan_assembly() as (_ctx, outcome, run):
            ThingTool.result = "artifact body"
            await run(
                text(plan),
                text("done"),
                text(report_json(plan)),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    assert {"path": str(tmp_path / "art.txt")} in ThingTool.ran_with, (
        "the harness measured it"
    )
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["artifacts"] == 1
    assert worklog["checks"] == 0
    assert worklog["failed"] == 0
    review_prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "art.txt" in review_prompt
    assert "13 bytes" in review_prompt


async def test_the_work_log_measures_artifacts_in_the_session_directory(
    tmp_path, monkeypatch
):
    """A relative artifact path is measured against the session's working
    tree, not the process cwd: a same-named file in the launcher tree cannot
    fake a pass for an over-limit deliverable."""
    project = tmp_path / "project"
    launcher = tmp_path / "launcher"
    project.mkdir()
    launcher.mkdir()
    (project / "out.txt").write_bytes(b"x" * 500)
    (launcher / "out.txt").write_bytes(b"xyz")
    monkeypatch.chdir(launcher)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "out.txt", "max_bytes": 10}]
    )
    async with plan_assembly() as (_ctx, outcome, run):
        outcome.session.cwd = str(project)
        await run(text(plan), text("done"), text(report_json(plan)))

    assert {"path": str(project / "out.txt")} in ThingTool.ran_with
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    # the over-limit artifact fails, and its acceptance artifact check fails too
    assert worklog["failed"] == 2
    assert reviews(outcome)[-1]["verdict"] == "gaps"
    # the review prompt carries the measurement taken in the session tree
    assert any(
        "500 bytes" in message.text
        for messages in ScriptedModel.messages_seen
        for message in messages
    )


async def test_the_work_log_measures_a_written_path(tmp_path, monkeypatch):
    """A path named by a write call is measured too, not merely listed."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    (tmp_path / "out.txt").write_bytes(b"the artifact")
    write = tool_call("t1", "write_thing", '{"path": "out.txt"}')
    try:
        async with plan_assembly(
            loop_config={"permissions": {"write_thing": "allow"}}
        ) as (_ctx, outcome, run):
            ThingTool.result = "the artifact"
            await run(
                text(plan),
                write,
                text("done"),
                text(
                    report_json(
                        plan,
                        artifacts=[
                            {
                                "path": "out.txt",
                                "exists": True,
                                "size": 12,
                                "limit": None,
                                "status": "pass",
                            }
                        ],
                    )
                ),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    assert {"path": str(tmp_path / "out.txt")} in ThingTool.ran_with
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["artifacts"] == 1
    assert worklog["failed"] == 0


async def test_the_work_log_runs_step_and_acceptance_checks_with_exits(
    tmp_path, monkeypatch
):
    """Step checks and acceptance commands run through the command tool, and
    their exits reach the review prompt and the worklog event."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        steps=[{"id": "S1", "action": "do it", "check": "ls"}],
        acceptance=[{"id": "A1", "check": "ls"}],
    )
    CommandTool.exits = {"ls": 0}
    async with plan_assembly() as (_ctx, outcome, run):
        CommandTool.exits = {"ls": 0}
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert len(CommandTool.ran_with) == 2, "both checks ran"
    assert CommandTool.ran_with == [{"command": "ls"}, {"command": "ls"}], (
        "each check runs verbatim, with no shell wrapper"
    )
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["checks"] == 2
    assert worklog["failed"] == 0
    review_prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls" in review_prompt
    assert "A1 (acceptance) ls" in review_prompt
    assert "exit 0" in review_prompt
    assert reviews(outcome)[-1]["verdict"] == "pass"
    assert reviews(outcome)[-1]["checks_total"] == 2


async def test_a_check_without_an_exit_line_is_unknown(tmp_path, monkeypatch):
    """A command tool answer carrying no exit line leaves the check unknown,
    after running the original command with no shell wrapper."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    async with plan_assembly(plan_config={"review_rounds": 1}) as (_ctx, outcome, run):
        CommandTool.result = "plain output"
        CommandTool.exits = {}
        await run(text(plan), text("done"), text(report_json(plan)))

    assert CommandTool.ran_with == [{"command": "ls"}]
    calls = [detail(e) for e in outcome.events if e.kind == "plan-loop.check_call"]
    assert calls == [{"session": "t", "id": "S1", "source": "step"}]
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 1
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls: ran=True, exit unknown, unknown" in prompt
    assert "plain output" in prompt


@pytest.mark.parametrize(
    "result",
    [
        "stdout:\nexit 0",
        "command output\nexit 0",
    ],
)
async def test_a_check_cannot_take_an_exit_line_from_stdout(
    tmp_path, monkeypatch, result
):
    """An ``exit 0`` in command output cannot set the check's exit."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    async with plan_assembly(plan_config={"review_rounds": 1}) as (_ctx, outcome, run):
        CommandTool.result = result
        await run(text(plan), text("done"), text(report_json(plan)))

    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 1
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls: ran=True, exit unknown, unknown" in prompt


async def test_a_check_reads_the_header_exit_and_ignores_stdout_exit(
    tmp_path, monkeypatch
):
    """The header exit is authoritative even when stdout prints another one."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    async with plan_assembly(plan_config={"review_rounds": 1}) as (_ctx, outcome, run):
        CommandTool.result = "exit 0 (in /work)\nstdout:\nexit 1"
        await run(text(plan), text("done"), text(report_json(plan)))

    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 0
    review = reviews(outcome)[-1]
    assert review["verdict"] == "pass"
    assert review["checks_pass"] == 1
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls: ran=True, exit 0, pass" in prompt


async def test_a_check_reads_the_header_exit_after_a_timeout_cap_notice(
    tmp_path, monkeypatch
):
    """The shipped timeout-cap notice may precede the header exit line."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    async with plan_assembly(plan_config={"review_rounds": 1}) as (_ctx, outcome, run):
        CommandTool.result = (
            "(timeout capped at 180s of the requested 300s; "
            "use background=true for longer runs)\n"
            "exit 0 (in /work)\nstdout:\nexit 1"
        )
        await run(text(plan), text("done"), text(report_json(plan)))

    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 0
    review = reviews(outcome)[-1]
    assert review["verdict"] == "pass"
    assert review["checks_pass"] == 1
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls: ran=True, exit 0, pass" in prompt


async def test_a_check_tool_error_is_unknown(tmp_path, monkeypatch):
    """A command tool exception records an unknown check and keeps the
    check_call audit event; the original command is the one attempted."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    async with plan_assembly(plan_config={"review_rounds": 1}) as (_ctx, outcome, run):
        CommandTool.raises = RuntimeError
        await run(text(plan), text("done"), text(report_json(plan)))

    assert CommandTool.ran_with == [{"command": "ls"}]
    calls = [detail(e) for e in outcome.events if e.kind == "plan-loop.check_call"]
    assert calls == [{"session": "t", "id": "S1", "source": "step"}]
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 1
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["checks_pass"] == 0
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls: ran=False, exit unknown, unknown" in prompt
    assert "error: boom" in prompt


async def test_a_check_the_static_rules_do_not_allow_is_unknown(tmp_path, monkeypatch):
    """A check no static rule settles is not run, is recorded as unknown, and
    the measured unknown overrides a reported pass."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        steps=[{"id": "S1", "action": "do it", "check": "touch /tmp/plan-loop-side"}]
    )
    async with plan_assembly(plan_config={"review_rounds": 1}) as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [], "the disallowed check never ran"
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["checks"] == 1
    assert worklog["failed"] == 1
    assert reviews(outcome)[-1]["verdict"] == "gaps"
    assert reviews(outcome)[-1]["checks_pass"] == 0


async def test_the_work_log_records_the_models_own_commands(tmp_path, monkeypatch):
    """The model's own ``run_command`` calls are evidence in the prompt, not
    required checks."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(
            text(plan),
            tool_call("c1", "run_command", '{"command": "ls"}'),
            text("done"),
            text(report_json(plan)),
        )

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [{"command": "ls"}]
    review_prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "Commands the model ran" in review_prompt
    assert "- ls" in review_prompt
    assert "output: ran" in review_prompt
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["checks"] == 0


# -- the review report ---------------------------------------------------------


async def test_the_work_log_measures_size_from_stat_not_the_reader(
    tmp_path, monkeypatch
):
    """The measured size is the file's byte count from Python's ``stat``; a
    reader that returns a repeat-read summary or a digest does not change it,
    and no shell command is spawned to measure."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5000}]
    )
    (tmp_path / "gpt2.c").write_bytes(b"x" * 10842)
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        ThingTool.result = (
            "(unchanged since your earlier read of gpt2.c: 1 lines, "
            "126 bytes, sha256:abc)"
        )
        await run(text(plan), text("done"), text(report_json(plan)))

    assert CommandTool.ran_with == [], "measurement never calls the command tool"
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 2, "the artifact and its synthesized check"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_pass"] == 0
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "- gpt2.c (plan): 10842 bytes" in prompt
    assert "10842 bytes, limit 5000" in prompt


async def test_an_artifact_at_its_limit_passes(tmp_path, monkeypatch):
    """A file exactly at the acceptance limit passes: the comparison is a
    strict ``>`` on the measured byte count."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5000}]
    )
    (tmp_path / "gpt2.c").write_bytes(b"x" * 5000)
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        ThingTool.result = "x" * 6000  # a reader length that is not the size
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 0
    review = reviews(outcome)[-1]
    assert review["verdict"] == "pass"
    assert review["artifacts_pass"] == 1
    assert "5000 bytes" in ScriptedModel.messages_seen[-1][-1].text


async def test_a_missing_artifact_is_a_measured_gap(tmp_path, monkeypatch):
    """``stat`` reporting the path missing makes the artifact fail and forces
    the report's pass to gaps; no shell command is spawned to discover it."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5000}]
    )
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert CommandTool.ran_with == [], "missing-file measurement never calls a shell"
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] >= 1
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_pass"] == 0
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "gpt2.c (plan): missing" in prompt


async def test_a_directory_artifact_is_measured_missing(tmp_path, monkeypatch):
    """A directory is not a regular file: it fails like a missing artifact."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "outdir", "max_bytes": 5000}]
    )
    (tmp_path / "outdir").mkdir()
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert CommandTool.ran_with == [], "directory measurement never calls a shell"
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] >= 1
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_pass"] == 0
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "outdir (plan): missing" in prompt


async def test_python_stat_measures_without_a_reader(tmp_path, monkeypatch):
    """With no path-reading tool at all, Python's ``stat`` still measures the
    artifact and no command tool is called."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5000}]
    )
    (tmp_path / "gpt2.c").write_bytes(b"x" * 5000)
    async with plan_assembly(
        plan_config={"review_rounds": 1}, reader=False
    ) as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert CommandTool.ran_with == []
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 0
    review = reviews(outcome)[-1]
    assert review["verdict"] == "pass"
    assert review["artifacts_pass"] == 1


async def test_an_unreadable_reader_does_not_make_a_present_file_missing(
    tmp_path, monkeypatch
):
    """A reader exception is not evidence that the file is missing; the
    ``stat`` measurement stands."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5000}]
    )
    (tmp_path / "gpt2.c").write_bytes(b"x" * 5000)
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        ThingTool.missing = {"gpt2.c"}
        await run(text(plan), text("done"), text(report_json(plan)))

    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 0
    assert reviews(outcome)[-1]["verdict"] == "pass"


async def test_a_missing_artifact_entry_is_synthesized_and_becomes_gaps(
    tmp_path, monkeypatch
):
    """A measured artifact the report omits is synthesized from the measurement
    and counts as a gap, so the report's pass does not survive."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        steps=[{"id": "S1", "action": "write it", "deliverable": "art.txt"}]
    )
    (tmp_path / "art.txt").write_bytes(b"body")
    try:
        ThingTool.result = "body"
        async with plan_assembly(plan_config={"review_rounds": 1}) as (
            _ctx,
            outcome,
            run,
        ):
            await run(text(plan), text("done"), text(report_json(plan, artifacts=[])))
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_total"] == 1
    assert review["artifacts_pass"] == 1
    assert review["gaps"] >= 1


async def test_a_missing_check_entry_is_synthesized_and_becomes_gaps(
    tmp_path, monkeypatch
):
    """A measured check the report omits is synthesized and counts as a gap."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    CommandTool.exits = {"ls": 0}
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        CommandTool.exits = {"ls": 0}
        await run(text(plan), text("done"), text(report_json(plan, checks=[])))

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["checks_total"] == 1
    assert review["checks_pass"] == 1
    assert review["gaps"] >= 1


async def test_a_missing_step_entry_is_synthesized_and_becomes_gaps(
    tmp_path, monkeypatch
):
    """A plan step the report omits is synthesized as ``missing`` with a gap,
    so a partial report cannot fail open into a pass."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report_json(plan, steps=[])))

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["steps_total"] == 1
    assert review["steps_done"] == 0
    assert review["gaps"] >= 1


async def test_a_report_with_an_unknown_step_id_is_a_parse_error(
    tmp_path, monkeypatch
):
    """A report that invents a step is a broken review, reported and
    fail-open; it is not a coverage gap."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    report = report_json(
        plan, steps=[{"id": "S9", "status": "done", "evidence": "invented"}]
    )
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report))

    assert outcome.session.messages[-1].text == "done"
    assert reviews(outcome)[-1]["verdict"] == "error"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


@pytest.mark.parametrize(
    "limits",
    [(100, 1000), (1000, 100)],
    ids=["strict-first", "loose-first"],
)
async def test_duplicate_artifact_limits_fold_to_the_strictest_in_any_order(
    tmp_path, monkeypatch, limits
):
    """Two acceptance gates on one artifact with different limits: the
    minimum ``max_bytes`` applies regardless of entry order, so a 500-byte
    file fails the 100-byte gate and the report's pass becomes gaps."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[
            {"id": "A1", "artifact": "out.txt", "max_bytes": limits[0]},
            {"id": "A2", "artifact": "out.txt", "max_bytes": limits[1]},
        ]
    )
    (tmp_path / "out.txt").write_bytes(b"x" * 500)
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report_json(plan)))

    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] >= 1
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_pass"] == 0
    assert review["checks_pass"] == 0
    assert review["gaps"] >= 1
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "500 bytes, limit 100" in prompt


async def test_a_pass_report_with_an_oversize_artifact_becomes_gaps(
    tmp_path, monkeypatch
):
    """The measured size is authoritative: a report that passes a file over
    its acceptance limit is forced to gaps."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5}]
    )
    (tmp_path / "gpt2.c").write_bytes(b"way too long")
    try:
        async with plan_assembly(plan_config={"review_rounds": 1}) as (
            _ctx,
            outcome,
            run,
        ):
            ThingTool.result = "way too long"
            await run(text(plan), text("done"), text(report_json(plan)))
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_pass"] == 0
    assert review["checks_pass"] == 0
    assert review["gaps"] >= 1
    assert "12 bytes, limit 5" in ScriptedModel.messages_seen[-1][-1].text


async def test_a_malformed_report_cannot_pass_a_measured_failure(
    tmp_path, monkeypatch
):
    """The measurement is the rejection even when the reviewer's reply does
    not parse: an oversize artifact is gaps, not fail-open."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5}]
    )
    (tmp_path / "gpt2.c").write_bytes(b"way too long")
    try:
        async with plan_assembly(plan_config={"review_rounds": 1}) as (
            _ctx,
            outcome,
            run,
        ):
            ThingTool.result = "way too long"
            await run(text(plan), text("done"), text("not a report"))
    finally:
        ThingTool.result = "the content"

    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["unparsed"] is True
    assert review["artifacts_pass"] == 0
    assert review["gaps"] >= 1


async def test_a_failed_deliverable_forces_its_step_to_missing(
    tmp_path, monkeypatch
):
    """A step whose deliverable fails the measured check is forced out of
    ``done``, so a reported pass cannot stand on a broken artifact."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        steps=[{"id": "S1", "action": "write it", "deliverable": "art.txt"}],
        acceptance=[{"id": "A1", "artifact": "art.txt", "max_bytes": 5}],
    )
    (tmp_path / "art.txt").write_bytes(b"far too long")
    try:
        async with plan_assembly(plan_config={"review_rounds": 1}) as (
            _ctx,
            outcome,
            run,
        ):
            ThingTool.result = "far too long"
            await run(text(plan), text("done"), text(report_json(plan)))
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["steps_done"] == 0, "the owning step is no longer done"
    assert review["artifacts_pass"] == 0
    assert review["gaps"] >= 1


async def test_a_pass_report_with_a_failing_check_becomes_gaps(
    tmp_path, monkeypatch
):
    """The measured exit code is authoritative: a report that passes a check
    the harness saw fail is forced to gaps."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(steps=[{"id": "S1", "action": "do it", "check": "ls"}])
    CommandTool.result = "failure"
    CommandTool.exits = {"ls": 1}
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        CommandTool.result = "failure"
        CommandTool.exits = {"ls": 1}
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [{"command": "ls"}], "original check command"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["checks_pass"] == 0
    assert review["gaps"] >= 1
    prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "S1 (step) ls: ran=True, exit 1, fail" in prompt
    assert "exit 1" in prompt


async def test_a_combined_acceptance_checks_the_command_and_the_artifact(
    tmp_path, monkeypatch
):
    """One acceptance with both a check and an artifact runs the command and
    still measures and enforces the artifact limit."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        acceptance=[
            {"id": "A1", "check": "ls", "artifact": "gpt2.c", "max_bytes": 5}
        ]
    )
    (tmp_path / "gpt2.c").write_bytes(b"0123456789")
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        CommandTool.exits = {"ls": 0}
        await run(text(plan), text("done"), text(report_json(plan)))

    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["failed"] == 1, "the oversize artifact is the failure"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["artifacts_pass"] == 0
    assert review["checks_pass"] == 1
    assert review["checks_total"] == 1


async def test_a_missing_requirement_becomes_gaps(tmp_path, monkeypatch):
    """A requirement the reviewer marks missing is a gap even when the request
    claims pass; the state machine records it."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        requirements=[{"id": "R1", "text": "stay under the limit"}]
    )
    report = report_json(
        plan,
        requirements=[{"id": "R1", "status": "missing", "evidence": "over"}],
    )
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report))

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["gaps"] >= 1


async def test_a_missing_requirement_entry_is_synthesized_and_becomes_gaps(
    tmp_path, monkeypatch
):
    """A plan requirement the report omits is synthesized as ``missing`` and
    becomes a gap, so the report must cover every requirement."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        requirements=[{"id": "R1", "text": "stay under the limit"}]
    )
    async with plan_assembly(plan_config={"review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(
            text(plan), text("done"), text(report_json(plan, requirements=[]))
        )

    assert outcome.session.messages[-1].text == "done"
    review = reviews(outcome)[-1]
    assert review["verdict"] == "gaps"
    assert review["gaps"] >= 1


async def test_a_report_with_an_unknown_requirement_id_is_a_parse_error(
    tmp_path, monkeypatch
):
    """A report that invents a requirement is a broken review, reported and
    fail-open."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        requirements=[{"id": "R1", "text": "stay under the limit"}]
    )
    report = report_json(
        plan,
        requirements=[{"id": "R9", "status": "met", "evidence": "invented"}],
    )
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report))

    assert outcome.session.messages[-1].text == "done"
    assert reviews(outcome)[-1]["verdict"] == "error"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


async def test_a_malformed_report_is_fail_open(tmp_path, monkeypatch):
    """A reply that carries no usable report is reported and the execution
    reply commits, like a provider failure."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), text("not a report"))

    assert outcome.session.messages[-1].text == "done"
    assert reviews(outcome)[-1]["verdict"] == "error"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


# -- replanning, the per-turn reset and the commands ---------------------------


def tool_call(call_id: str, name: str, arguments: str = "{}") -> Message:
    """One assistant reply carrying a single tool call."""
    return Message.agent(
        "", tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),)
    )


def bare_report(
    verdict: str = "pass", **overrides: Any
) -> str:
    """A six-key review report with no plan; the ``plan: false`` tests use it."""
    doc: dict[str, Any] = {
        "verdict": verdict,
        "requirements": [],
        "steps": [],
        "artifacts": [],
        "checks": [],
        "gaps": [],
    }
    doc.update(overrides)
    if verdict == "gaps" and not doc["gaps"]:
        doc["gaps"] = [
            {"id": "G1", "source": "work", "problem": "incomplete", "fix": "finish"}
        ]
    return json.dumps(doc)


async def test_gaps_return_to_planning_and_the_next_plan_covers_them(
    tmp_path, monkeypatch
):
    """A natural gaps verdict with budget left transitions execute -> plan; the
    next call sees the PLAN note and the gaps, writes a new plan, and a spent
    budget commits the last reply with the gaps recorded."""
    monkeypatch.chdir(tmp_path)
    plan1 = plan_yaml(goal="v1")
    plan2 = plan_yaml(goal="v2")
    gaps = [
        {
            "id": "G1",
            "source": "S1",
            "problem": "the output is wrong",
            "fix": "rewrite it",
        }
    ]
    async with plan_assembly(
        loop_config={"finish_retries": 6}, plan_config={"review_rounds": 2}
    ) as (_ctx, outcome, run):
        await run(
            text(plan1),
            text("first"),
            text(report_json(plan1, verdict="gaps", gaps=gaps)),
            text(plan2),
            text("second"),
            text(report_json(plan2, verdict="gaps", gaps=gaps)),
        )

    assert outcome.session.messages[-1].text == "second", "spent budget commits"
    assert "goal: v2" in plan_file(tmp_path).read_text()
    transitions = [phase for phase in phases(outcome) if phase.get("reason") == "review_gaps"]
    assert transitions
    assert transitions[0]["from"] == "execute"
    assert transitions[0]["to"] == "plan"
    plan_prompt = ScriptedModel.messages_seen[3][-1].text
    assert "PLANNING PHASE" in plan_prompt
    assert "the output is wrong" in plan_prompt
    assert [review["verdict"] for review in reviews(outcome)] == ["gaps", "gaps"]


async def test_gaps_without_planning_use_a_same_turn_correction(
    tmp_path, monkeypatch
):
    """``plan: false`` keeps the original path: gaps return a correction in the
    same turn and the corrected reply commits unreviewed."""
    monkeypatch.chdir(tmp_path)
    async with plan_assembly(plan_config={"plan": False, "review_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text("first"), text(bare_report("gaps")), text("fixed"))

    assert outcome.session.messages[-1].text == "fixed"
    corrections = outcome.kinds(EventKind.CORRECTION)
    assert [detail(c)["reason"] for c in corrections] == ["finish_gate"]
    assert "incomplete" in detail(corrections[0])["text"]
    assert [review["verdict"] for review in reviews(outcome)] == ["gaps"]


async def test_a_new_human_turn_starts_in_planning(tmp_path, monkeypatch):
    """The phase and review budget reset on a new human turn: the next turn's
    first call sees the PLAN note and captures a fresh plan."""
    monkeypatch.chdir(tmp_path)
    plan1 = plan_yaml(goal="one")
    plan2 = plan_yaml(goal="two")
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan1), text("first done"), text(report_json(plan1)))
        outcome.session.append(Message.human("again"))
        await run(text(plan2), text("second done"), text(report_json(plan2)))

    assert outcome.session.messages[-1].text == "second done"
    assert "PLANNING PHASE" in ScriptedModel.messages_seen[3][-1].text
    resets = [phase for phase in phases(outcome) if phase.get("reason") == "turn"]
    assert resets
    assert resets[-1]["from"] == "execute"
    assert resets[-1]["to"] == "plan"
    assert "goal: two" in plan_file(tmp_path).read_text()
    assert [review["verdict"] for review in reviews(outcome)] == ["pass", "pass"]


async def test_a_pending_plan_survives_a_new_human_turn(tmp_path, monkeypatch):
    """``pending`` is the one phase that crosses turns: a new human message
    revises the plan, then ``/execute`` starts execution."""
    monkeypatch.chdir(tmp_path)
    plan1 = plan_yaml(goal="v1")
    plan2 = plan_yaml(goal="v2")
    async with plan_assembly(
        loop_config={"finish_retries": 5}, plan_config={"approval": "manual"}
    ) as (ctx, outcome, run):
        await run(text(plan1))
        outcome.session.append(Message.human("more"))
        await run(text(plan2))

        table = commands(ctx)
        assert "goal: v2" in (await table["plan"].run(ctx, "show"))
        assert "execution on" in (await table["execute"].run(ctx, ""))

        await run(text("done"), text(report_json(plan2)))

    assert outcome.session.messages[-1].text == "done"
    assert "goal: v2" in plan_file(tmp_path).read_text()
    assert reviews(outcome)[-1]["verdict"] == "pass"


async def test_plan_command_resets_after_execution(tmp_path, monkeypatch):
    """``/plan`` enters planning even when the section starts in execution,
    and that explicit request survives the next human turn's reset."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(goal="fresh")
    async with plan_assembly(plan_config={"plan": False}) as (ctx, outcome, run):
        await run(text("first"), text(bare_report()))
        table = commands(ctx)
        assert "plan phase on" in (await table["plan"].run(ctx, ""))
        # The CLI appends a HUMAN message before the next turn; the forced
        # plan phase must survive it.
        outcome.session.append(Message.human("plan it"))
        await run(text(plan), text("done"), text(report_json(plan)))

    assert "goal: fresh" in plan_file(Path.cwd()).read_text()
    assert "PLANNING PHASE" in ScriptedModel.messages_seen[2][-1].text
    assert [phase["phase"] for phase in phases(outcome) if phase.get("reason") == "command"] == [
        "plan"
    ]


# -- the reviewer's tool loop --------------------------------------------------


async def test_the_reviewer_inspects_the_artifacts_with_read_tools(tmp_path, monkeypatch):
    """The reviewer gets the turn's read-only tools and the statically allowed
    command tool; a tool round is fed back before the report call."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(
            text(plan),
            text("done"),
            tool_call("r1", "read_thing"),
            text(report_json(plan)),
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
    plan = plan_yaml()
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
    async with plan_assembly() as (_ctx, outcome, run):
        await run(text(plan), text("done"), calls, text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [{"command": "ls"}], "only the allowed command ran"
    review_tools = ScriptedModel.tools_seen[2]
    assert review_tools is not None
    assert "run_command" in [tool.name for tool in review_tools]
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert "ran" in tool_texts
    assert any(value.startswith("(denied:") for value in tool_texts)
    used = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert [entry["allowed"] for entry in used] == [True, False]
    assert "no static allow rule" in used[1]["reason"]


async def test_a_policy_denied_tool_is_not_offered_to_the_reviewer(tmp_path, monkeypatch):
    """A tool the permission table denies is absent from the reviewer's toolset
    entirely, not merely refused when called."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(
        loop_config={"permissions": {"read_thing": "deny"}}
    ) as (_ctx, outcome, run):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    review_tools = ScriptedModel.tools_seen[2]
    assert review_tools is not None
    names = [tool.name for tool in review_tools]
    assert "read_thing" not in names
    assert "run_command" in names


async def test_review_tools_false_restores_the_tool_less_call(tmp_path, monkeypatch):
    """``review_tools: false`` is the original single tool-less review call."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(plan_config={"review_tools": False}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert len(ScriptedModel.messages_seen) == 3
    assert ScriptedModel.tools_seen[2] is None
    assert "read-only tools" not in ScriptedModel.specs_seen[2].system, (
        "the tool-less review is not told to use tools it was not given"
    )


async def test_review_tools_false_still_measures_and_runs_checks(
    tmp_path, monkeypatch
):
    """The harness measures artifacts and runs checks even when the reviewer
    model gets no tools; ``review_tools`` only controls the model's toolset."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml(
        steps=[{"id": "S1", "action": "do it", "check": "ls"}],
        acceptance=[{"id": "A1", "artifact": "gpt2.c", "max_bytes": 5000}],
    )
    (tmp_path / "gpt2.c").write_bytes(b"x" * 5000)
    async with plan_assembly(
        plan_config={"review_tools": False, "review_rounds": 1}
    ) as (_ctx, outcome, run):
        CommandTool.exits = {"ls": 0}
        await run(text(plan), text("done"), text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert ScriptedModel.tools_seen[2] is None, "the review call is tool-less"
    worklog = detail(outcome.own("plan-loop.worklog")[-1])
    assert worklog["artifacts"] == 1
    assert worklog["checks"] == 2
    assert worklog["failed"] == 0
    assert reviews(outcome)[-1]["verdict"] == "pass"


async def test_a_tool_call_on_the_last_review_call_fails_open(tmp_path, monkeypatch):
    """The last review call is tool-less and must answer; a tool call there is
    an over-budget error, reported and fail-open."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(plan_config={"review_tool_rounds": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), tool_call("r1", "read_thing"))

    assert outcome.failure is None
    assert outcome.session.messages[-1].text == "done"
    assert ScriptedModel.tools_seen[2] is None, "the only review call is tool-less"
    assert ThingTool.ran_with == [], "the late call never ran"
    assert reviews(outcome)[-1]["verdict"] == "error"
    errors = [e for e in outcome.events if e.kind is EventKind.ERROR]
    assert [detail(e)["category"] for e in errors] == ["finish_gate"]


async def test_the_review_tool_call_budget_caps_execution(tmp_path, monkeypatch):
    """``review_tool_calls`` bounds the attempts that run; the rest answer with
    the budget marker and the review continues to its report."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    calls = Message.agent(
        "",
        tool_calls=(
            ToolCall(id="r1", name="read_thing", arguments="{}"),
            ToolCall(id="r2", name="read_thing", arguments="{}"),
        ),
    )
    async with plan_assembly(plan_config={"review_tool_calls": 1}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(text(plan), text("done"), calls, text(report_json(plan)))

    assert outcome.session.messages[-1].text == "done"
    assert ThingTool.ran_with == [{}], "only the first attempt ran"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert any("budget exhausted" in value for value in tool_texts)
    assert [
        detail(e)["allowed"]
        for e in outcome.events
        if e.kind == "plan-loop.review_tool"
    ] == [True, False]


async def test_a_review_tool_error_is_fed_back_as_text(tmp_path, monkeypatch):
    """A tool that raises becomes ``(error: ...)`` in the review conversation;
    the review itself still lands a report."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    try:
        async with plan_assembly() as (_ctx, outcome, run):
            ThingTool.raises = RuntimeError
            await run(
                text(plan),
                text("done"),
                tool_call("r1", "read_thing"),
                text(report_json(plan)),
            )
    finally:
        ThingTool.raises = None

    assert outcome.session.messages[-1].text == "done"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert tool_texts == ["(error: boom)"]
    assert reviews(outcome)[-1]["verdict"] == "pass"


async def test_invalid_review_arguments_are_refused_as_text(tmp_path, monkeypatch):
    """Malformed arguments never raise out of the review: the reviewer reads
    the refusal and answers the report."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(
            text(plan),
            text("done"),
            tool_call("r1", "read_thing", "not json"),
            text(report_json(plan)),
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
    plan = plan_yaml()
    try:
        async with plan_assembly(plan_config={"review_tool_chars": 10}) as (
            _ctx,
            outcome,
            run,
        ):
            ThingTool.result = "abcdefghij" * 10
            await run(
                text(plan),
                text("done"),
                tool_call("r1", "read_thing"),
                text(report_json(plan)),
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


async def test_the_reviewer_may_not_start_a_background_job(tmp_path, monkeypatch):
    """The reviewer inspects; it does not leave jobs running after the turn."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(
            text(plan),
            text("done"),
            tool_call("r1", "run_command", '{"command": "ls", "background": true}'),
            text(report_json(plan)),
        )

    assert outcome.session.messages[-1].text == "done"
    assert CommandTool.ran_with == [], "the background call never ran"
    [used] = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert used["allowed"] is False
    assert "background" in used["reason"]
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert any("background" in value for value in tool_texts)


async def test_an_unlisted_reviewer_tool_call_is_unknown(tmp_path, monkeypatch):
    """A tool outside the reviewer's read-only/command set is not offered, so a
    call to it answers as an unknown tool and never runs."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly() as (_ctx, outcome, run):
        await run(
            text(plan),
            text("done"),
            tool_call("r1", "write_thing"),
            text(report_json(plan)),
        )

    assert outcome.session.messages[-1].text == "done"
    assert WriteTool.ran_with == [], "the write tool never ran"
    tool_texts = [m.text for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert any(value.startswith("(unknown tool:") for value in tool_texts)


async def test_a_review_can_use_more_than_one_tool_round(tmp_path, monkeypatch):
    """The reviewer may inspect across two rounds; the last call is tool-less
    and must answer."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(plan_config={"review_tool_rounds": 3}) as (
        _ctx,
        outcome,
        run,
    ):
        await run(
            text(plan),
            text("done"),
            tool_call("r1", "read_thing"),
            tool_call("r2", "read_thing"),
            text(report_json(plan)),
        )

    assert outcome.session.messages[-1].text == "done"
    assert ThingTool.ran_with == [{}, {}]
    assert (
        len([e for e in outcome.events if e.kind == "plan-loop.review_tool"]) == 2
    )
    assert ScriptedModel.tools_seen[2] is not None
    assert ScriptedModel.tools_seen[3] is not None
    assert ScriptedModel.tools_seen[4] is None, "the last call is tool-less"


async def test_review_tool_char_zero_disables_clipping(tmp_path, monkeypatch):
    """``review_tool_chars: 0`` feeds the full result back; the event still
    records its raw size."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    try:
        async with plan_assembly(plan_config={"review_tool_chars": 0}) as (
            _ctx,
            outcome,
            run,
        ):
            ThingTool.result = "y" * 500
            await run(
                text(plan),
                text("done"),
                tool_call("r1", "read_thing"),
                text(report_json(plan)),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    [tool_message] = [m for m in ScriptedModel.messages_seen[3] if m.role == "tool"]
    assert tool_message.text == "y" * 500
    [used] = [detail(e) for e in outcome.events if e.kind == "plan-loop.review_tool"]
    assert used["chars"] == 500


async def test_the_reviewer_sees_the_files_the_turn_wrote(tmp_path, monkeypatch):
    """The harness measures each written path and pre-reads it, so a reviewer
    that calls no tools still sees the actual artifact."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    (tmp_path / "out.txt").write_bytes(b"the artifact")
    try:
        async with plan_assembly(
            loop_config={"permissions": {"write_thing": "allow"}}
        ) as (_ctx, outcome, run):
            ThingTool.result = "the artifact"
            await run(
                text(plan),
                tool_call("t1", "write_thing", '{"path": "out.txt"}'),
                text("done"),
                text(
                    report_json(
                        plan,
                        artifacts=[
                            {
                                "path": "out.txt",
                                "exists": True,
                                "size": 12,
                                "limit": None,
                                "status": "pass",
                            }
                        ],
                    )
                ),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    assert {"path": str(tmp_path / "out.txt")} in ThingTool.ran_with, (
        "the evidence read ran"
    )
    review_prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "Files the turn wrote (checked now):" in review_prompt
    assert "out.txt" in review_prompt
    assert "the artifact" in review_prompt
    assert reviews(outcome)[-1]["tool_calls"] == 0, "the reviewer did not need its own read"
    evidence = [e for e in outcome.events if e.kind == "plan-loop.review_evidence"]
    assert len(evidence) == 1
    assert detail(evidence[0])["paths"] == ["out.txt"]


async def test_the_review_reads_past_a_repeat_read_digest(tmp_path, monkeypatch):
    """The harness asks a reader that declares ``force`` for the full text, so
    a file the turn already read reaches the reviewer as text, not a digest."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    path = tmp_path / "out.txt"
    path.write_text("the written artifact\n")
    reader = ReadFile(root=tmp_path)
    first = await reader.run({"path": "out.txt"})
    assert "the written artifact" in first
    assert "unchanged since your earlier read" in await reader.run({"path": "out.txt"})

    try:
        async with plan_assembly(
            loop_config={"permissions": {"write_thing": "allow"}}, reader=reader
        ) as (_ctx, outcome, run):
            await run(
                text(plan),
                tool_call("t1", "write_thing", '{"path": "out.txt"}'),
                text("done"),
                text(
                    report_json(
                        plan,
                        artifacts=[
                            {
                                "path": "out.txt",
                                "exists": True,
                                "size": path.stat().st_size,
                                "limit": None,
                                "status": "pass",
                            }
                        ],
                    )
                ),
            )
    finally:
        ThingTool.result = "the content"

    assert outcome.session.messages[-1].text == "done"
    review_prompt = ScriptedModel.messages_seen[-1][-1].text
    assert "the written artifact" in review_prompt
    assert "unchanged since your earlier read" not in review_prompt


# -- the closing review --------------------------------------------------------


def closing_script(
    plan: str, closing_reply: str, report: str
) -> tuple[Message, ...]:
    """The over-budget execution script: plan, two tool rounds, close, report."""
    return (
        text(plan),
        tool_call("t1", "read_thing"),
        tool_call("t2", "read_thing"),
        text(closing_reply),
        text(report),
    )


async def test_a_closing_gaps_verdict_rejects_the_close(tmp_path, monkeypatch):
    """A guard stop / round limit close is reviewed with ``closing=True``; gaps
    reject it -- the reply never lands, the marker does, and no repair call
    follows."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(loop_config={"max_rounds": 1}) as (_ctx, outcome, run):
        await run(*closing_script(plan, "closing", report_json(plan, verdict="gaps")))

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
    assert "goal: do it" in plan_file(tmp_path).read_text(), "the plan file is untouched"


async def test_a_closing_pass_commits_the_reply(tmp_path, monkeypatch):
    """A closing review that passes commits the capilogue's reply as usual."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(loop_config={"max_rounds": 1}) as (_ctx, outcome, run):
        await run(*closing_script(plan, "closing", report_json(plan)))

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
    async with plan_assembly(loop_config={"max_rounds": 1}) as (_ctx, outcome, run):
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
    plan = plan_yaml(goal="v1")
    async with plan_assembly(
        loop_config={"finish_retries": 5, "max_rounds": 1},
        plan_config={"approval": "manual"},
    ) as (_ctx, outcome, run):
        await run(text(plan))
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


async def test_a_closing_review_ignores_a_spent_review_budget(tmp_path, monkeypatch):
    """A natural gaps spends a review round; the close is still reviewed,
    because it cannot repair and is the last chance to reject."""
    monkeypatch.chdir(tmp_path)
    plan1 = plan_yaml(goal="v1")
    plan2 = plan_yaml(goal="v2")
    async with plan_assembly(
        loop_config={"finish_retries": 6, "max_rounds": 2},
        plan_config={"review_rounds": 2},
    ) as (_ctx, outcome, run):
        await run(
            text(plan1),
            tool_call("t1", "read_thing"),
            text("first"),
            text(report_json(plan1, verdict="gaps")),
            text(plan2),
            tool_call("t2", "read_thing"),
            tool_call("t3", "read_thing"),
            text("closing"),
            text(report_json(plan2)),
        )

    assert outcome.session.messages[-1].text == "closing"
    assert [review["verdict"] for review in reviews(outcome)] == ["gaps", "pass"]
    assert reviews(outcome)[-1]["closing"] is True


async def test_a_closing_review_failure_fails_open(tmp_path, monkeypatch):
    """A provider failure during the closing review is reported and the close
    commits, like every other broken gate."""
    from coco.api.errors import ProviderError

    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(loop_config={"max_rounds": 1}) as (_ctx, outcome, run):
        await run(
            text(plan),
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
    plan = plan_yaml()
    async with plan_assembly(
        loop_config={"max_rounds": 1}, plan_config={"review": False}
    ) as (_ctx, outcome, run):
        await run(
            text(plan),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            text("closing"),
        )

    assert outcome.session.messages[-1].text == "closing"
    assert reviews(outcome) == []
    assert len(ScriptedModel.messages_seen) == 4, "no closing review call"


async def test_an_empty_close_is_still_reviewed(tmp_path, monkeypatch):
    """The capilogue's empty reply is offered too: the review runs, its gaps
    reject the close, and the marker lands."""
    monkeypatch.chdir(tmp_path)
    plan = plan_yaml()
    async with plan_assembly(loop_config={"max_rounds": 1}) as (_ctx, outcome, run):
        await run(
            text(plan),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            Message.agent(""),
            text(report_json(plan, verdict="gaps")),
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
    plan = plan_yaml()
    async with plan_assembly(loop_config={"max_rounds": 1}) as (_ctx, outcome, run):
        await run(
            text(plan),
            tool_call("t1", "read_thing"),
            tool_call("t2", "read_thing"),
            Message.agent(""),
            text(report_json(plan)),
        )

    assert outcome.session.messages[-1].text == "(round limit reached)"
    assert reviews(outcome)[-1]["verdict"] == "pass"
    assert reviews(outcome)[-1]["closing"] is True
    rollbacks = [e.detail for e in outcome.events if e.kind is EventKind.ROLLBACK]
    assert rollbacks == [{"reason": "empty_capilogue"}]


