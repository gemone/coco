"""plan-executor-review: a turn scenario grown on the loop's own valves.

The loop stays a pure cycle -- model, tools, a tool-less reply ends it. This
plugin shapes one turn into three phases without changing the loop:

- the plan phase is read-only: non-read-only tools and unapproved shell
  commands are refused at the review seam, and ``turn_notes`` asks for a plan;
- the first tool-less reply is captured as the plan and written to a project
  file; ``approval: auto`` continues the same turn into execution, while
  ``approval: manual`` ends the turn and waits for ``/execute``;
- in execution a tool-less reply is offered to a bounded review tool loop,
  whose ``GAPS`` verdict rides the finish gate as one corrective round; the
  reviewer may inspect the actual deliverables with the turn's read-only tools
  and statically allowed shell commands, bounded by its own call and tool
  budgets;
- the capilogue's closing reply is reviewed with ``closing=True``: gaps reject
  the close, the marker lands, and no repair round follows.

State is per session and lives in this process; a restart starts a fresh
plan. The plan file is the durable artifact, under ``plan_dir`` relative to
the turn's working directory.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import msgspec
from coco.agent.capabilities import Loop, Toolset
from coco.api.commands import CommandsSpec
from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import ConfigError
from coco.api.hooks import (
    CommandRuleSpec,
    FinishSpec,
    ToolReviewSpec,
    ToolVerdict,
    TurnNotesSpec,
    hookimpl,
)
from coco.api.models import Event, Message, Provenance, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import Model, ModelSpec, complete_with_policy
from coco.api.tools import Tool

#: The plan phase's call-time instruction. It says what the phase is for and
#: where it ends: a tool-less reply is the plan, not an execution.
_PLAN_NOTE = """\
PLANNING PHASE. Inspect the task with read-only tools; tools that change
files are refused, and shell commands run only when the static allow list
already approves them. Do not start the work. Reply with a concise numbered
execution plan and no tool calls; the plan is the phase's deliverable. State
assumptions instead of asking questions."""

#: The manual approval phase: the plan is on disk and waits for the operator.
_PLAN_PENDING_NOTE = """\
PLANNING PHASE. The plan is waiting for approval. Revise it when the user
asks, then reply with the updated numbered plan and no tool calls. Do not
execute anything until the operator approves it."""

#: The execution phase's instruction. It carries the plan and its file so a
#: fresh call after a correction or a tool round still sees what to do.
_EXECUTE_NOTE = """\
EXECUTION PHASE. The approved plan is in {plan_path}.

{plan}

Carry it out now with the available tools. Reply with the final result when
the work is done."""

#: The finish-gate correction that moves an auto-approved plan into execution.
_PLAN_TO_EXECUTE = """\
The plan below was captured and approved. Execute it now.

{plan}"""

#: The refusal a non-read-only tool gets during the plan phase.
_PLAN_TOOL_DENIAL = "the planning phase is read-only; reply with the plan first"

#: The refusal a shell command that skipped the static allow rules gets.
_PLAN_COMMAND_DENIAL = "the planning phase runs no shell commands; reply with the plan first"

#: The review call's system prompt: a JSON verdict, nothing else. The
#: reviewer is told to inspect the actual deliverables with the tools it was
#: given and not to trust the candidate's account of them.
_REVIEW_SYSTEM = """\
You are the review phase of a coding agent. Judge whether the execution
fulfilled the approved plan and the user's request from the actual
deliverables: inspect files with the read-only tools provided and run checks
with the statically allowed commands. Do not trust the candidate reply;
verify it. A clear, honest report of a blocker that the available tools cannot
resolve is a pass. Answer with JSON only: {"verdict": "pass"} or
{"verdict": "gaps", "gaps": "..."}."""

#: The review system prompt when no tools are available: the reviewer judges
#: the conversation, the plan and the candidate reply alone. Keeping the
#: tool-free wording separate is what makes ``review_tools: false`` a real
#: fallback rather than a call that never receives the tools it was promised.
_REVIEW_SYSTEM_TEXT_ONLY = """\
You are the review phase of a coding agent. Judge whether the execution
fulfilled the approved plan and the user's request from the conversation, the
plan and the candidate reply. A clear, honest report of a blocker that the
available tools cannot resolve is a pass. Answer with JSON only:
{"verdict": "pass"} or {"verdict": "gaps", "gaps": "..."}."""

#: The review call's user prompt. It names the plan file so the reviewer can
#: read it back when the plan text was clipped from its context.
_REVIEW_PROMPT = """\
Approved plan in {plan_path}:
{plan}

Actual outputs collected from the turn's environment:
{evidence}

Candidate final reply:
{reply}

Review the conversation, the plan and the actual work against the user's
request. Answer with the JSON verdict only."""

#: The closing review's extra line: the budget is spent, so gaps are a
#: rejection, not a request for a repair round.
_REVIEW_CLOSING = (
    "\n\nThe turn's budget is spent; any gap that remains rejects this close."
)

#: The last review call carries no tools; it must answer instead of asking for
#: another inspection.
_REVIEW_LAST = "\n\nNo more tool calls are available; answer the JSON verdict now."

#: Path-like argument names a write call may carry; the review evidence follows
#: these to the files the turn wrote.
_PATH_KEYS = ("path", "file", "file_path", "filename", "target")

#: The finish-gate correction a gaps verdict produces.
_GAPS_CORRECTION = """\
The review found gaps in the execution:
{gaps}

Address them now, then give the final result."""


class PlanConfig(Section, frozen=True):
    """The ``plan-loop`` section: the plan-executor-review scenario.

    ``enabled`` (default false) registers the scenario's hooks; the plugin is
    assembled with the agent profile but inert until a deployment asks for
    it. ``approval`` chooses how a captured plan moves on: ``"auto"``
    continues the same turn into execution through the finish gate,
    ``"manual"`` ends the turn at the plan and waits for ``/execute``.
    ``plan`` (default true) runs the read-only plan phase; false starts every
    session in execution. ``review`` (default true) runs the review model
    call before an execution reply commits; ``review_rounds`` (default 1, at
    least 1) bounds the corrective rounds a review may demand. ``plan_dir``
    is the plan file directory, relative to the turn's working directory.

    ``review_tools`` (default true) lets the reviewer inspect the actual
    deliverables with the turn's read-only tools and run shell commands the
    loop's static allow rules approve; the harness also pre-reads the files the
    turn wrote into the review prompt, so a zero-tool verdict still sees them.
    False restores the single tool-less call. ``review_tool_rounds`` (default
    4, at least 1) is the reviewer's total model-call budget -- the last call
    is tool-less and must answer the verdict; ``review_tool_calls`` (default 8,
    at least 1) bounds the tool attempts it may process; ``review_tool_chars``
    (default 4000, at least 0) clips one result fed back, and ``0`` disables
    the clip. The reviewer never prompts a human and never starts a background
    job.

    ``instructions`` is deployment text appended to every phase note; the
    phase prompts themselves are the plugin's content, not configuration.
    ``review_retries`` and ``review_base_seconds`` configure the hidden review
    call's rate-limit policy; its generation parameters are the turn's own, so
    a provider-specific cap key is never invented here.

    The finish gate's budget must cover the phases: ``agent-loop``
    ``finish_retries`` needs ``1 + review_rounds`` with auto approval and
    ``review_rounds`` with manual approval; setup refuses the assembly when the
    selected loop cannot report a sufficient budget. ``strict_final_answer``
    should stay off while ``plan`` is on: a multi-line plan is not a wrapped
    final answer, and setup refuses that combination too.
    """

    enabled: bool = False
    approval: Literal["auto", "manual"] = "auto"
    plan: bool = True
    review: bool = True
    review_rounds: Annotated[int, msgspec.Meta(ge=1)] = 1
    review_tools: bool = True
    review_tool_rounds: Annotated[int, msgspec.Meta(ge=1)] = 4
    review_tool_calls: Annotated[int, msgspec.Meta(ge=1)] = 8
    review_tool_chars: Annotated[int, msgspec.Meta(ge=0)] = 4000
    plan_dir: str = ".agents/plans"
    instructions: str = ""
    review_retries: Annotated[int, msgspec.Meta(ge=0)] = 1
    review_base_seconds: Annotated[float, msgspec.Meta(ge=0)] = 1.0


@dataclass
class _State:
    """One session's phase and plan. Process-lifetime; a restart replans."""

    phase: Literal["plan", "pending", "execute"]
    marker: int = 0
    plan_text: str = ""
    plan_path: Path | None = None
    review_used: int = 0


@dataclass(frozen=True)
class _Verdict:
    """A parsed review answer: ``pass``, or ``gaps`` with the reviewer's text."""

    kind: str
    gaps: str = ""


def _fill(template: str, **values: str) -> str:
    """Substitute the template's placeholders in one pass.

    A single pass matters: model-authored text inserted for ``{plan}`` or
    ``{reply}`` may itself contain a later placeholder, and a chained
    ``str.replace`` would rewrite it.
    """
    return re.sub(
        r"\{(plan|plan_path|reply|gaps|evidence)\}",
        lambda match: values.get(match.group(1), match.group(0)),
        template,
    )


def _json_object(text: str) -> str:
    """The first balanced JSON object in ``text``, fences and prose tolerated.

    Review replies commonly arrive wrapped in a code fence or a sentence; the
    same balanced-object scan the auto-review plugin uses keeps a usable
    verdict from being thrown away as a parse failure.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[A-Za-z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    if start < 0:
        raise ValueError("review reply carries no JSON object")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(stripped)):
        char = stripped[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : index + 1]
    raise ValueError("review reply has an unbalanced JSON object")


def _parse_verdict(text: str) -> _Verdict:
    """The review call's JSON verdict.

    A reply with no usable object raises ``ValueError``; the finish gate's
    fail-open path reports it and accepts the execution reply, exactly as it
    treats a provider failure.
    """
    data = json.loads(_json_object(text))
    if not isinstance(data, dict):
        raise ValueError("review reply is not a JSON object")
    kind = data.get("verdict")
    if kind == "pass":
        return _Verdict("pass")
    if kind == "gaps":
        gaps = data.get("gaps")
        if not isinstance(gaps, str) or not gaps.strip():
            raise ValueError("a gaps verdict needs non-empty gaps text")
        return _Verdict("gaps", gaps.strip())
    raise ValueError(f"review reply has no known verdict: {kind!r}")


def _review_clip(text: str, limit: int) -> str:
    """``text`` head-and-tail clipped for the reviewer; ``0`` disables the clip.

    A local twin of the loop's ledger clip: the loop's helper is private, and
    the reviewer's results are a different budget. Both edges survive, so a
    check's summary or a file's closing lines reach the reviewer even when the
    middle is dropped.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f"{text[:head]}\n…(clipped {len(text) - head - tail} chars)\n{text[-tail:]}"


class _PlanCommand:
    """``/plan [show]``: enter the plan phase, or print the recorded plan."""

    name = "plan"
    summary = "enter the plan phase, or show the plan with 'show'"

    def __init__(self, plugin: PlanLoop) -> None:
        self._plugin = plugin

    async def run(self, ctx: Context, arguments: str) -> str | None:
        return self._plugin.plan_command(arguments)


class _ExecuteCommand:
    """``/execute``: approve the recorded plan and switch to execution."""

    name = "execute"
    summary = "approve the plan and enter the execution phase"

    def __init__(self, plugin: PlanLoop) -> None:
        self._plugin = plugin

    async def run(self, ctx: Context, arguments: str) -> str | None:
        return self._plugin.execute_command()


class PlanLoop(Plugin):
    """Provides no capability: the scenario is a set of hooks on the loop.

    Setup registers the phase notes, the plan-phase refusals, the finish-gate
    plan capture and review, and the two operator commands. The loop, the
    driver and ``Loop`` itself are untouched; disabling the section or
    leaving the profile without the plugin leaves every behavior as it was.
    """

    provides = ()
    config_spec = PlanConfig
    #: Ordering only: the shipped agent-loop provides the Toolset and must be
    #: set up first, so the policy guard can read its public budget.
    requires = (Toolset,)

    def __init__(self) -> None:
        self._cfg = PlanConfig()
        self._ctx: Context | None = None
        #: The selected loop, cached in setup: the reviewer reads its
        #: ``tool_policy`` and ``command_verdict``, which the ``Loop``
        #: protocol does not declare.
        self._loop: Loop | None = None
        self._states: dict[str, _State] = {}
        self._last_session: str | None = None
        #: The session whose turn is running. ``review_tool`` and
        #: ``command_rule`` have no Session, and their calls run in the turn's
        #: task right after ``turn_notes`` set this.
        self._current: ContextVar[str | None] = ContextVar(
            f"plan-loop-{id(self)}", default=None
        )

    async def setup(self, ctx: Context) -> None:
        """Read the section, then register the scenario when it is enabled.

        A disabled plugin declares no hooks and contributes no commands, so
        an assembly that lists it behaves exactly like one that does not.
        """
        self._cfg = ctx.config(PlanConfig)
        self._ctx = ctx
        # The reviewer reads the loop's public tool policy and static command
        # rules; a loop implementation without them degrades to the read-only
        # toolset and the single tool-less call.
        self._loop = ctx.try_select(Loop, "simple")
        if not self._cfg.enabled:
            return
        ctx.register_hookspecs(TurnNotesSpec)
        ctx.register_hookspecs(ToolReviewSpec)
        ctx.register_hookspecs(CommandRuleSpec)
        ctx.register_hookspecs(FinishSpec)
        ctx.register_hookspecs(CommandsSpec)
        ctx.register_hooks(self)
        # The front reports session switches; commands have no Session, so the
        # last event is how they learn which session is active before its
        # first turn.
        ctx.subscribe(self._on_session, kinds=("sessions.begun",), name="plan-loop")
        self._check_policy(ctx)

    def _check_policy(self, ctx: Context) -> None:
        """Refuse an assembly whose loop cannot fund the phases.

        The plan capture spends one finish-gate unit and each review round
        spends one more; the shipped loop's budget defaults to one, so a
        deployment that turns the scenario on without raising it would
        silently lose the review phase. The check is the loud alternative.
        A multi-line plan also cannot coexist with ``strict_final_answer``.
        """
        simple = ctx.try_select(Loop, "simple")
        finish = getattr(simple, "finish_retries", None) if simple is not None else None
        strict = bool(getattr(simple, "strict_final_answer", False)) if simple is not None else False
        required = 0
        if self._cfg.approval == "auto" and self._cfg.plan:
            required += 1
        if self._cfg.review:
            required += self._cfg.review_rounds
        if not isinstance(finish, int) or isinstance(finish, bool) or finish < required:
            raise ConfigError(
                "plan-loop needs agent-loop.finish_retries >= "
                f"{required} (approval={self._cfg.approval!r}, plan={self._cfg.plan}, "
                f"review={self._cfg.review}, review_rounds={self._cfg.review_rounds}); "
                f"the selected loop reports {finish!r}"
            )
        if self._cfg.plan and strict:
            raise ConfigError(
                "plan-loop cannot run the plan phase with "
                "agent-loop.strict_final_answer: plans are multi-line. "
                "Set strict_final_answer: false or plan: false"
            )

    async def _on_session(self, event: Event) -> None:
        """Track the front's active session for the session-less commands."""
        detail = event.detail or {}
        session = detail.get("id") if isinstance(detail, dict) else None
        if session:
            self._last_session = str(session)

    # -- phase instructions -------------------------------------------------

    @hookimpl(tryfirst=True)
    def turn_notes(
        self, session: Session, spec: ModelSpec, calls: Sequence[object]
    ) -> str | None:
        """The call-time phase instruction, refreshed before every model call.

        ``turn_notes`` is the only hook that both sees the session and runs
        before each call, so it is where the phase state is created and where
        the no-session review hooks learn whose turn is running.
        """
        state = self._state_for(session)
        self._last_session = session.id
        self._current.set(session.id)
        if state.phase == "execute":
            if not state.plan_text and not self._cfg.plan:
                return None
            path = str(state.plan_path) if state.plan_path is not None else "(none)"
            note = _fill(
                _EXECUTE_NOTE,
                plan_path=path,
                plan=state.plan_text or "(no plan recorded)",
            )
        elif state.phase == "pending":
            note = _PLAN_PENDING_NOTE
        else:
            note = _PLAN_NOTE
        extra = self._cfg.instructions.strip()
        return f"{note}\n\n{extra}" if extra else note

    # -- read-only enforcement ----------------------------------------------

    @hookimpl(tryfirst=True)
    async def review_tool(self, tool: Tool) -> ToolVerdict | None:
        """Refuse non-read-only tools while the session is planning.

        Read-only tools never reach this hook; the explicit check is there
        for a caller that asks anyway.
        """
        state = self._phase_state()
        if state is not None and state.phase in ("plan", "pending") and not tool.read_only:
            return ToolVerdict("deny", _PLAN_TOOL_DENIAL)
        return None

    @hookimpl(tryfirst=True)
    async def command_rule(self, command: str) -> ToolVerdict | None:
        """Refuse shell commands the static allow rules did not settle.

        The loop consults static rules first: an allow rule is its approval
        and never reaches this hook. The plan phase is a workflow constraint,
        not a sandbox, and the module README says so.
        """
        state = self._phase_state()
        if state is not None and state.phase in ("plan", "pending"):
            return ToolVerdict("deny", _PLAN_COMMAND_DENIAL)
        return None

    # -- capture and review -------------------------------------------------

    @hookimpl(tryfirst=True)
    async def review_finish(
        self,
        session: Session,
        spec: ModelSpec,
        reply: Message,
        model: Model,
        closing: bool,
    ) -> str | None:
        """The finish gate: capture the plan, or review an execution reply.

        In the plan phases the first tool-less reply is the plan: it is
        written to the plan file, and auto approval returns the correction
        that executes it in the same turn. Manual approval returns ``None``,
        so the plan commits as the turn's answer and waits for ``/execute``.

        In execution, a configured review call asks whether the plan was
        fulfilled; ``pass`` accepts, ``gaps`` spends one corrective round.

        ``closing`` marks the capilogue's close. A close in the plan or
        pending phase is never captured as a plan: the trace records
        ``skipped`` and the close commits. An execution close is reviewed
        whatever ``review_used`` spent, and its gaps are a rejection signal --
        the loop rolls the close back and lands the marker. Closing reviews
        spend no corrective round.
        """
        state = self._state_for(session)
        self._last_session = session.id
        if closing:
            if state.phase in ("plan", "pending"):
                self._emit(
                    "review",
                    {"session": session.id, "verdict": "skipped", "closing": True},
                )
                return None
            if not self._cfg.review:
                return None
            gaps = await self._review(
                session, spec, reply, model, state, closing=True
            )
            return None if gaps is None else _fill(_GAPS_CORRECTION, gaps=gaps)
        if state.phase in ("plan", "pending"):
            return self._capture(session, reply, state)
        if not self._cfg.review or state.review_used >= self._cfg.review_rounds:
            return None
        gaps = await self._review(session, spec, reply, model, state)
        if gaps is None:
            return None
        state.review_used += 1
        return _fill(_GAPS_CORRECTION, gaps=gaps)

    def _capture(self, session: Session, reply: Message, state: _State) -> str | None:
        """Record the plan; return the auto-approval correction or ``None``."""
        plan = reply.text.strip()
        if not plan:
            return None
        state.plan_text = plan
        state.plan_path = self._write_plan(session, plan)
        if self._cfg.approval == "manual":
            state.phase = "pending"
            self._emit(
                "phase",
                {"session": session.id, "phase": "pending", "plan_chars": len(plan)},
            )
            return None
        state.phase = "execute"
        self._emit(
            "phase",
            {"session": session.id, "phase": "execute", "plan_chars": len(plan)},
        )
        return _fill(_PLAN_TO_EXECUTE, plan=plan)

    def _write_plan(self, session: Session, plan: str) -> Path | None:
        """Write the plan file, or report and continue when the disk refuses."""
        directory = Path.cwd() / self._cfg.plan_dir
        digest = hashlib.sha256(session.id.encode("utf-8")).hexdigest()[:8]
        safe = (re.sub(r"[^A-Za-z0-9_.-]", "_", session.id) or "session")[:60]
        path = directory / f"{safe}-{digest}.md"
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"# plan · {session.id} · {stamp}\n\n{plan}\n", encoding="utf-8"
            )
        except OSError as exc:
            self._emit("error", {"session": session.id, "text": str(exc)[:300]})
            return None
        return path

    def _tool_policy(self, tool: Tool) -> str:
        """The loop's permission policy for one tool, or the read-only default.

        ``Loop`` does not declare ``tool_policy``; a loop implementation
        without it degrades to the same default rule the shipped loop uses:
        read-only tools are allowed, everything else needs approval.
        """
        policy_of = getattr(self._loop, "tool_policy", None)
        if policy_of is not None:
            return policy_of(tool.name, tool)
        return "allow" if tool.read_only else "ask"

    def _review_tools(self, session: Session, spec: ModelSpec) -> tuple[Tool, ...]:
        """The tools the reviewer may call: read-only ones plus command tools.

        The effective toolset is the loop's own -- ``tools_exclude`` already
        applied -- so the reviewer sees the tools the turn could call. A tool
        the permission policy denies is not offered at all. Only read-only
        tools and tools taking a ``command`` argument are candidates: the
        reviewer inspects the deliverables and runs the deployment's
        statically allowed checks, nothing else. ``review_tools: false``
        answers ``()`` and restores the single tool-less call; a loop with no
        ``command_verdict`` gets the read-only half only.
        """
        ctx = self._ctx
        if ctx is None or not self._cfg.review_tools:
            return ()
        toolset = ctx.try_select(Toolset)
        if toolset is None:
            return ()
        command_verdict = getattr(self._loop, "command_verdict", None)
        chosen: list[Tool] = []
        for tool in toolset.tools(ctx, session, spec):
            policy = self._tool_policy(tool)
            if policy == "deny":
                continue
            if tool.read_only:
                if policy == "allow":
                    chosen.append(tool)
                continue
            if command_verdict is None:
                continue
            properties = tool.parameters.get("properties")
            if isinstance(properties, Mapping) and "command" in properties:
                chosen.append(tool)
        return tuple(chosen)

    def _written_paths(self, session: Session, spec: ModelSpec) -> tuple[str, ...]:
        """The files the turn wrote, newest first, deduplicated and capped.

        A write is a call to a tool that is not read-only; its arguments name
        the file under one of ``_PATH_KEYS``. The review evidence follows those
        paths, so the reviewer sees the final artifacts even when it never
        calls a tool itself.
        """
        ctx = self._ctx
        if ctx is None:
            return ()
        toolset = ctx.try_select(Toolset)
        if toolset is None:
            return ()
        read_only = {
            tool.name: tool.read_only for tool in toolset.tools(ctx, session, spec)
        }
        found: list[str] = []
        for message in reversed(session.messages):
            if message.role != "assistant":
                continue
            for call in message.tool_calls:
                if read_only.get(call.name, True):
                    continue
                try:
                    arguments = json.loads(call.arguments)
                except ValueError:
                    continue
                if not isinstance(arguments, Mapping):
                    continue
                for key in _PATH_KEYS:
                    value = arguments.get(key)
                    if isinstance(value, str) and value and value not in found:
                        found.append(value)
                        break
        return tuple(found[:8])

    async def _evidence(
        self, session: Session, spec: ModelSpec, tools: Sequence[Tool]
    ) -> str:
        """A compact snapshot of the files the turn wrote, for the reviewer.

        The reviewer is not trusted to inspect on its own: the harness runs the
        same read-only tools first, one read per written path, and puts the
        result in the prompt. Tool calls made here are evidence, not reviewer
        attempts, so they do not spend ``review_tool_calls``. A read failure is
        reported in place; the review continues.
        """
        paths = self._written_paths(session, spec)
        if not paths:
            return (
                "(no file path was written by the turn; inspect the work with "
                "the tools)"
            )
        reader = next(
            (
                tool
                for tool in tools
                if tool.read_only
                and (
                    "path" in (tool.parameters.get("properties") or {})
                    or "read" in tool.name
                )
            ),
            None,
        )
        command_tool = next(
            (
                tool
                for tool in tools
                if not tool.read_only
                and "command" in (tool.parameters.get("properties") or {})
            ),
            None,
        )
        lines: list[str] = []
        for path in paths:
            if reader is not None:
                try:
                    raw = str(await reader.run({"path": path}))
                except Exception as exc:
                    detail = f"(unreadable: {exc})"
                else:
                    detail = (
                        f"{len(raw)} chars\n"
                        f"{_review_clip(raw, self._cfg.review_tool_chars)}"
                    )
            elif command_tool is not None:
                command = f"wc -c -- {shlex.quote(path)}"
                if self._review_denial(command_tool, {"command": command}) is None:
                    try:
                        detail = str(await command_tool.run({"command": command})).strip()
                    except Exception as exc:
                        detail = f"(unreadable: {exc})"
                else:
                    detail = "(the static rules do not allow reading its size)"
            else:
                detail = "(no read-only file tool or allowed command to inspect it)"
            lines.append(f"- {path}: {detail}")
        text = "Files the turn wrote (checked now):\n" + "\n".join(lines)
        self._emit(
            "review_evidence",
            {"session": session.id, "paths": list(paths), "chars": len(text)},
        )
        return text

    def _review_denial(self, tool: Tool, arguments: Mapping[str, Any]) -> str | None:
        """Why the reviewer may not run this call, or ``None`` when it may.

        The reviewer runs only read-only tools and shell commands the loop's
        static rules approve; the command tool's permission entry gates whether
        it is offered at all, and the rule table gates each command. The rules
        are a workflow constraint, not a sandbox -- a misdeclared ``read_only``
        tool still runs, and quoting or expansion walks past a rule, as
        everywhere else. A command no rule settles is refused, and so is every
        ``background`` call: the reviewer starts no jobs.
        """
        policy = self._tool_policy(tool)
        if policy == "deny":
            return f"(denied: {tool.name} is denied by the permission policy)"
        if arguments.get("background"):
            return f"(denied: {tool.name} may not start a background job in review)"
        if tool.read_only:
            if policy != "allow":
                return f"(denied: {tool.name} needs an approval the review does not give)"
            return None
        command = arguments.get("command")
        if not isinstance(command, str):
            return f"(denied: {tool.name} needs a command the review can check)"
        verdict_of = getattr(self._loop, "command_verdict", None)
        if verdict_of is None:
            return f"(denied: {tool.name} has no static rule the review can consult)"
        verdict = verdict_of(command)
        if verdict is None:
            return f"(denied: {tool.name} has no static allow rule)"
        action, rule = verdict
        if action == "deny":
            return f"(denied: {tool.name} by rule {rule})"
        return None

    async def _review_call(
        self, session: Session, call: ToolCall, tools: Sequence[Tool], used: int
    ) -> str:
        """One reviewer tool call, run under the review's read-only rules.

        ``used`` is the attempt's 1-based position across the whole review;
        past ``review_tool_calls`` the call does not resolve. An unknown tool,
        malformed arguments, a refusal and a tool failure all come back as
        result text so the reviewer can correct itself, never as an exception
        out of the review. One ``plan-loop.review_tool`` event records every
        attempt, allowed or not.
        """
        allowed = False
        reason = ""
        if used > self._cfg.review_tool_calls:
            result = "(review tool call budget exhausted)"
            reason = "review tool call budget"
        else:
            tool = next((candidate for candidate in tools if candidate.name == call.name), None)
            if tool is None:
                result = f"(unknown tool: {call.name})"
                reason = "unknown tool"
            else:
                try:
                    arguments = json.loads(call.arguments)
                except ValueError as exc:
                    result = f"(invalid arguments: {exc})"
                    reason = "invalid arguments"
                else:
                    if not isinstance(arguments, dict):
                        result = "(invalid arguments: the arguments must be a JSON object)"
                        reason = "invalid arguments"
                    else:
                        denial = self._review_denial(tool, arguments)
                        if denial is not None:
                            result = denial
                            reason = denial
                        else:
                            allowed = True
                            try:
                                result = str(await tool.run(arguments))
                            except Exception as exc:
                                result = f"(error: {exc})"
        raw_chars = len(result)
        result = _review_clip(result, self._cfg.review_tool_chars)
        detail: dict[str, object] = {
            "session": session.id,
            "tool": call.name,
            # The event keeps a short argument head regardless of the result
            # clip, so a trace stays readable when the clip is off.
            "args": _review_clip(call.arguments, 300),
            "chars": raw_chars,
            "allowed": allowed,
        }
        if reason:
            detail["reason"] = reason
        self._emit("review_tool", detail)
        return result

    async def _review(
        self,
        session: Session,
        spec: ModelSpec,
        reply: Message,
        model: Model,
        state: _State,
        *,
        closing: bool = False,
    ) -> str | None:
        """Ask the review model about the candidate reply; gaps text or ``None``.

        The reviewer runs a bounded tool loop so it judges the actual
        deliverables, not the candidate's account of them: each call sees the
        conversation plus the review prompt, and a reply carrying tool calls
        has them run under the review's read-only rules before the next call.
        Before the first call the harness gathers a compact evidence pack --
        the files the turn wrote, each read with the same read-only tools --
        and puts it in the prompt, so a reviewer that calls no tools still
        sees the actual artifacts. ``review_tool_rounds`` bounds the model
        calls, the last of which is tool-less and must answer;
        ``review_tool_calls`` bounds the attempts that may run;
        ``review_tool_chars`` clips one result fed back. The
        commands are the loop's static allow rules, never its gate, tool
        review or rule hooks: the reviewer inspects, it does not ask.

        The calls go through ``complete_with_policy`` directly rather than the
        loop's ``_complete``, so their model calls and usage stay outside the
        turn's ``TurnSnapshot``, like every other plugin-owned call. A closing
        review (``closing=True``) judges the capilogue's reply after the budget
        is spent: its gaps are only a rejection signal, never a repair prompt.
        """
        verdict: _Verdict | None = None
        used = 0
        try:
            # Toolset enumeration is inside the guard: a broken contributor
            # reports the review error instead of skipping the event.
            tools = self._review_tools(session, spec)
            evidence = (
                await self._evidence(session, spec, tools)
                if tools
                else "(tool-based evidence is disabled)"
            )
            path = str(state.plan_path) if state.plan_path is not None else "(none)"
            prompt = _fill(
                _REVIEW_PROMPT,
                plan=state.plan_text,
                plan_path=path,
                evidence=evidence,
                reply=reply.text or "(no final reply)",
            )
            if closing:
                prompt = f"{prompt}{_REVIEW_CLOSING}"
            messages = [*session.messages, Message.context(prompt)]
            # The turn's own spec, with only the review system prompt swapped
            # in: generation caps and sampling stay the deployment's, so a
            # provider's accepted parameter names are never guessed here. A
            # review with no tools gets the tool-free prompt; the last call of
            # a tool review is tool-less too and is told to answer.
            review_spec = msgspec.structs.replace(
                spec, system=_REVIEW_SYSTEM if tools else _REVIEW_SYSTEM_TEXT_ONLY
            )
            limit = self._cfg.review_tool_rounds if tools else 1
            for index in range(limit):
                last = index + 1 == limit
                if last and tools:
                    messages.append(Message.context(_REVIEW_LAST))
                answer = await complete_with_policy(
                    model,
                    messages,
                    spec=review_spec,
                    tools=None if last else tools,
                    retries=self._cfg.review_retries,
                    base_seconds=self._cfg.review_base_seconds,
                )
                if not answer.tool_calls:
                    verdict = _parse_verdict(answer.text)
                    break
                if last:
                    raise ValueError("review kept calling tools after its budget")
                messages.append(
                    Message.agent(answer.text, tool_calls=answer.tool_calls)
                )
                for call in answer.tool_calls:
                    used += 1
                    result = await self._review_call(session, call, tools, used)
                    messages.append(Message.tool(call.id, result))
        except Exception as exc:
            detail: dict[str, object] = {
                "session": session.id,
                "verdict": "error",
                "text": str(exc)[:300],
            }
            if closing:
                detail["closing"] = True
            self._emit("review", detail)
            raise
        assert verdict is not None
        detail = {
            "session": session.id,
            "verdict": verdict.kind,
            "tool_calls": used,
        }
        if closing:
            detail["closing"] = True
        else:
            detail["round"] = state.review_used + 1
        self._emit("review", detail)
        return verdict.gaps or None

    # -- commands -----------------------------------------------------------

    @hookimpl
    def commands(self) -> tuple[object, ...]:
        """The operator's two controls: enter planning, approve the plan."""
        return (_PlanCommand(self), _ExecuteCommand(self))

    def plan_command(self, arguments: str) -> str:
        """``/plan``: reset to planning; ``/plan show`` prints the plan."""
        state = self._last_state()
        if arguments.strip() == "show":
            if state is None or not state.plan_text:
                return "(no plan recorded)"
            return state.plan_text
        session = self._last_session
        if session is None:
            return "plan phase on; send a message to start planning"
        if state is None:
            # ``/plan`` is an explicit operator request: it enters planning
            # even when the section starts sessions in execution.
            state = _State(phase="plan")
            self._states[session] = state
        state.phase = "plan"
        state.plan_text = ""
        state.plan_path = None
        state.review_used = 0
        self._emit("phase", {"session": session, "phase": "plan"})
        return "plan phase on; describe the task in your next message"

    def execute_command(self) -> str:
        """``/execute``: approve the recorded plan and enter execution."""
        state = self._last_state()
        if state is None or not state.plan_text:
            return "no plan to execute; run /plan first"
        if state.phase == "execute":
            return "already executing; send your next message"
        state.phase = "execute"
        self._emit("phase", {"session": self._last_session, "phase": "execute"})
        return "plan approved; execution on; send your next message"

    # -- state helpers ------------------------------------------------------

    def _state_for(self, session: Session) -> _State:
        """The session's state, created in the plan phase when absent.

        A new human turn resets the corrective-review budget; the phase and
        the plan persist until ``/plan`` starts a new plan, which is what
        makes manual approval work across turns.
        """
        marker = sum(
            1
            for message in session.messages
            if message.role == "user" and message.provenance is Provenance.HUMAN
        )
        state = self._states.get(session.id)
        if state is None:
            state = _State(
                phase="plan" if self._cfg.plan else "execute", marker=marker
            )
            self._states[session.id] = state
        elif state.marker != marker:
            state.marker = marker
            state.review_used = 0
        return state

    def _phase_state(self) -> _State | None:
        """The current turn's state from the session id ``turn_notes`` set."""
        session = self._current.get()
        return self._states.get(session) if session is not None else None

    def _last_state(self) -> _State | None:
        """The most recent session's state, for the session-less commands."""
        return self._states.get(self._last_session) if self._last_session else None

    def _emit(self, kind: str, detail: dict[str, object]) -> None:
        """A scenario event; a refused bus never replaces a phase decision."""
        ctx = self._ctx
        if ctx is None:
            return
        with contextlib.suppress(Exception):
            ctx.try_emit(Event(kind=f"plan-loop.{kind}", detail=detail))
