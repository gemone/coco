"""plan-executor-review: a turn scenario grown on the loop's own valves.

The loop stays a pure cycle -- model, tools, a tool-less reply ends it. This
plugin shapes one turn into three phases without changing the loop:

- the plan phase is read-only: non-read-only tools and unapproved shell
  commands are refused at the review seam, and ``turn_notes`` asks for a plan;
- the first tool-less reply is captured as the plan and written to a project
  file; ``approval: auto`` continues the same turn into execution, while
  ``approval: manual`` ends the turn and waits for ``/execute``;
- in execution a tool-less reply is offered to a review model call, whose
  ``GAPS`` verdict rides the finish gate as one corrective round.

State is per session and lives in this process; a restart starts a fresh
plan. The plan file is the durable artifact, under ``plan_dir`` relative to
the turn's working directory.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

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
from coco.api.models import Event, Message, Provenance, Session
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

#: The review call's system prompt: a JSON verdict, nothing else.
_REVIEW_SYSTEM = """\
You are the review phase of a coding agent. Decide whether the execution
fulfilled the approved plan and the user's request. A clear, honest report of
a blocker that the available tools cannot resolve is a pass. Answer with JSON
only: {"verdict": "pass"} or {"verdict": "gaps", "gaps": "..."}."""

#: The review call's user prompt.
_REVIEW_PROMPT = """\
Approved plan:
{plan}

Candidate final reply:
{reply}

Review the conversation and the work against the plan and the user's request.
Answer with the JSON verdict only."""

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
        r"\{(plan|plan_path|reply|gaps)\}",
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
        self, session: Session, spec: ModelSpec, reply: Message, model: Model
    ) -> str | None:
        """The finish gate: capture the plan, or review an execution reply.

        In the plan phases the first tool-less reply is the plan: it is
        written to the plan file, and auto approval returns the correction
        that executes it in the same turn. Manual approval returns ``None``,
        so the plan commits as the turn's answer and waits for ``/execute``.
        In execution, a configured review call asks whether the plan was
        fulfilled; ``pass`` accepts, ``gaps`` spends one corrective round.
        """
        state = self._state_for(session)
        self._last_session = session.id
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

    async def _review(
        self,
        session: Session,
        spec: ModelSpec,
        reply: Message,
        model: Model,
        state: _State,
    ) -> str | None:
        """Ask the review model about the candidate reply; gaps text or ``None``.

        The call uses the turn's own adapter and a review-specific system
        prompt, without tools and without streaming; its usage is outside the
        loop's turn snapshot, like every other plugin-owned call.
        """
        prompt = _fill(_REVIEW_PROMPT, plan=state.plan_text, reply=reply.text)
        messages = [*session.messages, Message.context(prompt)]
        # The turn's own spec, with only the review system prompt swapped in:
        # generation caps and sampling stay the deployment's, so a provider's
        # accepted parameter names are never guessed here.
        review_spec = msgspec.structs.replace(spec, system=_REVIEW_SYSTEM)
        try:
            answer = await complete_with_policy(
                model,
                messages,
                spec=review_spec,
                retries=self._cfg.review_retries,
                base_seconds=self._cfg.review_base_seconds,
            )
        except Exception as exc:
            self._emit(
                "review",
                {"session": session.id, "verdict": "error", "text": str(exc)[:300]},
            )
            raise
        try:
            verdict = _parse_verdict(answer.text)
        except ValueError as exc:
            self._emit(
                "review",
                {"session": session.id, "verdict": "error", "text": str(exc)[:300]},
            )
            raise
        self._emit(
            "review",
            {
                "session": session.id,
                "verdict": verdict.kind,
                "round": state.review_used + 1,
            },
        )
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
