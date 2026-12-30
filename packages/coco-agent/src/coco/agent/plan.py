"""plan-executor-review: a turn scenario grown on the loop's own valves.

The loop stays a pure cycle -- model, tools, a tool-less reply ends it. This
plugin shapes one turn into a fixed state machine without changing the loop:

- every human turn starts in ``plan`` (or ``execute`` when ``plan: false``);
- the plan phase is read-only: non-read-only tools and unapproved shell
  commands are refused at the review seam, and ``turn_notes`` asks for one
  fenced YAML plan. The plan is parsed against a small schema -- goal,
  requirements, ordered steps with earlier-only dependencies, and acceptance
  checks/artifacts -- and the canonical YAML is written to the plan file;
- ``approval: auto`` continues the same turn into execution, while
  ``approval: manual`` ends the turn in ``pending`` and waits for ``/execute``;
- in execution the harness records a work log from measured artifacts and
  checks (never the model's account), then a bounded review tool loop answers a
  strict JSON report. The report is cross-checked against the work log:
  measured sizes and exit codes are authoritative, and a pass contradicted by
  a failing, missing or oversize measured point becomes gaps;
- gaps return to ``plan`` while the ``review_rounds`` budget lasts, so the
  next model call writes a revised plan; once the budget is spent the reply
  commits with the gaps recorded;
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
import stat
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
import msgspec
from coco.agent.capabilities import Loop, Toolset
from coco.agent.command_result import parse_exit_header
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
from coco.api.shells import work_dir, working_root
from coco.api.tools import Tool
from coco.api.yaml import YAMLTextError, dumps, loads

#: The plan schema every plan prompt shows. The model must see every field.
_PLAN_SCHEMA = """\
```yaml
goal: "..."
requirements:
  - {id: R1, text: "..."}
steps:
  - id: S1
    action: "..."
    depends_on: []
    files: []
    deliverable: null
    check: null
acceptance:
  - {id: A1, check: null, artifact: null, max_bytes: null}
```"""

#: The plan phase's call-time instruction. It says what the phase is for, the
#: schema it wants, and where it ends: one fenced YAML block is the plan.
_PLAN_NOTE = """\
PLANNING PHASE. Inspect the task with read-only tools; tools that change
files are refused, and shell commands run only when the static allow list
already approves them. Do not start the work. Reply with exactly one ```yaml
fenced block and no tool calls; the plan is the phase's deliverable.

{plan_schema}

Rules: ids are unique; a step's depends_on names earlier steps only; steps
execute in order; a step check is a shell command the harness may run;
acceptance lists the task's own commands, artifacts and byte limits. Keep the
whole plan under {max_chars} characters. State assumptions instead of asking
questions."""

#: The manual approval phase: the plan is on disk and waits for the operator.
_PLAN_PENDING_NOTE = """\
PLANNING PHASE. The plan is waiting for approval. Revise it when the user
asks, then reply with the updated plan as one ```yaml fenced block and no
tool calls. The plan awaits /execute; a new plan replaces it.

{plan_schema}"""

#: The finish-gate correction that moves an auto-approved plan into execution.
_PLAN_TO_EXECUTE = """\
Execute the approved plan now. Run the steps in order, run each step's
check, then reply with the final result.

{plan}"""

#: The parse failure's correction: the problem, the schema, and the one
#: acceptable reply shape.
_PLAN_FORMAT_CORRECTION = """\
The plan was rejected: {problem}

Return only one ```yaml fenced block in this schema:
{plan_schema}"""

#: The execution phase's instruction. It carries the plan and its file so a
#: fresh call after a correction or a tool round still sees what to do.
_EXECUTE_NOTE = """\
EXECUTION PHASE. The approved plan is in {plan_path}.

{plan}

Run the steps in order; do not skip a step without recording a blocker. Run
each step's check. Reply with the final result when the work is done."""

#: The refusal a non-read-only tool gets during the plan phase.
_PLAN_TOOL_DENIAL = "the planning phase is read-only; reply with the plan first"

#: The refusal a shell command that skipped the static allow rules gets.
_PLAN_COMMAND_DENIAL = "the planning phase runs no shell commands; reply with the plan first"

#: The review report's shape. It rides the review prompt after the plan and
#: the work log, so the reviewer sees exactly which keys are required.
_REPORT_SCHEMA = """\
{"verdict": "pass|gaps",
 "requirements": [{"id": "R1", "status": "met|missing|unknown", "evidence": "..."}],
 "steps": [{"id": "S1", "status": "done|partial|missing|blocked", "evidence": "..."}],
 "artifacts": [{"path": "/app/out.c", "exists": true, "size": 10842, "limit": 5000, "status": "pass|fail"}],
 "checks": [{"id": "A1", "command": "...", "ran": true, "exit": 1, "status": "pass|fail|unknown", "output_head": "..."}],
 "gaps": [{"id": "G1", "source": "S2", "problem": "...", "fix": "..."}]}"""

#: The review call's system prompt: a JSON report, nothing else. The reviewer
#: is told to inspect the actual deliverables with the tools it was given and
#: not to trust the candidate's account of them; the harness re-measures.
_REVIEW_SYSTEM = """\
You are the review phase of a coding agent. Judge whether the execution
fulfilled the approved plan and the user's request from the actual
deliverables: inspect files with the read-only tools provided and run checks
with the statically allowed commands. Do not trust the candidate reply;
verify it. The harness re-measures every artifact and re-runs every check;
measured sizes and exit codes override the report, and a pass contradicted by
a measured failure becomes gaps. The report must carry exactly one entry for
every plan requirement, step, artifact and required check; a missing entry is
a gap. A step that cannot be completed is reported as blocked with its
evidence and is a gap; the final answer may still explain the blocker. Answer
with the review JSON only."""

#: The review system prompt when no tools are available: the reviewer judges
#: the conversation, the plan, the work log and the candidate reply alone.
#: Keeping the tool-free wording separate is what makes ``review_tools: false``
#: a real fallback rather than a call that never receives the tools it was
#: promised.
_REVIEW_SYSTEM_TEXT_ONLY = """\
You are the review phase of a coding agent. Judge whether the execution
fulfilled the approved plan and the user's request from the conversation, the
plan, the work log and the candidate reply. The harness re-measures what it
can; measured sizes and exit codes override the report. The report must carry
exactly one entry for every plan requirement, step, artifact and required
check; a missing entry is a gap. A step that cannot be completed is reported
as blocked with its evidence and is a gap; the final answer may still explain
the blocker. Answer with the review JSON only."""

#: The review call's user prompt. It carries the canonical plan, the measured
#: work log and the candidate reply. The literal ``Candidate final reply:``
#: line is part of the module's observable contract.
_REVIEW_PROMPT = """\
Approved plan in {plan_path}:
{plan}

Work log measured from the turn (the harness ran these; measured sizes and
exit codes are authoritative):
{worklog}

Actual outputs collected from the turn's environment:
{evidence}

Candidate final reply:
{reply}

Review the task, the plan, the work log and the actual work. Inspect the
deliverables with the tools provided and run checks with the statically
allowed commands. Answer with the review JSON only:

{report_schema}"""

#: The closing review's extra line: the budget is spent, so gaps are a
#: rejection, not a request for a repair round.
_REVIEW_CLOSING = (
    "\n\nThe turn's budget is spent; any gap that remains rejects this close."
)

#: The last review call carries no tools; it must answer instead of asking for
#: another inspection.
_REVIEW_LAST = "\n\nNo more tool calls are available; answer the JSON verdict now."

#: Path-like argument names a write call may carry; the work log follows these
#: to the files the turn wrote.
_PATH_KEYS = ("path", "file", "file_path", "filename", "target")

#: The finish-gate correction a gaps verdict produces when the state machine
#: returns to planning: the reviewer's gaps plus the demand for a new plan.
_GAPS_CORRECTION = """\
The review found gaps in the execution:
{gaps}

Return a revised YAML plan that covers every gap."""

#: The same correction when ``plan: false``: there is no plan phase, so the
#: corrective text asks for the work itself, not a new plan.
_GAPS_CORRECTION_DIRECT = """\
The review found gaps in the execution:
{gaps}

Address them now, then give the final result."""

#: The review report's exact top-level keys.
_REPORT_KEYS = frozenset({"verdict", "requirements", "steps", "artifacts", "checks", "gaps"})


# -- the plan model -----------------------------------------------------------


@dataclass(frozen=True)
class _Requirement:
    """One task requirement the plan promises to satisfy."""

    id: str
    text: str


@dataclass(frozen=True)
class _Step:
    """One ordered step: what to do, what it reads/writes, and its check."""

    id: str
    action: str
    depends_on: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    deliverable: str | None = None
    check: str | None = None


@dataclass(frozen=True)
class _Acceptance:
    """One acceptance gate: a command, an artifact and its byte limit, or both."""

    id: str
    check: str | None = None
    artifact: str | None = None
    max_bytes: int | None = None


@dataclass(frozen=True)
class _Plan:
    """The structured plan: goal, requirements, ordered steps, acceptance."""

    goal: str
    requirements: tuple[_Requirement, ...] = ()
    steps: tuple[_Step, ...] = ()
    acceptance: tuple[_Acceptance, ...] = ()

    def as_yaml(self) -> str:
        """The canonical YAML: empty lists and ``None`` fields are omitted."""
        data: dict[str, Any] = {"goal": self.goal}
        if self.requirements:
            data["requirements"] = [
                {"id": requirement.id, "text": requirement.text}
                for requirement in self.requirements
            ]
        data["steps"] = [self._step_yaml(step) for step in self.steps]
        if self.acceptance:
            data["acceptance"] = [
                self._acceptance_yaml(acceptance) for acceptance in self.acceptance
            ]
        return str(dumps(data))

    @staticmethod
    def _step_yaml(step: _Step) -> dict[str, Any]:
        data: dict[str, Any] = {"id": step.id, "action": step.action}
        if step.depends_on:
            data["depends_on"] = list(step.depends_on)
        if step.files:
            data["files"] = list(step.files)
        if step.deliverable is not None:
            data["deliverable"] = step.deliverable
        if step.check is not None:
            data["check"] = step.check
        return data

    @staticmethod
    def _acceptance_yaml(acceptance: _Acceptance) -> dict[str, Any]:
        data: dict[str, Any] = {"id": acceptance.id}
        if acceptance.check is not None:
            data["check"] = acceptance.check
        if acceptance.artifact is not None:
            data["artifact"] = acceptance.artifact
        if acceptance.max_bytes is not None:
            data["max_bytes"] = acceptance.max_bytes
        return data

    @property
    def step_ids(self) -> tuple[str, ...]:
        """The step ids, in execution order."""
        return tuple(step.id for step in self.steps)

    @property
    def artifact_paths(self) -> tuple[str, ...]:
        """Every path the plan names: deliverables, step files, artifacts."""
        paths: list[str] = []
        for step in self.steps:
            if step.deliverable is not None and step.deliverable not in paths:
                paths.append(step.deliverable)
            for path in step.files:
                if path not in paths:
                    paths.append(path)
        for acceptance in self.acceptance:
            if (
                acceptance.artifact is not None
                and acceptance.artifact not in paths
            ):
                paths.append(acceptance.artifact)
        return tuple(paths)

    def step_for_path(self, path: str) -> str | None:
        """The step that owns ``path``: its deliverable or one of its files."""
        for step in self.steps:
            if path == step.deliverable or path in step.files:
                return step.id
        return None


@dataclass
class _State:
    """One session's phase, plan and budgets. Process-lifetime; restart replans.

    ``approved`` marks a manual ``/execute`` and ``forced_plan`` an explicit
    ``/plan`` under ``plan: false``; both pins survive exactly the next human
    turn's marker-change reset and are consumed there.
    """

    phase: Literal["plan", "pending", "execute"]
    marker: int = 0
    plan: _Plan | None = None
    plan_text: str = ""
    plan_path: Path | None = None
    review_used: int = 0
    gaps: str = ""
    approved: bool = False
    forced_plan: bool = False


@dataclass(frozen=True)
class _Artifact:
    """One measured file: measured by the harness, never taken from the model.

    ``exists`` is ``None`` when no read tool or allowed command could measure
    the path; such an artifact is not required in the report and forces no
    verdict.
    """

    path: str
    operation: str
    step: str | None
    exists: bool | None
    size: int | None
    head: str


@dataclass(frozen=True)
class _Check:
    """One required check and the harness's measurement of it."""

    id: str
    source: str
    command: str | None
    ran: bool
    exit: int | None
    output_head: str
    status: str


@dataclass(frozen=True)
class _WorkLog:
    """What the turn actually produced, measured by the harness."""

    artifacts: tuple[_Artifact, ...] = ()
    checks: tuple[_Check, ...] = ()
    turn_commands: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _RequirementReport:
    id: str
    status: str
    evidence: str


@dataclass(frozen=True)
class _StepReport:
    id: str
    status: str
    evidence: str


@dataclass(frozen=True)
class _ArtifactReport:
    path: str
    exists: bool
    size: int | None
    limit: int | None
    status: str


@dataclass(frozen=True)
class _CheckReport:
    id: str
    command: str | None
    ran: bool
    exit: int | None
    status: str
    output_head: str


@dataclass(frozen=True)
class _Gap:
    id: str
    source: str
    problem: str
    fix: str


@dataclass(frozen=True)
class _Report:
    verdict: str
    requirements: tuple[_RequirementReport, ...]
    steps: tuple[_StepReport, ...]
    artifacts: tuple[_ArtifactReport, ...]
    checks: tuple[_CheckReport, ...]
    gaps: tuple[_Gap, ...]


# -- plan parsing -------------------------------------------------------------

_YAML_FENCE = re.compile(r"```yaml\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _fenced_yaml(text: str) -> str | None:
    """The first ```yaml fenced block, or ``None``. Prose around it is fine."""
    match = _YAML_FENCE.search(text)
    return match.group(1) if match is not None else None


def _check_keys(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    """Refuse any key outside ``allowed``; the message names each one."""
    unknown = sorted(str(key) for key in data if key not in allowed)
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")


def _plan_text(value: Any, where: str) -> str:
    """A non-empty string, or a ``ValueError`` naming the field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _optional_text(value: Any, where: str) -> str | None:
    """``None``, or a non-empty string."""
    if value is None:
        return None
    return _plan_text(value, where)


def _plan_id(value: Any, where: str) -> str:
    """An id as text: a non-empty string or an integer rendered as text."""
    if isinstance(value, bool):
        raise ValueError(f"{where} must be a non-empty string or an integer")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"{where} must be a non-empty string or an integer")


def _id_list(value: Any, where: str) -> tuple[str, ...]:
    """A list of ids normalized to text, deduplicated and in written order."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list")
    ids: list[str] = []
    for index, item in enumerate(value, 1):
        item_id = _plan_id(item, f"{where}[{index}]")
        if item_id not in ids:
            ids.append(item_id)
    return tuple(ids)


def _path_list(value: Any, where: str) -> tuple[str, ...]:
    """A list of non-empty path strings."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list")
    paths: list[str] = []
    for index, item in enumerate(value, 1):
        paths.append(_plan_text(item, f"{where}[{index}]"))
    return tuple(paths)


def _parse_requirements(value: Any) -> tuple[_Requirement, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("requirements must be a list")
    seen: set[str] = set()
    requirements: list[_Requirement] = []
    for index, item in enumerate(value, 1):
        where = f"requirements[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be a mapping")
        _check_keys(item, {"id", "text"}, where)
        requirement_id = _plan_id(item.get("id"), f"{where}.id")
        if requirement_id in seen:
            raise ValueError(f"duplicate requirement id {requirement_id!r}")
        seen.add(requirement_id)
        requirements.append(
            _Requirement(
                id=requirement_id,
                text=_plan_text(item.get("text"), f"{where}.text"),
            )
        )
    return tuple(requirements)


def _parse_steps(value: Any) -> tuple[_Step, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("steps must be a non-empty list")
    seen: set[str] = set()
    steps: list[_Step] = []
    for index, item in enumerate(value, 1):
        where = f"steps[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be a mapping")
        _check_keys(
            item,
            {"id", "action", "depends_on", "files", "deliverable", "check"},
            where,
        )
        step_id = _plan_id(item.get("id"), f"{where}.id")
        if step_id in seen:
            raise ValueError(f"duplicate step id {step_id!r}")
        depends_on = _id_list(item.get("depends_on"), f"{where}.depends_on")
        for dependency in depends_on:
            if dependency not in seen:
                raise ValueError(
                    f"{where}.depends_on refers to {dependency!r}, "
                    "which is not an earlier step"
                )
        seen.add(step_id)
        steps.append(
            _Step(
                id=step_id,
                action=_plan_text(item.get("action"), f"{where}.action"),
                depends_on=depends_on,
                files=_path_list(item.get("files"), f"{where}.files"),
                deliverable=_optional_text(
                    item.get("deliverable"), f"{where}.deliverable"
                ),
                check=_optional_text(item.get("check"), f"{where}.check"),
            )
        )
    return tuple(steps)


def _parse_acceptance(value: Any) -> tuple[_Acceptance, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("acceptance must be a list")
    seen: set[str] = set()
    gates: list[_Acceptance] = []
    for index, item in enumerate(value, 1):
        where = f"acceptance[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be a mapping")
        _check_keys(item, {"id", "check", "artifact", "max_bytes"}, where)
        gate_id = _plan_id(item.get("id"), f"{where}.id")
        if gate_id in seen:
            raise ValueError(f"duplicate acceptance id {gate_id!r}")
        seen.add(gate_id)
        check = _optional_text(item.get("check"), f"{where}.check")
        artifact = _optional_text(item.get("artifact"), f"{where}.artifact")
        max_bytes = item.get("max_bytes")
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 1
        ):
            raise ValueError(f"{where}.max_bytes must be a positive integer")
        if check is None and artifact is None and max_bytes is None:
            raise ValueError(
                f"{where} needs at least one of check, artifact, max_bytes"
            )
        if max_bytes is not None and artifact is None:
            raise ValueError(f"{where}.max_bytes needs an artifact")
        gates.append(
            _Acceptance(
                id=gate_id, check=check, artifact=artifact, max_bytes=max_bytes
            )
        )
    return tuple(gates)


def _parse_plan(text: str, max_chars: int) -> _Plan:
    """Parse and validate one plan reply; ``ValueError`` is user-facing.

    The reply may carry prose around the first ```yaml fence. Every rule is
    deterministic: unknown keys, a missing goal or steps, duplicate ids,
    forward or cyclic dependencies, and an oversized reply are refused.
    """
    if len(text) > max_chars:
        raise ValueError(
            f"the plan is too long (over {max_chars} characters)"
        )
    block = _fenced_yaml(text)
    if block is None:
        raise ValueError("return the plan as one ```yaml fenced block")
    try:
        data = loads(block)
    except YAMLTextError as exc:
        raise ValueError(f"the plan is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("the plan must be a mapping")
    _check_keys(data, {"goal", "requirements", "steps", "acceptance"}, "the plan")
    steps = _parse_steps(data.get("steps"))
    acceptance = _parse_acceptance(data.get("acceptance"))
    # Step and acceptance ids share the check-id namespace; a duplicate would
    # let one point's result mask the other's.
    step_ids = {step.id for step in steps}
    for gate in acceptance:
        if gate.id in step_ids:
            raise ValueError(
                f"acceptance id {gate.id!r} duplicates a step id; "
                "step and acceptance ids must be distinct"
            )
    return _Plan(
        goal=_plan_text(data.get("goal"), "goal"),
        requirements=_parse_requirements(data.get("requirements")),
        steps=steps,
        acceptance=acceptance,
    )


# -- report parsing and rendering --------------------------------------------


def _fill(template: str, **values: str) -> str:
    """Substitute the template's placeholders in one pass.

    A single pass matters: model-authored text inserted for ``{plan}`` or
    ``{reply}`` may itself contain a later placeholder, and a chained
    ``str.replace`` would rewrite it.
    """
    return re.sub(
        r"\{(plan|plan_path|reply|gaps|evidence|worklog|problem)\}",
        lambda match: values.get(match.group(1), match.group(0)),
        template,
    )


def _json_object(text: str) -> str:
    """The first balanced JSON object in ``text``, fences and prose tolerated.

    Review replies commonly arrive wrapped in a code fence or a sentence; the
    same balanced-object scan the auto-review plugin uses keeps a usable
    report from being thrown away as a parse failure.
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


def _reader_arguments(reader: Tool, path: str) -> dict[str, Any]:
    """The arguments the harness passes a reader for one path.

    A reader whose schema declares ``force`` -- the shipped ``read_file``
    does -- is asked for the full text: a repeat read of an unchanged file
    the turn already read answers with a digest stub instead. A reader
    without ``force`` in its schema is called with ``path`` alone.
    """
    properties = reader.parameters.get("properties")
    if isinstance(properties, Mapping) and "force" in properties:
        return {"path": path, "force": True}
    return {"path": path}


def _report_entry(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping")
    return value


def _report_str(entry: Mapping[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string")
    return value


def _report_text(entry: Mapping[str, Any], key: str, where: str) -> str:
    value = entry.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{where}.{key} must be a string")
    return value


def _report_opt_str(
    entry: Mapping[str, Any], key: str, where: str
) -> str | None:
    value = entry.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{where}.{key} must be a string or null")
    return value


def _report_bool(entry: Mapping[str, Any], key: str, where: str) -> bool:
    value = entry.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{where}.{key} must be true or false")
    return value


def _report_opt_int(
    entry: Mapping[str, Any], key: str, where: str, *, minimum: int | None = None
) -> int | None:
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}.{key} must be an integer or null")
    if minimum is not None and value < minimum:
        raise ValueError(f"{where}.{key} must be at least {minimum}")
    return value


def _report_enum(
    entry: Mapping[str, Any], key: str, where: str, allowed: frozenset[str]
) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(
            f"{where}.{key} must be one of {', '.join(sorted(allowed))}"
        )
    return value


def _parse_requirement_reports(value: Any) -> list[_RequirementReport]:
    if not isinstance(value, list):
        raise ValueError("the review report's requirements must be a list")
    reports: list[_RequirementReport] = []
    seen: set[str] = set()
    for index, item in enumerate(value, 1):
        where = f"requirements[{index}]"
        entry = _report_entry(item, where)
        requirement_id = _report_str(entry, "id", where)
        if requirement_id in seen:
            raise ValueError(f"duplicate requirement id {requirement_id!r}")
        seen.add(requirement_id)
        reports.append(
            _RequirementReport(
                id=requirement_id,
                status=_report_enum(
                    entry,
                    "status",
                    where,
                    frozenset({"met", "missing", "unknown"}),
                ),
                evidence=_report_text(entry, "evidence", where),
            )
        )
    return reports


def _parse_step_reports(value: Any) -> list[_StepReport]:
    if not isinstance(value, list):
        raise ValueError("the review report's steps must be a list")
    reports: list[_StepReport] = []
    seen: set[str] = set()
    for index, item in enumerate(value, 1):
        where = f"steps[{index}]"
        entry = _report_entry(item, where)
        step_id = _report_str(entry, "id", where)
        if step_id in seen:
            raise ValueError(f"duplicate step id {step_id!r}")
        seen.add(step_id)
        reports.append(
            _StepReport(
                id=step_id,
                status=_report_enum(
                    entry,
                    "status",
                    where,
                    frozenset({"done", "partial", "missing", "blocked"}),
                ),
                evidence=_report_text(entry, "evidence", where),
            )
        )
    return reports


def _parse_artifact_reports(value: Any) -> list[_ArtifactReport]:
    if not isinstance(value, list):
        raise ValueError("the review report's artifacts must be a list")
    reports: list[_ArtifactReport] = []
    seen: set[str] = set()
    for index, item in enumerate(value, 1):
        where = f"artifacts[{index}]"
        entry = _report_entry(item, where)
        path = _report_str(entry, "path", where)
        if path in seen:
            raise ValueError(f"duplicate artifact path {path!r}")
        seen.add(path)
        reports.append(
            _ArtifactReport(
                path=path,
                exists=_report_bool(entry, "exists", where),
                size=_report_opt_int(entry, "size", where, minimum=0),
                limit=_report_opt_int(entry, "limit", where, minimum=1),
                status=_report_enum(
                    entry,
                    "status",
                    where,
                    frozenset({"pass", "fail", "unknown"}),
                ),
            )
        )
    return reports


def _parse_check_reports(value: Any) -> list[_CheckReport]:
    if not isinstance(value, list):
        raise ValueError("the review report's checks must be a list")
    reports: list[_CheckReport] = []
    seen: set[str] = set()
    for index, item in enumerate(value, 1):
        where = f"checks[{index}]"
        entry = _report_entry(item, where)
        check_id = _report_str(entry, "id", where)
        if check_id in seen:
            raise ValueError(f"duplicate check id {check_id!r}")
        seen.add(check_id)
        reports.append(
            _CheckReport(
                id=check_id,
                command=_report_opt_str(entry, "command", where),
                ran=_report_bool(entry, "ran", where),
                exit=_report_opt_int(entry, "exit", where),
                status=_report_enum(
                    entry,
                    "status",
                    where,
                    frozenset({"pass", "fail", "unknown"}),
                ),
                output_head=_report_text(entry, "output_head", where),
            )
        )
    return reports


def _parse_gaps(value: Any) -> list[_Gap]:
    if not isinstance(value, list):
        raise ValueError("the review report's gaps must be a list")
    gaps: list[_Gap] = []
    seen: set[str] = set()
    for index, item in enumerate(value, 1):
        where = f"gaps[{index}]"
        entry = _report_entry(item, where)
        gap_id = _report_str(entry, "id", where)
        if gap_id in seen:
            raise ValueError(f"duplicate gap id {gap_id!r}")
        seen.add(gap_id)
        gaps.append(
            _Gap(
                id=gap_id,
                source=_report_str(entry, "source", where),
                problem=_report_str(entry, "problem", where),
                fix=_report_str(entry, "fix", where),
            )
        )
    return gaps


def _next_gap_id(gaps: Sequence[_Gap]) -> str:
    used = {gap.id for gap in gaps}
    number = len(gaps) + 1
    while f"G{number}" in used:
        number += 1
    return f"G{number}"


def _add_gap(
    gaps: list[_Gap], source: str, problem: str, fix: str
) -> None:
    """Append one synthesized gap unless the reviewer already named it."""
    if any(gap.source == source and gap.problem == problem for gap in gaps):
        return
    gaps.append(_Gap(id=_next_gap_id(gaps), source=source, problem=problem, fix=fix))


def _acceptance_limits(plan: _Plan | None) -> dict[str, int]:
    """The effective byte limit per artifact: the strictest gate wins.

    Acceptance entries may name the same artifact more than once; the minimum
    ``max_bytes`` applies regardless of entry order, so a looser gate never
    overrides a stricter one and every consumer reads the same limit.
    """
    if plan is None:
        return {}
    limits: dict[str, int] = {}
    for acceptance in plan.acceptance:
        if acceptance.artifact is None or acceptance.max_bytes is None:
            continue
        current = limits.get(acceptance.artifact)
        if current is None or acceptance.max_bytes < current:
            limits[acceptance.artifact] = acceptance.max_bytes
    return limits


def _measured_status(artifact: _Artifact, limit: int | None) -> str:
    if artifact.exists is not True:
        return "fail"
    size = artifact.size
    if limit is not None and size is None:
        return "unknown"
    if limit is not None and size is not None and size > limit:
        return "fail"
    return "pass"


def _stat_path(path: str) -> tuple[bool | None, int | None]:
    """Existence and byte size from Python's ``stat``, never a shell.

    Only a regular file counts as present; a directory or another special
    path is reported missing, since it cannot be a measured artifact. A
    missing path is ``(False, None)``. Any other failure -- an unreadable
    path or one this platform refuses to stat -- leaves both unknown, so the
    work log never claims a file is missing merely because it could not look.
    """
    try:
        info = Path(path).stat()
    except (FileNotFoundError, NotADirectoryError):
        return False, None
    except (OSError, ValueError):
        return None, None
    if not stat.S_ISREG(info.st_mode):
        return False, None
    return True, info.st_size


def _anchored(path: str, base: Path) -> str:
    """One artifact path resolved against the session's working tree, so a
    relative path is measured where the checks run, never on the process
    cwd; an absolute path is returned as it is."""
    target = Path(path)
    return str(target if target.is_absolute() else base / target)


def _check_exit(raw: str) -> tuple[int | None, str]:
    """A command result's header exit code and the output left without it.

    The header grammar lives in ``command_result.parse_exit_header``: only the
    header before the first ``stdout:``/``stderr:`` section sets the status,
    and an ``exit 0`` printed by the command itself never does.
    """
    return parse_exit_header(raw)

def _synthesize_plan_coverage(
    plan: _Plan,
    requirements: list[_RequirementReport],
    steps: list[_StepReport],
    gaps: list[_Gap],
) -> None:
    """Require one report entry per plan requirement and step.

    An entry naming an id the plan does not have is a broken report
    (``ValueError``). A plan requirement or step the report omitted is
    synthesized as ``missing``; a missing step also adds its gap here, while
    the caller turns a missing requirement into a gap.
    """
    plan_steps = set(plan.step_ids)
    reported_steps = {step.id for step in steps}
    unknown_steps = reported_steps - plan_steps
    if unknown_steps:
        raise ValueError(
            "the review report names steps that are not in the plan: "
            + ", ".join(sorted(unknown_steps))
        )
    for step_id in plan.step_ids:
        if step_id in reported_steps:
            continue
        steps.append(
            _StepReport(
                id=step_id,
                status="missing",
                evidence="the review did not report this step",
            )
        )
        _add_gap(
            gaps,
            step_id,
            f"step {step_id} is missing",
            "complete the step or record the blocker",
        )
    plan_requirements = {requirement.id for requirement in plan.requirements}
    reported_requirements = {requirement.id for requirement in requirements}
    unknown_requirements = reported_requirements - plan_requirements
    if unknown_requirements:
        raise ValueError(
            "the review report names requirements that are not in the plan: "
            + ", ".join(sorted(unknown_requirements))
        )
    for requirement_id in (requirement.id for requirement in plan.requirements):
        if requirement_id in reported_requirements:
            continue
        requirements.append(
            _RequirementReport(
                id=requirement_id,
                status="missing",
                evidence="the review did not report this requirement",
            )
        )


def _parse_report(
    text: str, plan: _Plan | None, worklog: _WorkLog
) -> _Report:
    """Parse the review report and cross-check it against the work log.

    Structural violations raise ``ValueError`` (the caller's fail-open path).
    Missing artifact and check entries are synthesized from the measured
    values with a gap; measured sizes and exits overwrite the report's. A
    required measured failure forces the point to fail and the verdict to
    ``gaps``, so a pass the harness can contradict never passes.
    """
    data = json.loads(_json_object(text))
    if not isinstance(data, dict):
        raise ValueError("the review reply is not a JSON object")
    missing = _REPORT_KEYS - set(data)
    unknown = {str(key) for key in data} - _REPORT_KEYS
    if missing or unknown:
        detail = ", ".join(sorted(missing | unknown))
        raise ValueError(f"the review report needs exactly its six keys: {detail}")
    verdict = data.get("verdict")
    if verdict not in ("pass", "gaps"):
        raise ValueError(f"the review verdict is not pass or gaps: {verdict!r}")
    requirements = _parse_requirement_reports(data.get("requirements"))
    steps = _parse_step_reports(data.get("steps"))
    artifacts = _parse_artifact_reports(data.get("artifacts"))
    checks = _parse_check_reports(data.get("checks"))
    gaps = _parse_gaps(data.get("gaps"))

    if plan is not None:
        _synthesize_plan_coverage(plan, requirements, steps, gaps)

    gaps = _cross_check(artifacts, checks, steps, gaps, plan, worklog)
    for requirement in requirements:
        if requirement.status == "missing":
            _add_gap(
                gaps,
                requirement.id,
                f"requirement {requirement.id} is missing",
                "satisfy the requirement",
            )
    verdict = _final_verdict(verdict, artifacts, checks, steps, gaps, worklog)
    return _Report(
        verdict=verdict,
        requirements=tuple(requirements),
        steps=tuple(steps),
        artifacts=tuple(artifacts),
        checks=tuple(checks),
        gaps=tuple(gaps),
    )


def _cross_check(
    artifacts: list[_ArtifactReport],
    checks: list[_CheckReport],
    steps: list[_StepReport],
    gaps: list[_Gap],
    plan: _Plan | None,
    worklog: _WorkLog,
) -> list[_Gap]:
    """Overwrite the report with measured values and force measured failures."""
    limits = _acceptance_limits(plan)
    artifact_index = {artifact.path: index for index, artifact in enumerate(artifacts)}
    for measured in worklog.artifacts:
        if measured.exists is None:
            continue
        index = artifact_index.get(measured.path)
        reported_limit = artifacts[index].limit if index is not None else None
        limit = limits.get(measured.path, reported_limit)
        measured_status = _measured_status(measured, limit)
        status = (
            artifacts[index].status
            if index is not None
            else measured_status
        )
        if measured_status in ("fail", "unknown"):
            status = measured_status
        entry = _ArtifactReport(
            path=measured.path,
            exists=measured.exists,
            size=measured.size,
            limit=limit,
            status=status,
        )
        if index is None:
            artifacts.append(entry)
            artifact_index[measured.path] = len(artifacts) - 1
            _add_gap(
                gaps,
                measured.path,
                f"the review did not report {measured.path}",
                "inspect the artifact and report it",
            )
        else:
            artifacts[index] = entry
        if status == "fail":
            _add_gap(
                gaps,
                measured.path,
                f"artifact {measured.path} is missing or over its limit",
                "produce the artifact within the limit",
            )
        elif status == "unknown":
            _add_gap(
                gaps,
                measured.path,
                f"artifact {measured.path} could not be measured against its limit",
                "measure the artifact and confirm it is within the limit",
            )

    check_index = {check.id: index for index, check in enumerate(checks)}
    for measured in worklog.checks:
        index = check_index.get(measured.id)
        reported = checks[index] if index is not None else None
        status = reported.status if reported is not None else measured.status
        if not measured.ran:
            status = "unknown"
        elif measured.exit is not None and measured.exit != 0:
            status = "fail"
        if measured.command is None:
            status = measured.status
        entry = _CheckReport(
            id=measured.id,
            command=measured.command,
            ran=measured.ran,
            exit=measured.exit,
            status=status,
            output_head=measured.output_head,
        )
        if index is None:
            checks.append(entry)
            check_index[measured.id] = len(checks) - 1
            _add_gap(
                gaps,
                measured.id,
                f"the review did not report check {measured.id}",
                "report the check and its result",
            )
        else:
            checks[index] = entry
        if status in ("fail", "unknown"):
            _add_gap(
                gaps,
                measured.id,
                f"check {measured.id} did not pass",
                "make the check pass or record the blocker",
            )

    for check in checks:
        if check.status == "fail":
            _add_gap(
                gaps,
                check.id,
                f"check {check.id} failed",
                "fix the failing check",
            )

    step_index = {step.id: index for index, step in enumerate(steps)}
    for step in steps:
        if step.status != "done":
            _add_gap(
                gaps,
                step.id,
                f"step {step.id} is {step.status}",
                "complete the step or record the blocker",
            )
    if plan is not None:
        for artifact in artifacts:
            if artifact.status != "fail":
                continue
            owner = plan.step_for_path(artifact.path)
            if owner is None:
                continue
            index = step_index.get(owner)
            if index is None:
                continue
            if steps[index].status == "done":
                steps[index] = _StepReport(
                    id=owner, status="missing", evidence=steps[index].evidence
                )
            _add_gap(
                gaps,
                owner,
                f"the deliverable {artifact.path} failed review",
                "fix the deliverable",
            )
    return gaps


def _measured_report(plan: _Plan | None, worklog: _WorkLog) -> _Report | None:
    """The harness's own report when the reviewer's reply does not parse.

    Only measurements can force a rejection here: every plan requirement and
    step starts satisfied, then ``_cross_check`` overlays the measured
    artifacts and checks. ``None`` means the measurements raised no gap, so
    the unparsable reply keeps its fail-open path.
    """
    gaps: list[_Gap] = []
    artifacts: list[_ArtifactReport] = []
    checks: list[_CheckReport] = []
    requirements = [
        _RequirementReport(
            id=requirement.id,
            status="met",
            evidence="(not reviewed: the report did not parse)",
        )
        for requirement in (plan.requirements if plan is not None else ())
    ]
    steps = [
        _StepReport(
            id=step.id,
            status="done",
            evidence="(not reviewed: the report did not parse)",
        )
        for step in (plan.steps if plan is not None else ())
    ]
    _cross_check(artifacts, checks, steps, gaps, plan, worklog)
    if _final_verdict("pass", artifacts, checks, steps, gaps, worklog) == "pass":
        return None
    return _Report(
        verdict="gaps",
        requirements=tuple(requirements),
        steps=tuple(steps),
        artifacts=tuple(artifacts),
        checks=tuple(checks),
        gaps=tuple(gaps),
    )


def _final_verdict(    verdict: str,
    artifacts: Sequence[_ArtifactReport],
    checks: Sequence[_CheckReport],
    steps: Sequence[_StepReport],
    gaps: Sequence[_Gap],
    worklog: _WorkLog,
) -> str:
    """The deterministic verdict: a pass must survive the measured points."""
    required = {check.id for check in worklog.checks}
    passes = (
        not gaps
        and all(artifact.status == "pass" for artifact in artifacts)
        and all(check.status != "fail" for check in checks)
        and all(
            check.status != "unknown"
            for check in checks
            if check.id in required
        )
        and all(step.status == "done" for step in steps)
    )
    if verdict == "pass" and not passes:
        verdict = "gaps"
    if verdict == "gaps" and not gaps:
        raise ValueError("a gaps verdict needs at least one gap")
    return verdict


def _render_gaps(gaps: Sequence[_Gap]) -> str:
    """The correction body: one ``[source] problem -> fix`` line per gap."""
    return "\n".join(
        f"- [{gap.source}] {gap.problem} -> {gap.fix}" for gap in gaps
    )


def _render_worklog(worklog: _WorkLog) -> str:
    """The measured work log as concise prompt text."""
    lines: list[str] = []
    if worklog.artifacts:
        lines.append("Artifacts measured by the harness:")
        for artifact in worklog.artifacts:
            if artifact.exists is None:
                measured = "unmeasured"
            elif artifact.exists:
                measured = (
                    f"{artifact.size} bytes"
                    if artifact.size is not None
                    else "exists"
                )
            else:
                measured = "missing"
            step = f", step {artifact.step}" if artifact.step else ""
            lines.append(
                f"- {artifact.path} ({artifact.operation}{step}): {measured}"
            )
            if artifact.head:
                lines.append(f"  head: {artifact.head}")
    else:
        lines.append("Artifacts measured by the harness: none")
    if worklog.checks:
        lines.append("Checks run by the harness:")
        for check in worklog.checks:
            command = (
                check.command
                if check.command is not None
                else "artifact measurement"
            )
            exit_text = (
                f"exit {check.exit}" if check.exit is not None else "exit unknown"
            )
            lines.append(
                f"- {check.id} ({check.source}) {command}: "
                f"ran={check.ran}, {exit_text}, {check.status}"
            )
            if check.output_head:
                lines.append(f"  output: {check.output_head}")
    else:
        lines.append("Checks run by the harness: none")
    if worklog.turn_commands:
        lines.append("Commands the model ran (exit unknown):")
        for command, output in worklog.turn_commands:
            lines.append(f"- {command}")
            if output:
                lines.append(f"  output: {output}")
    return "\n".join(lines)


# -- configuration and commands ----------------------------------------------


class PlanConfig(Section, frozen=True):
    """The ``plan-loop`` section: the plan-executor-review scenario.

    ``enabled`` (default false) registers the scenario's hooks; the plugin is
    assembled with the agent profile but inert until a deployment asks for it.
    ``approval`` chooses how a captured plan moves on: ``"auto"`` continues the
    same turn into execution through the finish gate, ``"manual"`` ends the
    turn at the plan and waits for ``/execute``.

    ``plan`` (default true) runs the structured plan phase; false starts every
    session in execution and disables replanning. ``review`` (default true)
    runs the review model call before an execution reply commits;
    ``review_rounds`` (default 2, at least 1) bounds the review iterations: a
    gaps verdict returns to ``plan`` while the budget remains and commits with
    the gaps recorded once it is spent. ``plan_dir`` is the plan file
    directory, relative to the turn's working directory. ``plan_max_chars``
    (default 16000, at least 1) refuses an oversized plan reply before it is
    parsed.

    ``review_tools`` (default true) lets the reviewer inspect the actual
    deliverables with the turn's read-only tools and run shell commands the
    loop's static allow rules approve; the harness also measures the plan's
    and the turn's artifacts into a work log before the review. False restores
    the single tool-less call. ``review_tool_rounds`` (default 4, at least 1)
    is the reviewer's total model-call budget -- the last call is tool-less and
    must answer; ``review_tool_calls`` (default 8, at least 1) bounds the tool
    attempts it may process; ``review_tool_chars`` (default 4000, at least 0)
    clips one result fed back, and ``0`` disables the clip. The reviewer never
    prompts a human and never starts a background job.

    ``instructions`` is deployment text appended to every phase note; the
    phase prompts themselves are the plugin's content, not configuration.
    ``review_retries`` and ``review_base_seconds`` configure the hidden review
    call's rate-limit policy; its generation parameters are the turn's own, so
    a provider-specific cap key is never invented here.

    The finish gate's budget must cover the phases: ``agent-loop``
    ``finish_retries`` needs ``2 + 2*review_rounds`` with auto approval and
    ``1 + 2*review_rounds`` with manual approval when review is on (each
    iteration spends a review plus the replan capture that follows it),
    ``2``/``1`` when review is off, or ``review_rounds`` when ``plan`` is off.
    Setup refuses the assembly when the selected loop cannot report a
    sufficient budget. ``strict_final_answer`` should stay off while ``plan``
    is on: a multi-line YAML plan is not a wrapped final answer, and setup
    refuses that combination too.
    """

    enabled: bool = False
    approval: Literal["auto", "manual"] = "auto"
    plan: bool = True
    review: bool = True
    review_rounds: Annotated[int, msgspec.Meta(ge=1)] = 2
    review_tools: bool = True
    review_tool_rounds: Annotated[int, msgspec.Meta(ge=1)] = 4
    review_tool_calls: Annotated[int, msgspec.Meta(ge=1)] = 8
    review_tool_chars: Annotated[int, msgspec.Meta(ge=0)] = 4000
    plan_dir: str = ".agents/plans"
    plan_max_chars: Annotated[int, msgspec.Meta(ge=1)] = 16000
    instructions: str = ""
    review_retries: Annotated[int, msgspec.Meta(ge=0)] = 1
    review_base_seconds: Annotated[float, msgspec.Meta(ge=0)] = 1.0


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
        # first turn. ``sessions.loaded`` covers ``/sessions <id>``, which
        # loads a stored conversation instead of beginning a new one.
        ctx.subscribe(
            self._on_session,
            kinds=("sessions.begun", "sessions.loaded"),
            name="plan-loop",
        )
        self._check_policy(ctx)

    def _check_policy(self, ctx: Context) -> None:
        """Refuse an assembly whose loop cannot fund the phases.

        The plan capture spends one finish-gate unit, each review iteration
        spends one more, and a replan capture after gaps spends another; the
        shipped loop's budget defaults to one, so a deployment that turns the
        scenario on without raising it would silently lose the review or the
        replanning. The check is the loud alternative. A multi-line plan also
        cannot coexist with ``strict_final_answer``.
        """
        simple = ctx.try_select(Loop, "simple")
        finish = getattr(simple, "finish_retries", None) if simple is not None else None
        strict = (
            bool(getattr(simple, "strict_final_answer", False))
            if simple is not None
            else False
        )
        required = 0
        if self._cfg.plan:
            required += 2 if self._cfg.approval == "auto" else 1
            if self._cfg.review:
                required += 2 * self._cfg.review_rounds
        elif self._cfg.review:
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

    def _plan_note(self, *, pending: bool) -> str:
        """The plan note with the schema and the character budget filled in."""
        template = _PLAN_PENDING_NOTE if pending else _PLAN_NOTE
        return template.replace("{plan_schema}", _PLAN_SCHEMA).replace(
            "{max_chars}", str(self._cfg.plan_max_chars)
        )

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
        parts: list[str] = []
        if state.phase == "execute":
            if not state.plan_text and not self._cfg.plan:
                return None
            path = str(state.plan_path) if state.plan_path is not None else "(none)"
            parts.append(
                _fill(
                    _EXECUTE_NOTE,
                    plan_path=path,
                    plan=state.plan_text or "(no plan recorded)",
                )
            )
        else:
            parts.append(self._plan_note(pending=state.phase == "pending"))
            if state.phase == "plan" and state.gaps:
                parts.append(f"Unresolved review gaps to cover:\n{state.gaps}")
        extra = self._cfg.instructions.strip()
        if extra:
            parts.append(extra)
        return "\n\n".join(parts)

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

        In the plan phases the first tool-less reply is a plan: it is parsed,
        the canonical YAML is written to the plan file, and auto approval
        returns the correction that executes it in the same turn. Manual
        approval returns ``None``, so the plan commits as the turn's answer and
        waits for ``/execute``. A malformed plan returns one format correction
        and the next reply is parsed afresh.

        In execution, a configured review call asks whether the plan was
        fulfilled against the measured work log. ``pass`` accepts; ``gaps``
        spends one iteration and returns to planning while the budget remains,
        so the next call writes a revised plan; once spent, the reply commits
        with the gaps recorded. ``closing`` marks the capilogue's close: a
        close in the plan or pending phase is never captured as a plan (the
        trace records ``skipped``), an execution close is reviewed whatever
        ``review_used`` spent, and its gaps are a rejection signal -- the loop
        rolls the close back and lands the marker.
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
        if self._cfg.plan:
            if state.review_used < self._cfg.review_rounds:
                state.gaps = gaps
                self._transition(state, "plan", "review_gaps", session.id)
                return _fill(_GAPS_CORRECTION, gaps=gaps)
            # The budget is spent: the reply commits with the gaps recorded in
            # the review event; the next turn resets to planning.
            return None
        return _fill(_GAPS_CORRECTION_DIRECT, gaps=gaps)

    def _capture(self, session: Session, reply: Message, state: _State) -> str | None:
        """Record the plan; return the auto-approval correction or ``None``."""
        try:
            plan = _parse_plan(reply.text, self._cfg.plan_max_chars)
        except ValueError as exc:
            message = str(exc)
            self._emit("error", {"session": session.id, "text": message[:300]})
            correction = _fill(_PLAN_FORMAT_CORRECTION, problem=message)
            return correction.replace("{plan_schema}", _PLAN_SCHEMA)
        state.plan = plan
        state.plan_text = plan.as_yaml()
        state.plan_path = self._write_plan(session, state.plan_text)
        state.gaps = ""
        state.forced_plan = False
        if self._cfg.approval == "manual":
            self._transition(
                state,
                "pending",
                "capture",
                session.id,
                plan_chars=len(state.plan_text),
            )
            return None
        self._transition(
            state,
            "execute",
            "capture",
            session.id,
            plan_chars=len(state.plan_text),
        )
        return _fill(_PLAN_TO_EXECUTE, plan=state.plan_text)

    def _write_plan(self, session: Session, plan: str) -> Path | None:
        """Write the plan file, or report and continue when the disk refuses."""
        base = Path(session.cwd) if session.cwd else Path.cwd()
        directory = base / self._cfg.plan_dir
        digest = hashlib.sha256(session.id.encode("utf-8")).hexdigest()[:8]
        safe = (re.sub(r"[^A-Za-z0-9_.-]", "_", session.id) or "session")[:60]
        path = directory / f"{safe}-{digest}.md"
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"# plan · {session.id} · {stamp}\n\n{plan}\n",
                encoding="utf-8",
                newline="\n",
            )
        except OSError as exc:
            self._emit("error", {"session": session.id, "text": str(exc)[:300]})
            return None
        return path

    def _transition(
        self,
        state: _State,
        to: Literal["plan", "pending", "execute"],
        reason: str,
        session: str | None,
        **extra: object,
    ) -> None:
        """Record one state transition and emit the phase event."""
        previous = state.phase
        state.phase = to
        detail: dict[str, object] = {
            "session": session,
            "phase": to,
            "from": previous,
            "to": to,
            "reason": reason,
        }
        detail.update(extra)
        self._emit("phase", detail)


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

    def _harness_tools(self, session: Session, spec: ModelSpec) -> tuple[Tool, ...]:
        """The tools the harness may use to measure the turn's work.

        This is the turn's effective toolset -- ``tools_exclude`` already
        applied -- filtered by the permission policy: read-only tools the
        policy allows plus tools taking a ``command`` argument. It is
        independent of ``review_tools``: the work log, the evidence pack and
        the checks always measure the actual deliverables; the setting only
        decides whether the reviewer model is handed tools.
        """
        ctx = self._ctx
        if ctx is None:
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

    def _review_tools(self, session: Session, spec: ModelSpec) -> tuple[Tool, ...]:
        """The tools the reviewer may call: the harness tools, unless disabled.

        ``review_tools: false`` answers ``()`` and restores the single
        tool-less review call; the harness still measures the work log.
        """
        if not self._cfg.review_tools:
            return ()
        return self._harness_tools(session, spec)

    def _reader(self, tools: Sequence[Tool]) -> Tool | None:
        """The read-only tool that supplies a path's content head.

        A tool named ``read_file`` wins; otherwise any read-only tool whose
        schema declares a ``path`` is accepted. The reader is never the size
        authority: its output may carry a digest or a clip note, and a
        reader declaring ``force`` is asked for the full text so a repeat read
        of an unchanged file is not a digest stub.
        """
        named = next((tool for tool in tools if tool.name == "read_file"), None)
        if named is not None:
            return named
        return next(
            (
                tool
                for tool in tools
                if tool.read_only
                and "path" in (tool.parameters.get("properties") or {})
            ),
            None,
        )

    def _command_tool(self, tools: Sequence[Tool]) -> Tool | None:
        """The non-read-only tool that runs one shell command, when offered."""
        return next(
            (
                tool
                for tool in tools
                if not tool.read_only
                and "command" in (tool.parameters.get("properties") or {})
            ),
            None,
        )

    def _written_paths(self, session: Session, spec: ModelSpec) -> tuple[str, ...]:
        """The files the turn wrote, newest first, deduplicated and capped.

        A write is a call to a tool that is not read-only; its arguments name
        the file under one of ``_PATH_KEYS``. The work log follows those paths,
        so the reviewer sees the final artifacts even when it never calls a
        tool itself.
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

    async def _measure(
        self, path: str, reader: Tool | None, base: Path
    ) -> tuple[bool | None, int | None, str]:
        """Measure one path: ``(exists, size, head)``; ``None`` when unmeasured.

        Existence and byte size come from Python's ``stat`` off the event
        loop, so measurement needs no shell and works on every platform; the
        reader supplies only the content head, because its text may carry a
        digest line, a clip note or a repeat-read summary. The read asks for
        the full text (``force``) when the reader's schema declares it, so a
        file the turn already read still comes back as text. A reader failure
        is not evidence of a missing file: the stat measurement stands. A path
        ``stat`` cannot decide is ``exists=None`` -- the work log never claims
        a file is missing merely because it had no way to look.
        """
        chars = self._cfg.review_tool_chars
        resolved = _anchored(path, base)
        exists, size = await anyio.to_thread.run_sync(_stat_path, resolved)
        head = ""
        if reader is not None and exists is not False:
            try:
                raw = str(await reader.run(_reader_arguments(reader, resolved)))
            except Exception:
                pass
            else:
                head = _review_clip(raw, chars)
        return exists, size, head

    async def _run_check(
        self,
        session: Session,
        check_id: str,
        source: str,
        command: str,
        command_tool: Tool | None,
    ) -> _Check:
        """Run one plan check through the command tool and capture its exit.

        The raw check is consulted against the loop's static rules before it
        runs; without a command tool or an allow rule the check is
        ``ran=False`` and ``unknown``, with the reason preserved. The command
        runs verbatim on whichever shell the tool uses, and the exit is read
        from the tool result's header ``exit <n>`` line.
        """
        if command_tool is None:
            return _Check(
                id=check_id,
                source=source,
                command=command,
                ran=False,
                exit=None,
                output_head="(no command tool is available to run the check)",
                status="unknown",
            )
        verdict_of = getattr(self._loop, "command_verdict", None)
        base = self._command_base(session)
        verdict = verdict_of(command, cwd=base) if verdict_of is not None else None
        if verdict is None or verdict[0] == "deny":
            return _Check(
                id=check_id,
                source=source,
                command=command,
                ran=False,
                exit=None,
                output_head="(the static rules do not allow the check)",
                status="unknown",
            )
        # The command runs outside the loop's tool pipeline, so no
        # ``tool.started`` lands. This event is its audit line and the
        # liveness signal a supervising driver reads while it runs.
        self._emit(
            "check_call",
            {"session": session.id, "id": check_id, "source": source},
        )
        try:
            raw = str(await command_tool.run({"command": command}))
        except Exception as exc:
            return _Check(
                id=check_id,
                source=source,
                command=command,
                ran=False,
                exit=None,
                output_head=_review_clip(f"(error: {exc})", self._cfg.review_tool_chars),
                status="unknown",
            )
        exit_code, output = _check_exit(raw)
        if exit_code is not None:
            return _Check(
                id=check_id,
                source=source,
                command=command,
                ran=True,
                exit=exit_code,
                output_head=_review_clip(output, self._cfg.review_tool_chars),
                status="pass" if exit_code == 0 else "fail",
            )
        return _Check(
            id=check_id,
            source=source,
            command=command,
            ran=True,
            exit=None,
            output_head=_review_clip(raw, self._cfg.review_tool_chars),
            status="unknown",
        )

    async def _checks(
        self,
        session: Session,
        plan: _Plan | None,
        measured: Mapping[str, _Artifact],
        command_tool: Tool | None,
    ) -> list[_Check]:
        """Every required check: step checks, acceptance commands, artifacts."""
        if plan is None:
            return []
        limits = _acceptance_limits(plan)
        checks: list[_Check] = [
            await self._run_check(session, step.id, "step", step.check, command_tool)
            for step in plan.steps
            if step.check is not None
        ]
        for acceptance in plan.acceptance:
            if acceptance.check is not None:
                checks.append(
                    await self._run_check(
                        session,
                        acceptance.id,
                        "acceptance",
                        acceptance.check,
                        command_tool,
                    )
                )
            elif acceptance.artifact is not None:
                artifact = measured.get(acceptance.artifact)
                limit = limits.get(acceptance.artifact)
                if artifact is None or artifact.exists is None:
                    status = "unknown"
                    detail = f"{acceptance.artifact} was not measured"
                elif not artifact.exists:
                    status = "fail"
                    detail = f"{acceptance.artifact} is missing or unreadable"
                elif limit is not None and artifact.size is None:
                    status = "unknown"
                    detail = (
                        f"{acceptance.artifact} could not be measured "
                        f"against its limit"
                    )
                elif (
                    limit is not None
                    and artifact.size is not None
                    and artifact.size > limit
                ):
                    status = "fail"
                    detail = f"{acceptance.artifact} is {artifact.size} bytes, limit {limit}"
                else:
                    status = "pass"
                    detail = (
                        f"{acceptance.artifact} is {artifact.size} bytes"
                        if artifact.size is not None
                        else f"{acceptance.artifact} exists"
                    )
                checks.append(
                    _Check(
                        id=acceptance.id,
                        source="acceptance",
                        command=None,
                        ran=artifact is not None and artifact.exists is not None,
                        exit=None,
                        output_head=detail,
                        status=status,
                    )
                )
        return checks

    def _turn_commands(self, session: Session) -> tuple[tuple[str, str], ...]:
        """The model's own ``run_command`` calls, paired with their results.

        These are evidence, not required checks: the model ran them and the
        exit code is unknown, so they never force a verdict.
        """
        commands: list[tuple[str, str]] = []
        for index, message in enumerate(session.messages):
            if message.role != "assistant":
                continue
            for call in message.tool_calls:
                if call.name != "run_command":
                    continue
                try:
                    arguments = json.loads(call.arguments)
                except ValueError:
                    continue
                if not isinstance(arguments, Mapping):
                    continue
                command = arguments.get("command")
                if not isinstance(command, str) or not command.strip():
                    continue
                output = ""
                for later in session.messages[index + 1 :]:
                    if later.role == "tool" and later.tool_call_id == call.id:
                        output = later.text
                        break
                commands.append(
                    (command, _review_clip(output, self._cfg.review_tool_chars))
                )
        return tuple(commands)

    def _failed_points(
        self,
        artifacts: Sequence[_Artifact],
        checks: Sequence[_Check],
        plan: _Plan | None,
    ) -> int:
        """The work log's failure count: failed/unknown checks + bad artifacts."""
        failed = sum(1 for check in checks if check.status in ("fail", "unknown"))
        limits = _acceptance_limits(plan)
        for artifact in artifacts:
            if artifact.exists is None:
                continue
            if not artifact.exists:
                failed += 1
                continue
            limit = limits.get(artifact.path)
            if (
                limit is not None
                and artifact.size is not None
                and artifact.size > limit
            ):
                failed += 1
        return failed

    async def _work_log(
        self,
        session: Session,
        spec: ModelSpec,
        state: _State,
        tools: Sequence[Tool],
    ) -> _WorkLog:
        """Measure the turn's artifacts and checks; emit the worklog event."""
        plan = state.plan
        written = self._written_paths(session, spec)
        written_set = set(written)
        paths: list[str] = list(plan.artifact_paths) if plan is not None else []
        for path in written:
            if path not in paths:
                paths.append(path)
        paths = paths[:12]
        reader = self._reader(tools)
        command_tool = self._command_tool(tools)
        base = self._command_base(session)
        artifacts: list[_Artifact] = []
        measured: dict[str, _Artifact] = {}
        for path in paths:
            exists, size, head = await self._measure(path, reader, base)
            artifact = _Artifact(
                path=path,
                operation="write" if path in written_set else "plan",
                step=plan.step_for_path(path) if plan is not None else None,
                exists=exists,
                size=size,
                head=head,
            )
            artifacts.append(artifact)
            if exists is not None:
                measured[path] = artifact
        checks = await self._checks(session, plan, measured, command_tool)
        turn_commands = self._turn_commands(session)
        self._emit(
            "worklog",
            {
                "session": session.id,
                "artifacts": len(artifacts),
                "checks": len(checks),
                "failed": self._failed_points(artifacts, checks, plan),
            },
        )
        return _WorkLog(
            artifacts=tuple(artifacts),
            checks=tuple(checks),
            turn_commands=turn_commands,
        )


    async def _evidence(
        self, session: Session, spec: ModelSpec, tools: Sequence[Tool]
    ) -> str:
        """A compact snapshot of the files the turn wrote, for the reviewer.

        The reviewer is not trusted to inspect on its own: the harness runs the
        same read-only tools first, one read per written path, and puts the
        result in the prompt. Each read asks for the full text (``force``) when
        the reader's schema declares it, so a file the turn already read comes
        back as text rather than a digest stub. Tool calls made here are
        evidence, not reviewer attempts, so they do not spend
        ``review_tool_calls``. A read failure is reported in place; the review
        continues.
        """
        paths = self._written_paths(session, spec)
        if not paths:
            return (
                "(no file path was written by the turn; inspect the work with "
                "the tools)"
            )
        reader = self._reader(tools)
        base = self._command_base(session)
        lines: list[str] = []
        for path in paths:
            resolved = _anchored(path, base)
            if reader is not None:
                try:
                    raw = str(await reader.run(_reader_arguments(reader, resolved)))
                except Exception as exc:
                    detail = f"(unreadable: {exc})"
                else:
                    detail = (
                        f"{len(raw)} chars\n"
                        f"{_review_clip(raw, self._cfg.review_tool_chars)}"
                    )
            else:
                exists, size = await anyio.to_thread.run_sync(_stat_path, resolved)
                if exists is None:
                    detail = "(unreadable)"
                elif not exists:
                    detail = "(missing)"
                else:
                    detail = f"{size} bytes" if size is not None else "(exists)"
            lines.append(f"- {path}: {detail}")
        text = "Files the turn wrote (checked now):\n" + "\n".join(lines)
        self._emit(
            "review_evidence",
            {"session": session.id, "paths": list(paths), "chars": len(text)},
        )
        return text

    def _command_base(self, session: Session) -> Path:
        """The directory a plan check runs in: the session's ``cwd`` when set,
        else the assembly root, else the process working directory."""
        root = self._ctx.root if self._ctx is not None else None
        return working_root(session.cwd, root)

    def _review_denial(
        self, session: Session, tool: Tool, arguments: Mapping[str, Any]
    ) -> str | None:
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
        base = self._command_base(session)
        try:
            directory = work_dir(arguments, base)
        except ValueError:
            directory = base
        verdict = verdict_of(command, cwd=directory, root=base)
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
            tool = next(
                (candidate for candidate in tools if candidate.name == call.name),
                None,
            )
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
                        result = (
                            "(invalid arguments: the arguments must be a JSON object)"
                        )
                        reason = "invalid arguments"
                    else:
                        denial = self._review_denial(session, tool, arguments)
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
        deliverables, not the candidate's account of them. Before the first
        call the harness measures the work log -- the plan's artifacts and the
        turn's written paths, plus every plan check run through the statically
        allowed command tool -- and puts it in the prompt next to the evidence
        pack. The reviewer answers a strict JSON report, which is parsed and
        cross-checked against the work log: measured sizes and exits are
        authoritative, and a pass the measurements contradict becomes gaps.
        ``review_tool_rounds`` bounds the model calls, the last of which is
        tool-less and must answer; ``review_tool_calls`` bounds the attempts
        that may run; ``review_tool_chars`` clips one result fed back. The
        commands are the loop's static allow rules, never its gate, tool
        review or rule hooks: the reviewer inspects, it does not ask.

        The calls go through ``complete_with_policy`` directly rather than the
        loop's ``_complete``, so their model calls and usage stay outside the
        turn's ``TurnSnapshot``, like every other plugin-owned call. A closing
        review (``closing=True``) judges the capilogue's reply after the budget
        is spent: its gaps are only a rejection signal, never a repair prompt.
        """
        report: _Report | None = None
        used = 0
        try:
            # Toolset enumeration is inside the guard: a broken contributor
            # reports the review error instead of skipping the event.
            harness = self._harness_tools(session, spec)
            tools = self._review_tools(session, spec)
            worklog = await self._work_log(session, spec, state, harness)
            evidence = (
                await self._evidence(session, spec, harness)
                if harness
                else "(tool-based evidence is disabled)"
            )
            path = str(state.plan_path) if state.plan_path is not None else "(none)"
            prompt = _fill(
                _REVIEW_PROMPT,
                plan=state.plan_text or "(no plan recorded)",
                plan_path=path,
                worklog=_render_worklog(worklog),
                evidence=evidence,
                reply=reply.text or "(no final reply)",
            ).replace("{report_schema}", _REPORT_SCHEMA)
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
            unparsed = False
            for index in range(limit):
                last = index + 1 == limit
                if last and tools:
                    messages.append(Message.context(_REVIEW_LAST))
                # Plugin-owned calls stream no deltas, so the trace would show
                # nothing between this event and the answer. The event is the
                # call's audit line and the liveness signal a supervising
                # driver reads while the request is in flight.
                self._emit(
                    "review_call",
                    {
                        "session": session.id,
                        "call": index + 1,
                        "calls": limit,
                        "tools": 0 if last else len(tools),
                    },
                )
                answer = await complete_with_policy(
                    model,
                    messages,
                    spec=review_spec,
                    tools=None if last else tools,
                    retries=self._cfg.review_retries,
                    base_seconds=self._cfg.review_base_seconds,
                )
                if not answer.tool_calls:
                    try:
                        report = _parse_report(answer.text, state.plan, worklog)
                    except ValueError:
                        # A bad report cannot talk past a measurement: when
                        # the harness itself measured a failing point, that
                        # is the rejection. With clean measurements the
                        # unparsable reply keeps the fail-open path.
                        report = _measured_report(state.plan, worklog)
                        if report is None:
                            raise
                        unparsed = True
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
        assert report is not None
        detail = {
            "session": session.id,
            "verdict": report.verdict,
            "tool_calls": used,
            "steps_done": sum(1 for step in report.steps if step.status == "done"),
            "steps_total": len(report.steps),
            "artifacts_pass": sum(
                1 for artifact in report.artifacts if artifact.status == "pass"
            ),
            "artifacts_total": len(report.artifacts),
            "checks_pass": sum(
                1 for check in report.checks if check.status == "pass"
            ),
            "checks_total": len(report.checks),
            "gaps": len(report.gaps),
        }
        if unparsed:
            detail["unparsed"] = True
        if closing:
            detail["closing"] = True
        else:
            detail["round"] = state.review_used + 1
        self._emit("review", detail)
        if report.verdict != "gaps":
            return None
        return _render_gaps(report.gaps)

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
        state.plan = None
        state.plan_text = ""
        state.plan_path = None
        state.review_used = 0
        state.gaps = ""
        state.approved = False
        # An explicit /plan under ``plan: false`` must survive the next human
        # turn, whose marker-change reset would otherwise return to execution.
        state.forced_plan = not self._cfg.plan
        self._transition(state, "plan", "command", session)
        return "plan phase on; describe the task in your next message"

    def execute_command(self) -> str:
        """``/execute``: approve the recorded plan and enter execution."""
        state = self._last_state()
        if state is None or state.plan is None:
            return "no plan to execute; run /plan first"
        if state.phase == "execute":
            return "already executing; send your next message"
        if state.phase != "pending":
            return "the plan is not awaiting approval; reply to plan or run /plan"
        state.approved = True
        self._transition(state, "execute", "command", self._last_session)
        return "plan approved; execution on; send your next message"

    # -- state helpers ------------------------------------------------------

    def _state_for(self, session: Session) -> _State:
        """The session's state; a new human turn resets it to planning.

        A manually approved plan (``/execute``) and an explicit ``/plan``
        under ``plan: false`` cross exactly one human-turn boundary: the pins
        are consumed on the marker change and the phase and plan survive it.
        A ``pending`` plan crosses turns untouched until ``/execute`` or a new
        plan capture. Every other phase resets to ``plan`` (or ``execute``
        when ``plan: false``) with the plan and review budget cleared.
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
            if state.approved:
                # /execute: keep the approved plan and the execution phase.
                state.approved = False
            elif state.forced_plan:
                # /plan under plan: false: keep planning; the plan is empty.
                state.forced_plan = False
            elif state.phase != "pending":
                target: Literal["plan", "execute"] = (
                    "plan" if self._cfg.plan else "execute"
                )
                state.plan = None
                state.plan_text = ""
                state.plan_path = None
                state.review_used = 0
                state.gaps = ""
                if target != state.phase:
                    self._transition(state, target, "turn", session.id)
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
