"""The agent runtime's resource projection: ``Turn``, ``Approval``, ``ToolCall``,
``Change``, ``SessionUsage`` and ``UsageRecord``.

These kinds are ephemeral, session-scoped projections of the agent loop's
live state. The loop remains the authority -- the transcript, the ledger and
the streamed bus events are untouched -- and the projection only publishes the
display status the resource definitions declare. The loop updates its
in-memory snapshot and asks the core runtime to reconcile the resource; the
controllers read that snapshot during reconcile (or during an action) and
write ``status``.
"""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import anyio

from coco.api.context import Context
from coco.api.errors import ActionRejected, ResourceConflict
from coco.api.hooks import TOOL_REFUSAL_PREFIXES
from coco.api.models import (
    Event,
    Session,
    ToolCall,
    usage_cache_creation_tokens,
    usage_cache_read_tokens,
    usage_prompt_tokens,
)
from coco.api.resources import ActionResult, ReconcileApi, Resource, ResourceIntent, ResourceRef

#: Bus event kinds the driver observes when a resource action names a turn
#: operation it owns (the driver holds the cancel scope around the turn).
TURN_CANCEL = "agent.turn.cancel"

#: The shared refusal and failure wrappers, plus ``unknown task`` from the
#: ``task`` tool's bad-id answer.
_TOOL_ERROR_PREFIXES = (*TOOL_REFUSAL_PREFIXES, "(unknown task: ")

_CHANGE_TOOLS = frozenset({"write_file", "edit_file"})


def _request(ctx: Context, kind: str, namespace: str, name: str) -> None:
    """Ask the runtime for one status reconcile; failures never disturb the turn."""
    with contextlib.suppress(Exception):
        ctx.request_resource_reconcile(kind, namespace, name)


def _event(ctx: Context, kind: str, detail: Mapping[str, Any]) -> None:
    with contextlib.suppress(Exception):
        ctx.try_emit(Event(kind=kind, detail=dict(detail)))


class _RailView(Protocol):
    """Neutral tool display data a tool provider returns through ``tool_view``."""

    headline: str
    meta: str
    body: str | None
    failed: bool
    detail: str
    duration: float | None
    syntax: str


def _args_headline(tool: str, arguments: Mapping[str, Any]) -> str:
    for key in ("command", "path", "pattern", "url", "query"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            text = " ".join(value.split())
            return text if len(text) <= 120 else text[:117] + "..."
    return tool


def _error_result(result: str) -> bool:
    return result.startswith(_TOOL_ERROR_PREFIXES)


def _file_change(
    tool: str, arguments: Mapping[str, Any], result: str | None
) -> tuple[str, str, str, int, int] | None:
    """The file change a finished ``write_file``/``edit_file`` result carries."""
    if tool not in _CHANGE_TOOLS or not result:
        return None
    if result.startswith(_TOOL_ERROR_PREFIXES):
        return None
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        return None
    head, _, patch = result.partition("\n")
    patch = patch.strip("\n")
    if not patch:
        if tool == "write_file" and head.startswith("created "):
            lines = re.search(r"\((\d+) lines,", head)
            return (
                path,
                "created",
                "",
                int(lines[1]) if lines is not None else 0,
                0,
            )
        return None
    added = sum(
        1
        for line in patch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    removed = sum(
        1
        for line in patch.splitlines()
        if line.startswith("-") and not line.startswith("---")
    )
    verb = "wrote" if tool == "write_file" else "edited"
    if tool == "write_file" and head.startswith("created "):
        verb = "created"
    return (path, verb, patch, added, removed)


@dataclass(slots=True)
class _TurnSnapshot:
    session: str
    name: str
    status: dict[str, Any]


@dataclass(slots=True)
class _PendingApproval:
    session: str
    name: str
    call: str
    tool: str
    event: anyio.Event = field(default_factory=anyio.Event)
    decision: str = "pending"
    #: The operator's optional note on a denial; empty otherwise.
    note: str = ""


def _empty_turn_status(session: str, model: str) -> dict[str, Any]:
    return {
        "session": session,
        "state": "idle",
        "model": model,
        "started_at": None,
        "retry": {"reason": "", "attempt": 0},
        "rounds": 0,
        "model_calls": 0,
        "tool_calls": 0,
        "error": {"category": "", "text": ""},
        "closing": False,
    }


def _empty_usage_status(session: str) -> dict[str, Any]:
    return {
        "session": session,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "last_input_tokens": 0,
        "peak_input_tokens": 0,
        "context_window": 0,
        "headroom": 0,
        "calls": 0,
    }


def _usage_headroom(status: Mapping[str, Any]) -> int:
    """Remaining context tokens: window minus the session's peak input.

    Matches ``coco-meter``'s headroom semantics (peak input, not the last
    call); no configured window (0) keeps the unknown headroom at 0.
    """
    window = int(status.get("context_window", 0))
    if window <= 0:
        return 0
    return window - int(status.get("peak_input_tokens", 0))


def _seeded_usage_status(session: Session) -> dict[str, Any] | None:
    """The usage totals a session's stored transcript carries.

    Sums the usage-bearing assistant messages: full prompt tokens (cache
    included), output tokens, cache reads and cache writes, with the last and
    peak prompt sizes and the call count. Returns ``None`` when no message
    carries usage.
    """
    status = _empty_usage_status(session.id)
    calls = 0
    for message in session.messages:
        if message.role != "assistant" or not message.usage:
            continue
        prompt = usage_prompt_tokens(message.usage)
        status["input_tokens"] += prompt
        status["output_tokens"] += int(message.usage.get("output_tokens", 0))
        status["cache_read_input_tokens"] += usage_cache_read_tokens(message.usage)
        status["cache_creation_input_tokens"] += usage_cache_creation_tokens(
            message.usage
        )
        status["last_input_tokens"] = prompt
        status["peak_input_tokens"] = max(status["peak_input_tokens"], prompt)
        calls += 1
    if calls == 0:
        return None
    status["calls"] = calls
    return status


class AgentProjection:
    """Live snapshots plus the controllers registered for the agent's kinds."""

    def __init__(self, ctx: Context, owner: str) -> None:
        self._ctx = ctx
        self.kind = {
            name: f"{owner}/{name}"
            for name in (
                "Turn",
                "Approval",
                "ToolCall",
                "Change",
                "SessionUsage",
                "UsageRecord",
            )
        }
        self._active: dict[str, bool] = {}
        self._turns: dict[str, _TurnSnapshot] = {}
        self._turn_seq: dict[str, int] = {}
        self._turn_status: dict[tuple[str, str], dict[str, Any]] = {}
        self._tool_status: dict[tuple[str, str], dict[str, Any]] = {}
        self._tool_names: dict[tuple[str, str], str] = {}
        self._tool_created: set[tuple[str, str]] = set()
        self._changes: dict[tuple[str, str], str] = {}
        self._change_seq: dict[str, int] = {}
        self._usage: dict[str, dict[str, Any]] = {}
        self._usage_created: set[tuple[str, str]] = set()
        self._call_seq: dict[str, int] = {}
        #: Namespaces whose usage state was seeded from a transcript (once per
        #: activation; ``reset_session`` clears the mark).
        self._usage_seeded: set[str] = set()
        #: Namespaces where this process created a ``UsageRecord`` resource;
        #: an empty list for one of these means the ephemeral state is stale.
        self._usage_recorded: set[str] = set()
        self._approvals: dict[tuple[str, str], _PendingApproval] = {}
        self._approval_decision: dict[tuple[str, str], str] = {}
        self._cancel_hooks: dict[str, list[Callable[[], None]]] = {}
        self._controllers: dict[str, Any] = {
            "Turn": TurnController(self),
            "Approval": ApprovalController(self),
            "ToolCall": ToolCallController(self),
            "Change": ChangeController(self),
            "SessionUsage": SessionUsageController(self),
            "UsageRecord": UsageRecordController(self),
        }

    def controllers(self) -> Mapping[str, Any]:
        return self._controllers

    # -- lookups used by controllers ----------------------------------------

    def turn_status(self, namespace: str, name: str) -> dict[str, Any] | None:
        return self._turn_status.get((namespace, name))

    def tool_status(self, namespace: str, name: str) -> dict[str, Any] | None:
        return self._tool_status.get((namespace, name))

    def change_turn(self, namespace: str, name: str) -> str | None:
        return self._changes.get((namespace, name))

    def usage_status(self, namespace: str, name: str) -> dict[str, Any] | None:
        return self._usage.get(namespace) if name == "usage" else None

    def approval_decision(self, namespace: str, name: str) -> str | None:
        return self._approval_decision.get((namespace, name))

    def reset_session(self, namespace: str) -> None:
        """Drop every in-memory projection for one session namespace.

        Called when a session is deleted/purged or when its ephemeral
        resources vanished after leaving the session: a session recreated
        under the same id starts with fresh call sequences and usage totals.
        """
        self._active.pop(namespace, None)
        self._turns.pop(namespace, None)
        for key in [key for key in self._turn_status if key[0] == namespace]:
            self._turn_status.pop(key, None)
        for key in [key for key in self._tool_status if key[0] == namespace]:
            self._tool_status.pop(key, None)
        for key in [key for key in self._tool_names if key[0] == namespace]:
            self._tool_names.pop(key, None)
        for key in [key for key in self._tool_created if key[0] == namespace]:
            self._tool_created.discard(key)
        for key in [key for key in self._changes if key[0] == namespace]:
            self._changes.pop(key, None)
        for key in [key for key in self._approval_decision if key[0] == namespace]:
            self._approval_decision.pop(key, None)
        for key in [key for key in self._approvals if key[0] == namespace]:
            pending = self._approvals.pop(key)
            if not pending.event.is_set():
                pending.decision = "denied"
                pending.event.set()
        self._change_seq.pop(namespace, None)
        self._usage.pop(namespace, None)
        for key in [key for key in self._usage_created if key[0] == namespace]:
            self._usage_created.discard(key)
        self._call_seq.pop(namespace, None)
        self._usage_seeded.discard(namespace)
        self._usage_recorded.discard(namespace)
        self._turn_seq.pop(namespace, None)

    def _namespace_stale(self, ctx: Context, namespace: str) -> bool:
        """Whether cached projection state no longer has its resources.

        Leaving a session or purging its namespace removes the ephemeral
        resource instances without invoking controller deletion hooks; the
        next turn in the namespace detects that gap here and resets the
        projection before recreating anything.
        """
        resources = getattr(ctx, "resources", None)
        if resources is None:
            return False
        try:
            if any(key[0] == namespace for key in self._turn_status):
                turns, _ = resources.list(self.kind["Turn"], namespace)
                if not turns:
                    return True
            if (
                (namespace, "usage") in self._usage_created
                and resources.get(self.kind["SessionUsage"], namespace, "usage")
                is None
            ):
                return True
            if namespace in self._usage_recorded:
                records, _ = resources.list(self.kind["UsageRecord"], namespace)
                if not records:
                    return True
        except Exception:
            return False
        return False

    def forget(self, kind: str, namespace: str, name: str) -> None:
        key = (namespace, name)
        if kind == "Turn":
            self._turn_status.pop(key, None)
            current = self._turns.get(namespace)
            if current is not None and current.name == name:
                self._turns.pop(namespace, None)
        elif kind == "ToolCall":
            self._tool_status.pop(key, None)
            self._tool_created.discard(key)
            for tool_key, tool_name in list(self._tool_names.items()):
                if tool_key[0] == namespace and tool_name == name:
                    self._tool_names.pop(tool_key, None)
        elif kind == "Change":
            self._changes.pop(key, None)
        elif kind == "SessionUsage":
            self._usage.pop(namespace, None)
            self._usage_created.discard(key)
        elif kind == "Approval":
            pending = self._approvals.pop(key, None)
            if pending is not None and not pending.event.is_set():
                pending.decision = "denied"
                pending.event.set()
            self._approval_decision.pop(key, None)

    # -- turn lifecycle ------------------------------------------------------

    async def begin_turn(self, ctx: Context, session: Session, model_id: str) -> None:
        """Create the ephemeral ``Turn`` resource and its initial snapshot.

        The create carries no namespace: a session-scoped write succeeds only
        when the driver activated this session, which is also what keeps a
        context without a resource front free of resource traffic.

        Names advance monotonically per session and skip any ``turn-N`` that
        already exists, so a fold in the conversation ledger cannot steer the
        next turn onto a live resource name and disable projection.
        """
        if self._namespace_stale(ctx, session.id):
            self.reset_session(session.id)
        # The first turn has always been turn-2; keep that number and advance
        # from the per-session counter instead of the conversation ledger.
        seq = self._turn_seq.get(session.id, 1)
        ok = False
        while True:
            seq += 1
            name = f"turn-{seq}"
            conflict = False
            with contextlib.suppress(Exception):
                reply = await ctx.apply_resource_intent(
                    ResourceIntent(op="create", kind=self.kind["Turn"], name=name, spec={})
                )
                ok = reply.ok
                conflict = not reply.ok and reply.error_code == "conflict"
            if ok or not conflict:
                break
        self._active[session.id] = ok
        if not ok:
            return
        self._turn_seq[session.id] = seq
        status = _empty_turn_status(session.id, model_id)
        status["state"] = "thinking"
        status["started_at"] = time.time()
        snapshot = _TurnSnapshot(session=session.id, name=name, status=status)
        self._turns[session.id] = snapshot
        self._turn_status[(session.id, name)] = status
        _request(ctx, self.kind["Turn"], session.id, name)

    def _update_turn(self, session_id: str, **changes: Any) -> None:
        snapshot = self._turns.get(session_id)
        if snapshot is None:
            return
        status = snapshot.status
        for key, value in changes.items():
            if value is None:
                continue
            if key == "retry":
                reason, attempt = value
                status["retry"] = {"reason": reason, "attempt": attempt}
            elif key == "error":
                category, text = value
                status["error"] = {"category": category, "text": text}
            else:
                status[key] = value
        _request(self._ctx, self.kind["Turn"], session_id, snapshot.name)

    def turn_state(
        self,
        session_id: str,
        state: str | None = None,
        *,
        retry_reason: str | None = None,
        retry_attempt: int | None = None,
        counts: tuple[int, int, int] | None = None,
        closing: bool | None = None,
    ) -> None:
        changes: dict[str, Any] = {}
        if state is not None:
            changes["state"] = state
        if retry_reason is not None or retry_attempt is not None:
            snapshot = self._turns.get(session_id)
            current = (
                snapshot.status["retry"] if snapshot is not None else {"reason": "", "attempt": 0}
            )
            reason = retry_reason if retry_reason is not None else current["reason"]
            attempt = retry_attempt if retry_attempt is not None else current["attempt"]
            changes["retry"] = (reason, int(attempt))
        if counts is not None:
            rounds, model_calls, tool_calls = counts
            changes["rounds"] = rounds
            changes["model_calls"] = model_calls
            changes["tool_calls"] = tool_calls
        if closing is not None:
            changes["closing"] = closing
        self._update_turn(session_id, **changes)

    def turn_end(
        self,
        session_id: str,
        state: str,
        *,
        error_category: str = "",
        error_text: str = "",
    ) -> None:
        snapshot = self._turns.pop(session_id, None)
        if snapshot is None:
            return
        snapshot.status["state"] = state
        snapshot.status["closing"] = False
        snapshot.status["retry"] = {"reason": "", "attempt": 0}
        if state == "error":
            snapshot.status["error"] = {
                "category": error_category,
                "text": error_text,
            }
        _request(self._ctx, self.kind["Turn"], session_id, snapshot.name)
        self._active[session_id] = False

    def cancel_turn(self, namespace: str, name: str, base: dict[str, Any]) -> dict[str, Any]:
        """Mark a turn stopped and notify any driver hook bound to the session."""
        for hook in list(self._cancel_hooks.get(namespace, ())):
            with contextlib.suppress(Exception):
                hook()
        updated = dict(base)
        updated["state"] = "stopped"
        updated["closing"] = False
        self._turn_status[(namespace, name)] = updated
        current = self._turns.get(namespace)
        if current is not None and current.name == name:
            self._turns.pop(namespace, None)
        self._active[namespace] = False
        _event(self._ctx, TURN_CANCEL, {"session": namespace, "turn": name})
        return updated

    def on_cancel(self, session_id: str, hook: Callable[[], None]) -> Callable[[], None]:
        """Register a driver cancel hook for one active session."""
        self._cancel_hooks.setdefault(session_id, []).append(hook)

        def remove() -> None:
            hooks = self._cancel_hooks.get(session_id)
            if hooks is not None and hook in hooks:
                hooks.remove(hook)

        return remove

    # -- tool calls ----------------------------------------------------------

    def _tool_name(self, session_id: str, call_id: str) -> str:
        key = (session_id, call_id)
        existing = self._tool_names.get(key)
        if existing is not None:
            return existing
        base = call_id or "tool"
        name = base
        index = 1
        while (session_id, name) in self._tool_status:
            index += 1
            name = f"{base}-{index}"
        self._tool_names[key] = name
        return name

    def _tool_view(
        self,
        ctx: Context,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
    ) -> _RailView | None:
        caller = getattr(ctx.hook, "tool_view", None)
        if caller is None:
            return None
        try:
            for view in caller(
                tool=tool,
                arguments=dict(arguments),
                result=result,
                duration=duration,
            ):
                if view is not None:
                    return view
        except Exception:
            return None
        return None

    def _tool_status_dict(
        self,
        ctx: Context,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
        phase: str,
        *,
        forced_failed: bool = False,
    ) -> dict[str, Any]:
        view = self._tool_view(ctx, tool, arguments, result, duration)
        if view is not None:
            headline = view.headline
            meta = view.meta
            detail = view.detail
            failed = bool(view.failed)
            syntax = view.syntax
            used_duration = view.duration if view.duration is not None else duration
            body = view.body or ""
        else:
            headline = _args_headline(tool, arguments)
            meta = ""
            detail = ""
            failed = bool(result is not None and _error_result(result))
            syntax = "text" if result else ""
            used_duration = duration
            body = result or ""
        if phase == "failed" or forced_failed:
            failed = True
        return {
            "phase": phase,
            "headline": headline,
            "meta": meta,
            "detail": detail,
            "body": body,
            "failed": failed,
            "duration": None if used_duration is None else float(used_duration),
            "syntax": syntax,
        }

    async def tool_started(
        self,
        ctx: Context,
        session: Session,
        call: ToolCall,
        arguments: Mapping[str, Any],
    ) -> None:
        if not self._active.get(session.id):
            return
        name = self._tool_name(session.id, call.id)
        status = self._tool_status_dict(
            ctx, call.name, arguments, None, None, "running"
        )
        self._tool_status[(session.id, name)] = status
        key = (session.id, name)
        with contextlib.suppress(Exception):
            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind=self.kind["ToolCall"],
                    name=name,
                    spec={
                        "session": session.id,
                        "call": call.id,
                        "tool": call.name,
                        "args": dict(arguments),
                    },
                )
            )
            if reply.ok:
                self._tool_created.add(key)
        if key in self._tool_created:
            _request(ctx, self.kind["ToolCall"], session.id, name)

    async def tool_finished(
        self,
        ctx: Context,
        session: Session,
        call: ToolCall,
        arguments: Mapping[str, Any],
        result: str,
        duration: float | None,
        phase: str,
        *,
        forced_failed: bool = False,
    ) -> None:
        if not self._active.get(session.id):
            return
        name = self._tool_name(session.id, call.id)
        status = self._tool_status_dict(
            ctx,
            call.name,
            arguments,
            result,
            duration,
            phase,
            forced_failed=forced_failed,
        )
        self._tool_status[(session.id, name)] = status
        key = (session.id, name)
        if key not in self._tool_created:
            with contextlib.suppress(Exception):
                reply = await ctx.apply_resource_intent(
                    ResourceIntent(
                        op="create",
                        kind=self.kind["ToolCall"],
                        name=name,
                        spec={
                            "session": session.id,
                            "call": call.id,
                            "tool": call.name,
                            "args": dict(arguments),
                        },
                    )
                )
                if reply.ok:
                    self._tool_created.add(key)
        if key in self._tool_created:
            _request(ctx, self.kind["ToolCall"], session.id, name)
            change = _file_change(call.name, arguments, result)
            if change is not None and phase == "succeeded":
                await self._record_change(ctx, session, call, arguments, change)

    def mark_tool_interrupted(
        self, session_id: str, call_id: str, arguments: Mapping[str, Any]
    ) -> None:
        if not self._active.get(session_id):
            return
        name = self._tool_name(session_id, call_id)
        status = self._tool_status.get((session_id, name))
        if status is None:
            return
        status = dict(status)
        status["phase"] = "interrupted"
        status["failed"] = False
        self._tool_status[(session_id, name)] = status
        _request(self._ctx, self.kind["ToolCall"], session_id, name)

    # -- file changes --------------------------------------------------------

    async def _record_change(
        self,
        ctx: Context,
        session: Session,
        call: ToolCall,
        arguments: Mapping[str, Any],
        change: tuple[str, str, str, int, int],
    ) -> None:
        del call
        path, verb, diff, added, removed = change
        seq = self._change_seq.get(session.id, 0) + 1
        self._change_seq[session.id] = seq
        name = f"change-{seq}"
        turn_number = ""
        snapshot = self._turns.get(session.id)
        if snapshot is not None:
            turn_number = snapshot.name.removeprefix("turn-")
        self._changes[(session.id, name)] = turn_number
        spec = {
            "session": session.id,
            "path": path,
            "verb": verb,
            "added": added,
            "removed": removed,
            "patch": diff,
            "order": seq,
        }
        with contextlib.suppress(Exception):
            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind=self.kind["Change"],
                    name=name,
                    spec=spec,
                )
            )
            if reply.ok:
                _request(ctx, self.kind["Change"], session.id, name)

    # -- usage ---------------------------------------------------------------

    async def record_usage(
        self,
        ctx: Context,
        session: Session,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        ts: float,
        *,
        cache_read_input_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> None:
        if not self._active.get(session.id):
            return
        namespace = session.id
        acc = self._usage.setdefault(namespace, _empty_usage_status(namespace))
        acc["input_tokens"] += input_tokens
        acc["output_tokens"] += output_tokens
        acc["cache_read_input_tokens"] += cache_read_input_tokens
        acc["cache_creation_input_tokens"] += cache_creation_input_tokens
        acc["last_input_tokens"] = input_tokens
        acc["peak_input_tokens"] = max(
            int(acc["peak_input_tokens"]), input_tokens
        )
        acc["calls"] = int(acc["calls"]) + 1
        acc["headroom"] = _usage_headroom(acc)
        usage_key = (namespace, "usage")
        created = usage_key in self._usage_created
        if not created:
            with contextlib.suppress(Exception):
                reply = await ctx.apply_resource_intent(
                    ResourceIntent(
                        op="create",
                        kind=self.kind["SessionUsage"],
                        name="usage",
                        spec={},
                    )
                )
                if reply.ok:
                    self._usage_created.add(usage_key)
                    created = True
        if created:
            _request(ctx, self.kind["SessionUsage"], namespace, "usage")
        seq = self._call_seq.get(namespace, 0) + 1
        self._call_seq[namespace] = seq
        record_name = f"call-{seq}"
        spec = {
            "session": namespace,
            "call": seq,
            "model": model_id,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "cache_read_input_tokens": int(cache_read_input_tokens),
            "cache_creation_input_tokens": int(cache_creation_input_tokens),
            "ts": float(ts),
        }
        with contextlib.suppress(Exception):
            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind=self.kind["UsageRecord"],
                    name=record_name,
                    spec=spec,
                )
            )
            if reply.ok:
                self._usage_recorded.add(namespace)

    async def seed_usage(self, session: Session) -> None:
        """Seed the usage projection from a session's stored transcript.

        Called on session activation: the session's usage-bearing assistant
        messages supply the totals, last/peak input and call count, and the
        call sequence continues after them, so a resumed conversation reports
        its real spend and the next ``UsageRecord`` is ``call-(N+1)``. Runs
        once per activation -- live state is never overwritten mid-session --
        and a session with no usage-bearing messages keeps the zero start.
        The ``SessionUsage`` resource is created when the transcript carries
        usage so the snapshot is visible before the next model call.
        """
        namespace = session.id
        if self._namespace_stale(self._ctx, namespace):
            self.reset_session(namespace)
        if namespace in self._usage_seeded or namespace in self._usage:
            return
        self._usage_seeded.add(namespace)
        status = _seeded_usage_status(session)
        if status is None:
            return
        self._usage[namespace] = status
        self._call_seq[namespace] = int(status["calls"])
        usage_key = (namespace, "usage")
        created = usage_key in self._usage_created
        if not created:
            with contextlib.suppress(Exception):
                reply = await self._ctx.apply_resource_intent(
                    ResourceIntent(
                        op="create",
                        kind=self.kind["SessionUsage"],
                        name="usage",
                        spec={},
                    )
                )
                if reply.ok:
                    self._usage_created.add(usage_key)
                    created = True
        if created:
            _request(self._ctx, self.kind["SessionUsage"], namespace, "usage")

    def set_usage_context(self, session_id: str, context_window: int) -> None:
        """Record the selected model's context window for ``headroom`` math.

        Called when a model is selected/switched and when a session is
        activated; the snapshot is updated even before the first usage record
        exists, and a reconcile is requested when the resource instance is
        live. A window of 0 means the model declares none.
        """
        acc = self._usage.setdefault(session_id, _empty_usage_status(session_id))
        acc["context_window"] = max(0, int(context_window))
        acc["headroom"] = _usage_headroom(acc)
        if self._active.get(session_id) or (session_id, "usage") in self._usage_created:
            _request(self._ctx, self.kind["SessionUsage"], session_id, "usage")

    # -- approvals -----------------------------------------------------------

    async def request_approval(
        self,
        ctx: Context,
        session: Session,
        call: ToolCall,
        question: str,
        *,
        read_only: bool,
    ) -> _PendingApproval | None:
        if not self._active.get(session.id):
            return None
        namespace = session.id
        base = call.id or "approval"
        name = base
        index = 1
        while (namespace, name) in self._approval_decision:
            index += 1
            name = f"{base}-{index}"
        pending = _PendingApproval(
            session=namespace, name=name, call=call.id, tool=call.name
        )
        self._approvals[(namespace, name)] = pending
        self._approval_decision[(namespace, name)] = "pending"
        spec = {
            "session": namespace,
            "call": call.id,
            "tool": call.name,
            "preview": question,
            "facts": {
                "cwd": str(getattr(ctx, "root", "") or ""),
                "read_only": bool(read_only),
            },
            "question": question,
        }
        with contextlib.suppress(Exception):
            reply = await ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind=self.kind["Approval"],
                    name=name,
                    spec=spec,
                )
            )
            if reply.ok:
                _request(ctx, self.kind["Approval"], namespace, name)
                return pending
        self._approvals.pop((namespace, name), None)
        self._approval_decision.pop((namespace, name), None)
        return None

    def decide_approval(
        self, namespace: str, name: str, decision: str, note: str = ""
    ) -> _PendingApproval | None:
        self._approval_decision[(namespace, name)] = decision
        pending = self._approvals.get((namespace, name))
        if pending is not None and pending.decision == "pending":
            pending.decision = decision
            pending.note = note
            pending.event.set()
        return pending


# --- controllers ---------------------------------------------------------------


class _BaseController:
    def __init__(self, projection: AgentProjection) -> None:
        self._projection = projection

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del resource, args, api
        raise ActionRejected(f"unknown action {action!r}")

    async def on_deleted(self, resource: Resource) -> None:
        del resource


class TurnController(_BaseController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        status = self._projection.turn_status(
            resource.metadata.namespace, resource.metadata.name
        )
        if status is not None:
            await api.status(dict(status))

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del args
        if action != "cancel":
            raise ActionRejected(f"unknown action {action!r} for a Turn")
        if resource is None:
            raise ActionRejected("cancel needs a Turn target")
        namespace = resource.metadata.namespace
        name = resource.metadata.name
        status = self._projection.turn_status(namespace, name)
        base = dict(status if status is not None else resource.status)
        if base.get("state") in ("done", "error", "stopped"):
            raise ActionRejected(f"turn is already {base.get('state')}")
        updated = self._projection.cancel_turn(namespace, name, base)
        try:
            await api.status(dict(updated))
        except ResourceConflict as exc:
            raise ActionRejected(str(exc)) from None
        return ActionResult(
            result={"turn": name, "state": "stopped"},
            resources=(
                ResourceRef(
                    kind=resource.kind,
                    namespace=namespace,
                    name=name,
                ),
            ),
        )

    async def on_deleted(self, resource: Resource) -> None:
        self._projection.forget(
            "Turn", resource.metadata.namespace, resource.metadata.name
        )


class ToolCallController(_BaseController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        status = self._projection.tool_status(
            resource.metadata.namespace, resource.metadata.name
        )
        if status is not None:
            await api.status(dict(status))

    async def on_deleted(self, resource: Resource) -> None:
        self._projection.forget(
            "ToolCall", resource.metadata.namespace, resource.metadata.name
        )


class ChangeController(_BaseController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        turn = self._projection.change_turn(
            resource.metadata.namespace, resource.metadata.name
        )
        if turn is not None:
            await api.status({"turn": turn})

    async def on_deleted(self, resource: Resource) -> None:
        self._projection.forget(
            "Change", resource.metadata.namespace, resource.metadata.name
        )


class SessionUsageController(_BaseController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        status = self._projection.usage_status(
            resource.metadata.namespace, resource.metadata.name
        )
        if status is not None:
            await api.status(dict(status))

    async def on_deleted(self, resource: Resource) -> None:
        self._projection.forget(
            "SessionUsage", resource.metadata.namespace, resource.metadata.name
        )


class UsageRecordController(_BaseController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        del resource, api

    async def on_deleted(self, resource: Resource) -> None:
        self._projection.forget(
            "UsageRecord", resource.metadata.namespace, resource.metadata.name
        )


_APPROVAL_DECISIONS = {"allow": "allowed", "deny": "denied", "always": "always"}


class ApprovalController(_BaseController):

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        namespace = resource.metadata.namespace
        name = resource.metadata.name
        decision = self._projection.approval_decision(namespace, name)
        if decision is None:
            decision = str(resource.status.get("decision", "pending"))
        if decision != resource.status.get("decision", "pending"):
            await api.status({"decision": decision})

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        decision = _APPROVAL_DECISIONS.get(action)
        if decision is None:
            raise ActionRejected(f"unknown action {action!r} for an Approval")
        if resource is None:
            raise ActionRejected(f"{action} needs an Approval target")
        note = args.get("note") if decision == "denied" else ""
        if not isinstance(note, str):
            note = ""
        namespace = resource.metadata.namespace
        name = resource.metadata.name
        current = self._projection.approval_decision(namespace, name)
        if current is None:
            current = str(resource.status.get("decision", "pending"))
        if current != "pending":
            raise ActionRejected(f"approval is already {current}")
        self._projection.decide_approval(namespace, name, decision, note)
        try:
            await api.status({"decision": decision})
        except ResourceConflict as exc:
            raise ActionRejected(str(exc)) from None
        return None

    async def on_deleted(self, resource: Resource) -> None:
        self._projection.forget(
            "Approval", resource.metadata.namespace, resource.metadata.name
        )


__all__ = [
    "TURN_CANCEL",
    "AgentProjection",
    "ApprovalController",
    "ChangeController",
    "SessionUsageController",
    "ToolCallController",
    "TurnController",
    "UsageRecordController",
]
