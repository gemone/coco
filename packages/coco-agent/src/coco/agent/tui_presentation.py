"""The terminal front's presentation manifest.

Views, labels, key hints and status-bar composition are owned here, on the UI
side; resource definitions carry data and behaviour only.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from coco.agent.presentation import (
    ActionPresentation,
    PresentationManifest,
    ViewCondition,
    ViewSpec,
)


def _v(name: str, surface: str, component: str, **config: Any) -> ViewSpec:
    return ViewSpec(
        name=name,
        surface=surface,  # type: ignore[arg-type]
        component=component,  # type: ignore[arg-type]
        config=MappingProxyType(config),
    )


def _a(label: str, *, tone: str = "neutral", key: str = "") -> ActionPresentation:
    return ActionPresentation(label=label, tone=tone, key=key)  # type: ignore[arg-type]


_TUI_VIEWS: dict[str, tuple[ViewSpec, ...]] = {
    "Notice": (
        _v(
            "inline",
            "inline",
            "inline",
            title="",
            role="notice",
            tone="{spec.level}",
            headline="{spec.text}",
            meta="{spec.source}",
            failed=False,
            when=ViewCondition("status.dismissed", False),
        ),
        _v(
            "inbox",
            "inbox",
            "inbox",
            title="{spec.text}",
            category="decision",
            summary="{spec.source}",
            detail="{spec.text}",
            actions=("dismiss",),
            when=ViewCondition("status.dismissed", False),
        ),
    ),
    "StatusItem": (
        _v(
            "status",
            "status",
            "status",
            title="",
            label="{spec.id}",
            value="{spec.value}",
            tone="{spec.active}",
            slot="badge",
            order={
                "auto-review": 10,
                "work-guard": 11,
                "auto-learning": 12,
                "monitor": 13,
                "instruction": 15,
            },
        ),
    ),
    "Approval": (
        _v(
            "bar",
            "bar",
            "bar",
            title="approval",
            question="{spec.question}",
            body="",
            actions=("allow", "deny", "always"),
            when=ViewCondition("status.decision", "pending"),
        ),
        _v(
            "inbox",
            "inbox",
            "inbox",
            title="{spec.tool}",
            category="decision",
            summary="{spec.question}",
            detail="{spec.question}",
            actions=("allow", "deny", "always"),
            when=ViewCondition("status.decision", "pending"),
        ),
        _v(
            "inspector",
            "inspector",
            "detail",
            title="{spec.tool}",
            sections=(
                {
                    "title": "approval",
                    "fields": (
                        {"label": "call", "bind": "{spec.call}", "format": "plain"},
                        {"label": "session", "bind": "{spec.session}", "format": "plain"},
                        {"label": "cwd", "bind": "{spec.facts.cwd}", "format": "plain"},
                        {"label": "read-only", "bind": "{spec.facts.read_only}", "format": "plain"},
                        {"label": "question", "bind": "{spec.question}", "format": "plain"},
                        {"label": "preview", "bind": "{spec.preview}", "format": "plain"},
                    ),
                },
            ),
        ),
    ),
    "Change": (
        _v(
            "inline",
            "inline",
            "inline",
            title="",
            role="change",
            tone="neutral",
            headline="{spec.verb} {spec.path}",
            meta="{spec.path}",
            detail="{spec.added} added, {spec.removed} removed",
            body="{spec.patch}",
            format="diff",
            failed=False,
        ),
        _v(
            "inspector",
            "inspector",
            "inspector",
            title="{spec.path}",
            fields=(
                {"label": "verb", "bind": "{spec.verb}", "format": "plain"},
                {"label": "added", "bind": "{spec.added}", "format": "plain"},
                {"label": "removed", "bind": "{spec.removed}", "format": "plain"},
                {"label": "patch", "bind": "{spec.patch}", "format": "diff"},
            ),
            tables=(),
        ),
    ),
    "Command": (
        _v(
            "overlay",
            "overlay",
            "list",
            title="commands",
            columns=(
                {"label": "command", "bind": "{spec.name}", "format": "plain"},
                {"label": "summary", "bind": "{spec.summary}", "format": "plain"},
                {"label": "source", "bind": "{spec.source}", "format": "plain"},
            ),
            search=True,
            row_action="invoke",
            kind_actions=(),
            empty="no commands",
        ),
    ),
    "Model": (
        _v(
            "overlay",
            "overlay",
            "list",
            title="models",
            columns=(
                {
                    "label": "model",
                    "bind": "{spec.provider} / {spec.name} ({spec.wire_id})",
                    "format": "plain",
                },
                {"label": "provider", "bind": "{spec.provider}", "format": "plain"},
                {"label": "type", "bind": "{spec.type}", "format": "plain"},
            ),
            search=True,
            row_action="select",
            kind_actions=(),
            empty="no models configured",
        ),
        _v(
            "status",
            "status",
            "status",
            title="",
            label="model",
            value="{spec.provider} / {spec.name} ({spec.wire_id})",
            tone="neutral",
            slot="segment",
            order=0,
        ),
    ),
    "Profile": (
        _v(
            "overlay",
            "overlay",
            "list",
            title="profiles",
            columns=(
                {"label": "profile", "bind": "{spec.name}", "format": "plain"},
                {"label": "plugins", "bind": "{spec.summary}", "format": "plain"},
            ),
            search=True,
            row_action="select",
            kind_actions=(),
            empty="no profiles installed",
        ),
    ),
    "Provider": (
        _v(
            "overlay",
            "overlay",
            "list",
            title="providers",
            columns=(
                {"label": "name", "bind": "{spec.name}", "format": "plain"},
                {"label": "type", "bind": "{spec.type}", "format": "plain"},
                {"label": "url", "bind": "{spec.url}", "format": "plain"},
                {"label": "secret", "bind": "{spec.secret_name}", "format": "plain"},
                {"label": "layer", "bind": "{spec.layer}", "format": "plain"},
            ),
            search=True,
            row_action="add-model",
            kind_actions=("add-provider",),
            empty="no providers configured",
        ),
    ),
    "SessionUsage": (
        _v(
            "context",
            "status",
            "status",
            title="",
            label="ctx",
            value="{status.last_input_tokens}/{status.context_window}",
            tone="neutral",
            slot="segment",
            order=1,
        ),
        _v(
            "status",
            "status",
            "status",
            title="",
            label="tok",
            value="{status.input_tokens}/{status.output_tokens}",
            tone="neutral",
            slot="segment",
            order=2,
        ),
        _v(
            "inspector",
            "inspector",
            "detail",
            title="usage",
            sections=(
                {
                    "title": "tokens",
                    "fields": (
                        {"label": "input", "bind": "{status.input_tokens}", "format": "tokens"},
                        {"label": "output", "bind": "{status.output_tokens}", "format": "tokens"},
                        {"label": "last input", "bind": "{status.last_input_tokens}", "format": "tokens"},
                        {"label": "peak input", "bind": "{status.peak_input_tokens}", "format": "tokens"},
                        {"label": "context window", "bind": "{status.context_window}", "format": "tokens"},
                        {"label": "headroom", "bind": "{status.headroom}", "format": "tokens"},
                        {"label": "calls", "bind": "{status.calls}", "format": "plain"},
                    ),
                },
            ),
        ),
    ),
    "ToolCall": (
        _v(
            "inline",
            "inline",
            "inline",
            title="",
            role="tool",
            tone="neutral",
            headline="{status.headline}",
            meta="{status.meta}",
            detail="{status.detail}",
            body="{status.body}",
            format="code",
            syntax="{status.syntax}",
            failed="{status.failed}",
            duration="{status.duration}",
        ),
        _v(
            "inspector",
            "inspector",
            "inspector",
            title="{status.headline}",
            fields=(
                {"label": "tool", "bind": "{spec.tool}", "format": "plain"},
                {"label": "call", "bind": "{spec.call}", "format": "plain"},
                {"label": "detail", "bind": "{status.detail}", "format": "plain"},
                {
                    "label": "body",
                    "bind": "{status.body}",
                    "format": "code",
                    "syntax": "{status.syntax}",
                },
            ),
            tables=(),
        ),
    ),
    "Turn": (
        _v(
            "status",
            "status",
            "status",
            title="",
            label="state",
            value="{status.state}",
            tone="neutral",
            slot="segment",
            order=3,
        ),
        _v(
            "inbox",
            "inbox",
            "inbox",
            title="turn failed",
            category="failed",
            summary="{status.error.category}",
            detail="{status.error.text}",
            actions=(),
            when=ViewCondition("status.state", "error"),
        ),
    ),
    "UsageRecord": (
        _v(
            "list",
            "overlay",
            "list",
            title="usage",
            columns=(
                {"label": "call", "bind": "{spec.call}", "format": "plain"},
                {"label": "model", "bind": "{spec.model}", "format": "plain"},
                {"label": "input", "bind": "{spec.input_tokens}", "format": "tokens"},
                {"label": "output", "bind": "{spec.output_tokens}", "format": "tokens"},
                {"label": "time", "bind": "{spec.ts}", "format": "timestamp"},
            ),
            search=False,
            kind_actions=(),
            empty="no usage records",
        ),
        _v(
            "detail",
            "inspector",
            "detail",
            title="usage record",
            sections=(
                {
                    "title": "call",
                    "fields": (
                        {"label": "session", "bind": "{spec.session}", "format": "plain"},
                        {"label": "call", "bind": "{spec.call}", "format": "plain"},
                        {"label": "model", "bind": "{spec.model}", "format": "plain"},
                        {"label": "input", "bind": "{spec.input_tokens}", "format": "tokens"},
                        {"label": "output", "bind": "{spec.output_tokens}", "format": "tokens"},
                        {"label": "time", "bind": "{spec.ts}", "format": "timestamp"},
                    ),
                },
            ),
        ),
    ),
    "Session": (
        _v(
            "list",
            "overlay",
            "list",
            title="sessions",
            columns=(
                {"label": "title", "bind": "{status.title}", "format": "plain"},
                {"label": "updated", "bind": "{status.updated}", "format": "timestamp"},
                {"label": "turns", "bind": "{status.turns}", "format": "plain"},
                {"label": "project", "bind": "{status.project.name}", "format": "plain"},
            ),
            search=True,
            row_action="open",
            kind_actions=("new",),
            empty="no saved sessions",
        ),
    ),
    "Skill": (
        _v(
            "list",
            "overlay",
            "list",
            title="skills",
            columns=(
                {"label": "name", "bind": "{spec.name}", "format": "plain"},
                {"label": "description", "bind": "{spec.description}", "format": "plain"},
                {"label": "source", "bind": "{spec.source_dir}", "format": "plain"},
            ),
            search=True,
            row_action="load",
            kind_actions=("check",),
            empty="no skills",
        ),
    ),
    "Task": (
        _v(
            "inspector",
            "inspector",
            "inspector",
            title="{spec.command}",
            fields=(
                {"label": "state", "bind": "{status.state}", "format": "plain"},
                {"label": "exit code", "bind": "{status.exit_code}", "format": "plain"},
                {"label": "cwd", "bind": "{spec.cwd}", "format": "plain"},
                {"label": "session", "bind": "{spec.session}", "format": "plain"},
                {"label": "started", "bind": "{status.started_at}", "format": "timestamp"},
                {"label": "finished", "bind": "{status.finished_at}", "format": "timestamp"},
                {"label": "log", "bind": "{status.log_tail}", "format": "plain"},
            ),
            tables=(),
        ),
        _v(
            "inbox",
            "inbox",
            "inbox",
            title="task {spec.command}",
            category="decision",
            summary="{status.state}",
            detail="{status.log_tail}",
            actions=("stop",),
            when=ViewCondition("status.state", "running"),
        ),
        _v(
            "inbox-failed",
            "inbox",
            "inbox",
            title="task failed: {spec.command}",
            category="failed",
            summary="{status.log_tail}",
            detail="{status.log_tail}",
            actions=(),
            when=ViewCondition("status.state", "failed"),
        ),
    ),
}

_TUI_ACTIONS: dict[str, dict[str, ActionPresentation]] = {
    "Notice": {"dismiss": _a("dismiss")},
    "Approval": {
        "allow": _a("allow", tone="success", key="approve"),
        "deny": _a("deny", tone="error", key="refuse"),
        "always": _a("always", key="always"),
    },
    "Command": {"invoke": _a("run")},
    "Model": {"select": _a("select"), "set-effort": _a("set effort")},
    "Profile": {"select": _a("select")},
    "Provider": {
        "add-model": _a("add model"),
        "add-provider": _a("add provider"),
    },
    "Session": {
        "open": _a("open"),
        "new": _a("new"),
        "rename": _a("rename"),
        "delete": _a("delete", tone="error"),
    },
    "Skill": {"load": _a("load"), "check": _a("check")},
    "Task": {"stop": _a("stop", tone="error")},
    "Turn": {"cancel": _a("cancel", tone="warning")},
}

TUI_MANIFEST = PresentationManifest(
    views=MappingProxyType(_TUI_VIEWS),
    actions=MappingProxyType({kind: MappingProxyType(table) for kind, table in _TUI_ACTIONS.items()}),
)

__all__ = ["TUI_MANIFEST"]
