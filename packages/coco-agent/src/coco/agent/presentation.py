"""UI-side presentation definitions and projection over plain resources.

Every front owns its own :class:`PresentationManifest` mapping resource kinds
to views, layouts, labels and formatting. The runtime knows none of this: the
UI process receives field schemas, resource instances and action results over
the runtime protocol and projects them locally into :class:`ProjectedView`
values its renderers consume.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from coco.api.resources import (
    MISSING,
    ActionSpec,
    CommandResult,
    ObjectMeta,
    Resource,
    ResourceDefinition,
)

Surface = Literal["bar", "overlay", "inline", "toast", "status", "inspector", "inbox"]
Component = Literal[
    "list", "form", "detail", "bar", "inline", "status", "inspector", "inbox"
]
ViewFormat = Literal[
    "plain",
    "markdown",
    "code",
    "diff",
    "timestamp",
    "duration",
    "bytes",
    "tokens",
]
Tone = Literal["neutral", "accent", "success", "warning", "error", "muted"]

TONES: tuple[str, ...] = ("neutral", "accent", "success", "warning", "error", "muted")
SCALAR_FORMATS: tuple[str, ...] = ("plain", "timestamp", "duration", "bytes", "tokens")
BODY_FORMATS: tuple[str, ...] = ("plain", "markdown", "code", "diff")
FORMATS: tuple[str, ...] = (
    "plain",
    "markdown",
    "code",
    "diff",
    "timestamp",
    "duration",
    "bytes",
    "tokens",
)


@dataclass(frozen=True, slots=True)
class ViewCondition:
    """A single-path condition evaluated against a resource."""

    path: str
    equals: Any = MISSING


@dataclass(frozen=True, slots=True)
class ViewSpec:
    """One UI-side view definition for a resource kind."""

    name: str
    surface: Surface
    component: Component
    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def title(self) -> str:
        value = self.config.get("title", "")
        return value if isinstance(value, str) else ""

    @property
    def when(self) -> ViewCondition | None:
        value = self.config.get("when")
        return value if isinstance(value, ViewCondition) else None


@dataclass(frozen=True, slots=True)
class ActionPresentation:
    """How one UI presents a resource action."""

    label: str = ""
    tone: Tone = "neutral"
    key: str = ""


@dataclass(frozen=True, slots=True)
class PresentationManifest:
    """A UI distribution's presentation declarations.

    Keys are resource full types or local kinds; a full-type entry wins over a
    local-kind fallback so two plugins may reuse a local kind name.
    """

    views: Mapping[str, tuple[ViewSpec, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    actions: Mapping[str, Mapping[str, ActionPresentation]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def views_for(self, kind: str) -> tuple[ViewSpec, ...]:
        if kind in self.views:
            return tuple(self.views[kind])
        local = kind.rsplit("/", 1)[-1]
        return tuple(self.views.get(local, ()))

    def action_for(self, kind: str, action: str) -> ActionPresentation:
        table = self._table(self.actions, kind)
        found = table.get(action)
        if found is not None:
            return found
        # A kind may present an action without a kind-specific entry.
        return ActionPresentation(label=action, tone="neutral", key="")

    @staticmethod
    def _table(
        mapping: Mapping[str, Mapping[str, ActionPresentation]], kind: str
    ) -> Mapping[str, ActionPresentation]:
        if kind in mapping:
            return mapping[kind]
        local = kind.rsplit("/", 1)[-1]
        return mapping.get(local, {})


@dataclass(frozen=True, slots=True)
class ProjectionContext:
    """UI-side context used while projecting views across runtimes."""

    session: str = ""
    model: str = ""
    profile: str = ""


@dataclass(frozen=True, slots=True)
class ProjectedView:
    """One view value projected by a UI from plain resources."""

    kind: str
    view: str
    surface: Surface
    component: Component
    namespace: str
    name: str
    title: str
    data: Mapping[str, Any]
    context: ProjectionContext = field(default_factory=ProjectionContext)

    @property
    def payload(self) -> Mapping[str, Any]:
        return self.data


_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
_PATH = re.compile(r"^(?:spec|status)(?:\.[A-Za-z_][A-Za-z0-9_-]*)+$")
_EMPTY_META = ObjectMeta()
_EMPTY_RESOURCE = Resource(kind="", metadata=_EMPTY_META)


def binding_paths(template: Any) -> tuple[str, ...]:
    if not isinstance(template, str):
        return ()
    return tuple(match.group(1).strip() for match in _PLACEHOLDER.finditer(template))


def _lookup(source: Mapping[str, Any], subpath: str) -> Any:
    current: Any = source
    for segment in subpath.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return None
        current = current[segment]
    return current


def validate_binding_path(path: str) -> tuple[str, str]:
    """Validate and split ``spec.a.b`` / ``status.a`` into (root, subpath)."""
    if _PATH.fullmatch(path) is None:
        raise ValueError(
            f"binding path {path!r} must start with spec. or status. and use mapping keys"
        )
    root, _, rest = path.partition(".")
    return root, rest


def _lookup_resource(resource: Resource, path: str) -> Any:
    root, subpath = validate_binding_path(path)
    source = resource.spec if root == "spec" else resource.status
    return _lookup(source, subpath)


def _value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(_value_text(item) for item in value)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def bind_value(template: Any, resource: Resource) -> Any:
    """Resolve a ``{spec.x}`` / ``{status.x}`` template against one resource."""
    if not isinstance(template, str):
        return template
    paths = binding_paths(template)
    if not paths:
        return template
    exact = _PLACEHOLDER.fullmatch(template)
    if exact is not None:
        return _lookup_resource(resource, exact.group(1).strip())
    return _PLACEHOLDER.sub(
        lambda match: _value_text(_lookup_resource(resource, match.group(1).strip())),
        template,
    )


def _resolve_text(value: Any, resource: Resource) -> Any:
    if isinstance(value, str):
        if binding_paths(value):
            return bind_value(value, resource)
        return value
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _resolve_text(item, resource) for key, item in value.items()}
        )
    if isinstance(value, tuple):
        return tuple(_resolve_text(item, resource) for item in value)
    return value


def _resolve_format(raw: Any, resource: Resource) -> str:
    value = _resolve_text(raw, resource)
    if not isinstance(value, str):
        return "plain"
    return value or "plain"


def _resolve_tone(raw: Any, resource: Resource, *, default: str = "neutral") -> str:
    value = _resolve_text(raw, resource)
    if isinstance(value, bool):
        return "accent" if value else "muted"
    text = str(value or default)
    if text == "info":
        return "accent"
    return text if text in TONES else default


def evaluate_condition(condition: ViewCondition | None, resource: Resource) -> bool:
    if condition is None:
        return True
    value = _lookup_resource(resource, condition.path)
    if condition.equals is MISSING:
        return bool(value)
    return value == condition.equals


def _action_ref(
    definition: ResourceDefinition,
    manifest: PresentationManifest,
    name: str,
) -> Mapping[str, Any]:
    action: ActionSpec | None = definition.action(name)
    presentation = manifest.action_for(definition.type, name)
    return MappingProxyType(
        {
            "name": name,
            "label": presentation.label or name,
            "tone": presentation.tone,
            "key": presentation.key,
            "kind_level": bool(action.kind_level) if action is not None else False,
            "input": tuple(item.name for item in action.input) if action is not None else (),
        }
    )


def _project_field(raw: Mapping[str, Any], resource: Resource) -> Mapping[str, Any]:
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key in ("bind", "when"):
            continue
        out[key] = _resolve_text(value, resource)
    fmt = _resolve_format(raw.get("format", "plain"), resource)
    out["format"] = fmt
    bind = raw.get("bind")
    if bind is not None:
        out["value"] = bind_value(bind, resource)
    elif "value" in raw:
        out["value"] = _resolve_text(raw["value"], resource)
    if "tone" in out:
        out["tone"] = _resolve_tone(out["tone"], resource, default="neutral")
    return MappingProxyType(out)


def _is_current(
    resource: Resource, kind: str, context: ProjectionContext
) -> bool:
    current = resource.status.get("current")
    if isinstance(current, bool):
        return current
    if kind == "Model":
        return bool(context.model and resource.metadata.name == context.model)
    if kind == "Profile":
        return bool(
            context.profile
            and (
                resource.metadata.name == context.profile
                or current == context.profile
            )
        )
    if kind == "Session":
        return bool(
            context.session and resource.metadata.name == context.session
        )
    return False


def _project_list(
    definition: ResourceDefinition,
    manifest: PresentationManifest,
    view: ViewSpec,
    resources: Sequence[Resource],
    context: ProjectionContext,
) -> ProjectedView:
    config = view.config
    condition = view.when
    matched = [item for item in resources if evaluate_condition(condition, item)]
    columns = tuple(config.get("columns", ()))
    rows: list[Mapping[str, Any]] = []
    for resource in matched:
        cells = tuple(_project_field(column, resource) for column in columns)
        values = {
            str(column.get("label", "")): cell.get("value")
            for column, cell in zip(columns, cells, strict=True)
        }
        rows.append(
            MappingProxyType(
                {
                    "namespace": resource.metadata.namespace,
                    "name": resource.metadata.name,
                    "uid": resource.metadata.uid,
                    "resource_version": resource.metadata.resource_version,
                    "generation": resource.metadata.generation,
                    "cells": cells,
                    "values": MappingProxyType(values),
                    "spec": resource.spec,
                    "status": resource.status,
                    "current": _is_current(resource, definition.kind, context),
                }
            )
        )
    namespace = ""
    namespaces = {row["namespace"] for row in rows}
    if len(namespaces) == 1:
        namespace = next(iter(namespaces))
    sample = resources[0] if resources else _EMPTY_RESOURCE
    kind_actions = tuple(
        _action_ref(definition, manifest, name)
        for name in config.get("kind_actions", ())
    )
    row_action = config.get("row_action")
    row_action_ref = (
        _action_ref(definition, manifest, row_action) if row_action else None
    )
    row_actions = tuple(
        _action_ref(definition, manifest, name)
        for name in config.get("row_actions", ())
    )
    if not row_actions and row_action_ref is not None:
        row_actions = (row_action_ref,)
    elif row_action_ref is not None and not any(
        item["name"] == row_action for item in row_actions
    ):
        row_actions = (row_action_ref, *row_actions)
    title = _resolve_text(config.get("title", ""), sample)
    data = MappingProxyType(
        {
            "title": title if isinstance(title, str) else "",
            "columns": tuple(
                MappingProxyType(
                    {
                        key: (
                            value
                            if key in ("bind", "format")
                            else _resolve_text(value, sample)
                        )
                        for key, value in column.items()
                    }
                )
                for column in columns
            ),
            "rows": tuple(rows),
            "search": bool(config.get("search", False)),
            "row_action": row_action_ref,
            "row_actions": row_actions,
            "kind_actions": kind_actions,
            "actions": kind_actions,
            "empty": config.get("empty", ""),
            "kind": definition.type,
            "view": view.name,
        }
    )
    return ProjectedView(
        kind=definition.type,
        view=view.name,
        surface=view.surface,
        component=view.component,
        namespace=namespace,
        name="",
        title=title if isinstance(title, str) else "",
        data=data,
        context=context,
    )


def _project_one(
    definition: ResourceDefinition,
    manifest: PresentationManifest,
    view: ViewSpec,
    resource: Resource,
    context: ProjectionContext,
) -> ProjectedView:
    config = view.config
    data: dict[str, Any] = {
        "kind": definition.type,
        "view": view.name,
        "namespace": resource.metadata.namespace,
        "name": resource.metadata.name,
        "uid": resource.metadata.uid,
        "resource_version": resource.metadata.resource_version,
        "generation": resource.metadata.generation,
        "spec": resource.spec,
        "status": resource.status,
    }
    component = view.component
    if component == "form":
        data["fields"] = tuple(
            _project_field(item, resource) for item in config.get("fields", ())
        )
        data["body"] = _resolve_text(config.get("body", ""), resource)
        submit = config.get("submit_action")
        data["submit_action"] = (
            _action_ref(definition, manifest, submit) if submit else None
        )
    elif component == "detail":
        sections = [
            MappingProxyType(
                {
                    "title": _resolve_text(section.get("title", ""), resource),
                    "fields": tuple(
                        _project_field(item, resource)
                        for item in section.get("fields", ())
                    ),
                }
            )
            for section in config.get("sections", ())
        ]
        data["sections"] = tuple(sections)
    elif component == "bar":
        data["question"] = _resolve_text(config.get("question", ""), resource)
        data["body"] = _resolve_text(config.get("body", ""), resource)
        data["actions"] = tuple(
            _action_ref(definition, manifest, item)
            if isinstance(item, str)
            else MappingProxyType(dict(item))
            for item in config.get("actions", ())
        )
    elif component == "inline":
        for key in ("role",):
            data[key] = _resolve_text(config.get(key, ""), resource)
        data["tone"] = _resolve_tone(config.get("tone", "neutral"), resource)
        for key in ("headline", "meta", "detail", "syntax"):
            data[key] = _resolve_text(config.get(key, ""), resource)
        body_raw = config.get("body")
        if body_raw is not None:
            data["body"] = _resolve_text(body_raw, resource)
            data["format"] = _resolve_format(config.get("format", "plain"), resource)
        else:
            data["body"] = None
            data["format"] = "plain"
        for key in ("failed", "duration"):
            value = config.get(key)
            data[key] = _resolve_text(value, resource) if value is not None else None
        if data["failed"] is None:
            data["failed"] = False
    elif component == "status":
        data["label"] = _resolve_text(config.get("label", ""), resource)
        data["value"] = _resolve_text(config.get("value", ""), resource)
        data["tone"] = _resolve_tone(config.get("tone", "neutral"), resource)
        data["slot"] = _resolve_text(config.get("slot", "segment"), resource)
        order_raw = config.get("order", 0)
        if isinstance(order_raw, Mapping):
            order_raw = order_raw.get(resource.metadata.name, 99)
        data["order"] = _resolve_text(order_raw, resource)
    elif component == "inspector":
        data["fields"] = tuple(
            _project_field(item, resource) for item in config.get("fields", ())
        )
        data["tables"] = tuple(
            _resolve_text(item, resource) for item in config.get("tables", ())
        )
    elif component == "inbox":
        for key in ("category", "title", "summary", "detail"):
            data[key] = _resolve_text(config.get(key, ""), resource)
        actions = config.get("actions", ())
        data["actions"] = tuple(
            _action_ref(definition, manifest, item)
            if isinstance(item, str)
            else MappingProxyType(dict(item))
            for item in actions
        )
    else:
        for key, value in config.items():
            data[key] = _resolve_text(value, resource)
    title = _resolve_text(config.get("title", ""), resource)
    return ProjectedView(
        kind=definition.type,
        view=view.name,
        surface=view.surface,
        component=view.component,
        namespace=resource.metadata.namespace,
        name=resource.metadata.name,
        title=title if isinstance(title, str) else "",
        data=MappingProxyType(data),
        context=context,
    )


def project(
    manifest: PresentationManifest,
    definition: ResourceDefinition,
    resources: Iterable[Resource],
    context: ProjectionContext | None = None,
) -> tuple[ProjectedView, ...]:
    """Project one UI manifest's views over plain resources deterministically."""
    context = context or ProjectionContext()
    ordered = sorted(
        resources,
        key=lambda item: (item.metadata.namespace, item.metadata.name),
    )
    output: list[ProjectedView] = []
    for view in manifest.views_for(definition.type):
        if view.component == "list":
            output.append(
                _project_list(definition, manifest, view, ordered, context)
            )
            continue
        condition = view.when
        for resource in ordered:
            if not evaluate_condition(condition, resource):
                continue
            output.append(
                _project_one(definition, manifest, view, resource, context)
            )
    return tuple(output)


def result_message(result: Any) -> str:
    """The UI-side text a front shows for a successful action's domain result."""
    if isinstance(result, CommandResult):
        return result.text
    if isinstance(result, str):
        return result
    if isinstance(result, Mapping):
        if isinstance(result.get("message"), str):
            return str(result["message"])
        return ""
    return ""


def result_tone(result: Any) -> str:
    """The semantic tone for a successful action's domain result.

    ``CommandResult.level`` is domain data; each UI maps it onto its own tone
    vocabulary here so a warning or error result is not shown as plain info.
    """
    if isinstance(result, CommandResult):
        level = str(result.level)
    elif isinstance(result, Mapping):
        level = str(result.get("level", "info"))
    else:
        level = "info"
    if level == "warning":
        return "warning"
    if level == "error":
        return "error"
    return "accent"


def action_presentation(
    manifest: PresentationManifest,
    definition: ResourceDefinition,
    action: str,
) -> Mapping[str, Any] | None:
    """The UI-side action descriptor combining manifest and schema metadata."""
    found = definition.action(action)
    if found is None:
        return None
    return _action_ref(definition, manifest, action)


def _v(name: str, surface: str, component: str, **config: Any) -> ViewSpec:
    return ViewSpec(
        name=name,
        surface=surface,  # type: ignore[arg-type]
        component=component,  # type: ignore[arg-type]
        config=MappingProxyType(config),
    )


def _a(label: str, *, tone: str = "neutral", key: str = "") -> ActionPresentation:
    return ActionPresentation(label=label, tone=tone, key=key)  # type: ignore[arg-type]


_COMMON_VIEWS: dict[str, tuple[ViewSpec, ...]] = {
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
            row_actions=("select", "set-effort"),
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
            "retrying",
            "status",
            "status",
            title="",
            label="state",
            value="retrying · {status.retry.reason} · #{status.retry.attempt}",
            tone="warning",
            slot="segment",
            order=3,
            when=ViewCondition("status.state", "retrying"),
        ),
        _v(
            "failed",
            "status",
            "status",
            title="",
            label="state",
            value="error · {status.error.category}",
            tone="error",
            slot="segment",
            order=3,
            when=ViewCondition("status.state", "error"),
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
            row_actions=("open", "rename", "delete"),
            kind_actions=("new",),
            empty="no saved sessions",
        ),
        _v(
            "compacting",
            "status",
            "status",
            title="",
            label="compacting",
            value="on",
            tone="warning",
            slot="badge",
            order=9,
            when=ViewCondition("status.compacting", True),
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


#: The view declarations every front shares: kind -> (views...). Read-only;
#: each manifest wraps a fresh mapping proxy over it so no front mutates it.
COMMON_VIEWS: Mapping[str, tuple[ViewSpec, ...]] = MappingProxyType(_COMMON_VIEWS)


_COMMON_ACTIONS: dict[str, dict[str, ActionPresentation]] = {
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
        "fork": _a("fork"),
    },
    "Skill": {"load": _a("load"), "check": _a("check")},
    "Task": {"stop": _a("stop", tone="error", key="stop_task")},
    "Turn": {"cancel": _a("cancel", tone="warning")},
}

#: The action declarations every front shares, immutable at both levels; each
#: manifest wraps its own fresh mapping proxies so no front mutates this table.
COMMON_ACTIONS: Mapping[str, Mapping[str, ActionPresentation]] = MappingProxyType(
    {kind: MappingProxyType(table) for kind, table in _COMMON_ACTIONS.items()}
)


__all__ = [
    "BODY_FORMATS",
    "COMMON_ACTIONS",
    "COMMON_VIEWS",
    "FORMATS",
    "SCALAR_FORMATS",
    "TONES",
    "ActionPresentation",
    "Component",
    "PresentationManifest",
    "ProjectedView",
    "ProjectionContext",
    "Surface",
    "Tone",
    "ViewCondition",
    "ViewFormat",
    "ViewSpec",
    "action_presentation",
    "bind_value",
    "binding_paths",
    "evaluate_condition",
    "project",
    "result_message",
    "result_tone",
    "validate_binding_path",
]
