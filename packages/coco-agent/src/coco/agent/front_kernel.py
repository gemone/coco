"""The shared, toolkit-neutral front kernel over resource definitions.

A front (TUI, GUI, or an off-process consumer) receives a runtime's resource
definitions, a list snapshot and a watch stream of committed deltas. This
module keeps the front-independent half: per-runtime resource state, the
projection context derived from resources, deterministic view projection with
capability negotiation, runtime-prefixed identity and cross-runtime aggregation
by surface, ViewRef lookup and action-to-intent construction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from coco.api.front import (
    DefinitionFrame,
    FrontSnapshot,
    IntentReplyFrame,
    ResourceEventFrame,
    ResourceSnapshotFrame,
    ViewRefFrame,
)
from coco.api.resources import (
    MISSING,
    IntentReply,
    ProjectedView,
    ProjectionContext,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    ViewRef,
    project,
)
from coco.api.ui import UiCapabilities, UiTone


@dataclass(frozen=True, slots=True)
class KernelView:
    """One projected view tagged with the runtime that produced it.

    The identity is the runtime-prefixed key a multi-runtime front uses to
    address a view, a row or an action without colliding across runtimes.
    """

    runtime: str
    view: ProjectedView

    @property
    def identity(self) -> str:
        return f"{self.runtime}:{self.view.kind}/{self.view.view}"

    @property
    def surface(self) -> str:
        return self.view.surface

    @property
    def data(self) -> Mapping[str, Any]:
        return self.view.data

    @property
    def kind(self) -> str:
        return self.view.kind

    @property
    def name(self) -> str:
        return self.view.name

    @property
    def namespace(self) -> str:
        return self.view.namespace


@dataclass(frozen=True, slots=True)
class AggregatedItem:
    """One row/bin item harvested from a surface view across runtimes."""

    runtime: str
    kind: str
    view: str
    namespace: str
    name: str
    payload: Mapping[str, Any]

    @property
    def identity(self) -> str:
        return f"{self.runtime}:{self.kind}/{self.namespace}/{self.name}/{self.view}"


@dataclass(slots=True)
class _RuntimeState:
    definitions: tuple[ResourceDefinition, ...] = ()
    resources: dict[tuple[str, str, str], Resource] = field(default_factory=dict)
    resource_version: int = 0
    session: str = ""
    project: str = ""
    profile: str = ""
    snapshot: FrontSnapshot | None = None


class FrontKernel:
    """Front-independent resource projection and routing state."""

    def __init__(self, capabilities: UiCapabilities) -> None:
        self.capabilities = capabilities
        self._runtimes: dict[str, _RuntimeState] = {}

    # -- registration and frames --------------------------------------------

    def runtime_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._runtimes))

    def _state(self, runtime: str) -> _RuntimeState:
        state = self._runtimes.get(runtime)
        if state is None:
            state = _RuntimeState()
            self._runtimes[runtime] = state
        return state

    def configure(self, runtime: str, snapshot: FrontSnapshot) -> None:
        """Record a runtime's startup snapshot and advertised definitions."""
        state = self._state(runtime)
        state.snapshot = snapshot
        state.definitions = tuple(snapshot.definitions)
        ref = snapshot.ref
        if ref is not None:
            state.session = ref.session or ""
            state.profile = ref.profile or state.profile
            if ref.project is not None:
                state.project = ref.project.key

    def apply_definitions(self, frame: DefinitionFrame) -> None:
        self._state(frame.runtime).definitions = tuple(frame.definitions)

    def definitions(self, runtime: str) -> tuple[ResourceDefinition, ...]:
        return self._state(runtime).definitions

    def definition(self, runtime: str, kind: str) -> ResourceDefinition | None:
        for definition in self.definitions(runtime):
            if definition.type == kind:
                return definition
        return None

    def apply_snapshot(self, frame: ResourceSnapshotFrame) -> None:
        state = self._state(frame.runtime)
        if frame.since is None:
            state.resources = {}
        for resource in frame.resources:
            state.resources[self._key(resource)] = resource
            state.resource_version = max(
                state.resource_version, resource.metadata.resource_version
            )
        state.resource_version = max(state.resource_version, frame.resource_version)

    def apply_event(self, frame: ResourceEventFrame) -> ResourceEvent:
        self.apply_resource_event(frame.runtime, frame.event)
        return frame.event

    def apply_resource_event(self, runtime: str, event: ResourceEvent) -> None:
        state = self._state(runtime)
        resource = event.resource
        key = self._key(resource)
        if event.op == "deleted":
            state.resources.pop(key, None)
        else:
            state.resources[key] = resource
        state.resource_version = max(state.resource_version, event.resource_version)

    @staticmethod
    def _key(resource: Resource) -> tuple[str, str, str]:
        return (
            resource.kind,
            resource.metadata.namespace,
            resource.metadata.name,
        )

    def resources(self, runtime: str) -> tuple[Resource, ...]:
        return tuple(
            sorted(
                self._state(runtime).resources.values(),
                key=lambda resource: (
                    resource.kind,
                    resource.metadata.namespace,
                    resource.metadata.name,
                ),
            )
        )

    def resource(
        self, runtime: str, kind: str, namespace: str, name: str
    ) -> Resource | None:
        return self._state(runtime).resources.get((kind, namespace, name))

    def resource_version(self, runtime: str) -> int:
        return self._state(runtime).resource_version

    def set_session(self, runtime: str, session: str | None) -> None:
        self._state(runtime).session = session or ""

    def set_profile(self, runtime: str, profile: str) -> None:
        self._state(runtime).profile = profile

    # -- projection contexts -------------------------------------------------

    def context(self, runtime: str) -> ProjectionContext:
        """The projection context read from runtime resources.

        The current session is the runtime's attached session; the current
        model comes from that session's ``Session.status.model``; the current
        profile comes from the ``Profile`` resource whose status marks it.
        """
        state = self._state(runtime)
        session = state.session
        model = ""
        profile = state.profile
        for resource in state.resources.values():
            definition = self.definition(runtime, resource.kind)
            if definition is None:
                continue
            if definition.kind == "Session":
                if not session or resource.metadata.name == session:
                    candidate = resource.status.get("model")
                    if isinstance(candidate, str) and candidate:
                        model = candidate
            elif (
                definition.kind == "Profile"
                and resource.status.get("current") is True
            ):
                candidate = resource.spec.get("name") or resource.metadata.name
                if isinstance(candidate, str) and candidate:
                    profile = candidate
        return ProjectionContext(session=session, model=model, profile=profile)

    # -- projection and aggregation -----------------------------------------

    def project_runtime(
        self,
        runtime: str,
        *,
        surface: str | None = None,
        kind: str | None = None,
        namespace: str | None = None,
    ) -> tuple[ProjectedView, ...]:
        state = self._state(runtime)
        context = self.context(runtime)
        resources = list(state.resources.values())
        views: list[ProjectedView] = []
        for definition in state.definitions:
            if kind is not None and definition.type != kind:
                continue
            selected = [
                resource
                for resource in resources
                if resource.kind == definition.type
                and (namespace is None or resource.metadata.namespace == namespace)
            ]
            for view in project(definition, selected, self.capabilities, context):
                if surface is not None and view.surface != surface:
                    continue
                views.append(view)
        return tuple(views)

    def views(
        self,
        *,
        runtime: str | None = None,
        surface: str | None = None,
        kind: str | None = None,
        namespace: str | None = None,
    ) -> tuple[KernelView, ...]:
        runtimes = (
            (runtime,)
            if runtime is not None
            else self.runtime_ids()
        )
        out: list[KernelView] = [
            KernelView(runtime=runtime_id, view=view)
            for runtime_id in runtimes
            for view in self.project_runtime(
                runtime_id, surface=surface, kind=kind, namespace=namespace
            )
        ]
        return tuple(out)

    def aggregate(self, surface: str, *, runtime: str | None = None) -> tuple[KernelView, ...]:
        """All views declaring one surface, across runtimes, runtime-prefixed."""
        return self.views(runtime=runtime, surface=surface)

    def items(self, surface: str) -> tuple[AggregatedItem, ...]:
        """Harvest rows or per-resource views of one surface across runtimes.

        Collection views contribute their rows; per-resource views contribute
        one item per projected resource. Each item carries its runtime-prefixed
        identity, so inbox, inspector and status-bar aggregation never needs a
        dedicated kind.
        """
        found: list[AggregatedItem] = []
        for kernel_view in self.aggregate(surface):
            view = kernel_view.view
            if view.component == "list":
                for row in view.data.get("rows", ()):
                    name = str(row.get("name", ""))
                    namespace = str(row.get("namespace", ""))
                    found.append(
                        AggregatedItem(
                            runtime=kernel_view.runtime,
                            kind=view.kind,
                            view=view.view,
                            namespace=namespace,
                            name=name,
                            payload=dict(row),
                        )
                    )
            else:
                found.append(
                    AggregatedItem(
                        runtime=kernel_view.runtime,
                        kind=view.kind,
                        view=view.view,
                        namespace=view.namespace,
                        name=view.name,
                        payload=dict(view.data),
                    )
                )
        found.sort(key=lambda item: (item.runtime, item.kind, item.view, item.namespace, item.name))
        return tuple(found)

    def find_view(
        self,
        runtime: str,
        kind: str,
        view_name: str,
        namespace: str = "",
        name: str = "",
    ) -> KernelView | None:
        for kernel_view in self.views(runtime=runtime, kind=kind):
            view = kernel_view.view
            if view.view != view_name:
                continue
            if namespace and view.namespace != namespace:
                continue
            if name and view.name != name:
                continue
            return kernel_view
        return None

    def resolve_view_ref(self, frame: ViewRefFrame) -> KernelView | None:
        ref = frame.view
        return self.find_view(
            frame.runtime, ref.kind, ref.view, ref.namespace, ref.name
        )

    # -- actions -------------------------------------------------------------

    def action_spec(
        self, runtime: str, kind: str, action: str
    ) -> Mapping[str, Any] | None:
        definition = self.definition(runtime, kind)
        if definition is None:
            return None
        found = definition.action(action)
        if found is None:
            return None
        return {
            "name": found.name,
            "label": found.label or found.name,
            "tone": found.tone,
            "key": found.key,
            "kind_level": found.kind_level,
            "input": found.input,
        }

    def action_form(
        self,
        runtime: str,
        kind: str,
        action: str,
        *,
        namespace: str,
        name: str,
    ) -> KernelView | None:
        """Project an action's input schema as a generic ``form`` view.

        The form fields come from the definition's closed field vocabulary:
        name, type, required and secret mask, with no function-specific
        widget anywhere in the front.
        """
        definition = self.definition(runtime, kind)
        if definition is None:
            return None
        found = definition.action(action)
        if found is None:
            return None
        fields_out: list[dict[str, Any]] = []
        for item in found.input:
            descriptor: dict[str, Any] = {
                "name": item.name,
                "label": item.name,
                "type": item.type,
                "placeholder": "",
                "secret": item.type == "secret",
                "required": item.required,
            }
            if item.default is not MISSING:
                descriptor["default"] = item.default
            if item.values:
                descriptor["options"] = tuple(item.values)
            fields_out.append(descriptor)
        data: dict[str, Any] = {
            "kind": kind,
            "view": f"action-{action}",
            "namespace": namespace,
            "name": name,
            "fields": tuple(fields_out),
            "body": "",
            "submit_action": {
                "name": found.name,
                "label": found.label or found.name,
                "tone": found.tone,
                "key": found.key,
                "kind_level": found.kind_level,
                "input": tuple(item.name for item in found.input),
            },
        }
        view = ProjectedView(
            kind=kind,
            view=f"action-{action}",
            surface="overlay",
            component="form",
            namespace=namespace,
            name=name,
            title=found.label or found.name,
            data=data,
            context=self.context(runtime),
        )
        return KernelView(runtime=runtime, view=view)

    def intent_for(
        self,
        *,
        runtime: str,
        kind: str,
        action: str,
        namespace: str = "",
        name: str = "",
        args: Mapping[str, Any] | None = None,
        resource_version: int | None = None,
        request_id: str = "",
    ) -> ResourceIntent:
        """Build the intent a front sends back for one view action."""
        return ResourceIntent(
            op="action",
            kind=kind,
            namespace=namespace,
            name=name,
            action=action,
            args=dict(args or {}),
            resource_version=resource_version,
            request_id=request_id,
        )

    def intent_for_view(
        self,
        kernel_view: KernelView,
        action: str,
        *,
        name: str | None = None,
        namespace: str | None = None,
        args: Mapping[str, Any] | None = None,
    ) -> ResourceIntent:
        view = kernel_view.view
        return self.intent_for(
            runtime=kernel_view.runtime,
            kind=view.kind,
            action=action,
            namespace=view.namespace if namespace is None else namespace,
            name=view.name if name is None else name,
            args=args,
        )

    @staticmethod
    def reply_error(reply: IntentReply) -> str:
        return reply.error or "the action was refused"

    def reply_frame(self, runtime: str, reply: IntentReply) -> IntentReplyFrame:
        return IntentReplyFrame(runtime=runtime, reply=reply)

    def runtime_of(self, frame: Any) -> str:
        return str(getattr(frame, "runtime", ""))


def action_hint(action: Mapping[str, Any], keys: Mapping[str, str]) -> str:
    """The action button's label with its configured chord hint, if any.

    ``action`` is the mapping a projected view carries (``label``, ``key``).
    ``keys`` maps keymap action names to chords; an empty key or an absent
    binding leaves the label bare, and a label already carrying a hint is not
    decorated twice.
    """
    label = str(action.get("label") or action.get("name") or "")
    key = str(action.get("key") or "")
    if not key or "(" in label:
        return label
    chord = keys.get(key, "")
    return f"{label} ({chord})" if chord else label


def node_fallback_text(node: Any) -> str:
    """Plain-text fallback of a UI node, preserving tone when known."""
    fallback = getattr(node, "fallback", None)
    if callable(fallback):
        try:
            return str(fallback())
        except Exception:
            pass
    return str(node)


def tone_of(node: Any) -> UiTone:
    tone = getattr(node, "tone", "neutral")
    if tone in ("neutral", "accent", "success", "warning", "error", "muted"):
        return tone
    return "neutral"


__all__ = [
    "AggregatedItem",
    "DefinitionFrame",
    "FrontKernel",
    "IntentReply",
    "KernelView",
    "ResourceEventFrame",
    "ResourceSnapshotFrame",
    "ViewRef",
    "ViewRefFrame",
    "action_hint",
    "node_fallback_text",
    "tone_of",
]
