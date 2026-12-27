"""The shared, toolkit-neutral UI state kernel over resource definitions.

A UI receives a runtime's field-only resource definitions, list snapshots and
watch deltas. This module keeps per-runtime resource state, the projection
context derived from resources, UI-side view projection through the front's
own :class:`PresentationManifest`, runtime-prefixed aggregation and
action-to-intent construction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from coco.agent.presentation import (
    MISSING,
    PresentationManifest,
    ProjectedView,
    ProjectionContext,
    action_presentation,
    project,
)
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.api.front import (
    DefinitionFrame,
    FrontSnapshot,
    IntentReplyFrame,
    ResourceEventFrame,
    ResourceSnapshotFrame,
)
from coco.api.resources import (
    IntentReply,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
)


@dataclass(frozen=True, slots=True)
class KernelView:
    """One projected view tagged with the runtime that produced it."""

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
    run_model: str | None = None
    snapshot: FrontSnapshot | None = None


class FrontKernel:
    """UI-side resource state, manifest projection and routing."""

    def __init__(self, manifest: PresentationManifest | None = None) -> None:
        self.manifest = manifest or TUI_MANIFEST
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

    def set_model(self, runtime: str, model: str | None) -> None:
        """Record the run's selected model reported by the driver.

        ``None`` records that the run has no selection; an unset value keeps
        the session resource's model in effect.
        """
        self._state(runtime).run_model = "" if model is None else model

    # -- projection contexts -------------------------------------------------

    def context(self, runtime: str) -> ProjectionContext:
        """The projection context read from runtime resources.

        A run-level model reported by the driver (``set_model``) wins when it
        names a projected ``Model`` resource; an explicit ``None`` clears the
        model. Otherwise the active ``Session`` resource's model applies.
        """
        state = self._state(runtime)
        session = state.session
        session_model = ""
        run_model = state.run_model
        run_model_known = False
        profile = state.profile
        for resource in state.resources.values():
            definition = self.definition(runtime, resource.kind)
            if definition is None:
                continue
            if definition.kind == "Session":
                if not session or resource.metadata.name == session:
                    candidate = resource.status.get("model")
                    if isinstance(candidate, str) and candidate:
                        session_model = candidate
            elif definition.kind == "Model":
                if run_model and resource.metadata.name == run_model:
                    run_model_known = True
            elif (
                definition.kind == "Profile"
                and resource.status.get("current") is True
            ):
                candidate = resource.spec.get("name") or resource.metadata.name
                if isinstance(candidate, str) and candidate:
                    profile = candidate
        if run_model == "":
            model = ""
        elif run_model and run_model_known:
            model = run_model
        else:
            model = session_model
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
            for view in project(self.manifest, definition, selected, context):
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
        runtimes = (runtime,) if runtime is not None else self.runtime_ids()
        return tuple(
            KernelView(runtime=runtime_id, view=view)
            for runtime_id in runtimes
            for view in self.project_runtime(
                runtime_id, surface=surface, kind=kind, namespace=namespace
            )
        )

    def aggregate(
        self, surface: str, *, runtime: str | None = None
    ) -> tuple[KernelView, ...]:
        """All views declaring one surface, across runtimes, runtime-prefixed."""
        return self.views(runtime=runtime, surface=surface)

    def items(self, surface: str) -> tuple[AggregatedItem, ...]:
        """Harvest rows or per-resource views of one surface across runtimes."""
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
        found.sort(
            key=lambda item: (
                item.runtime,
                item.kind,
                item.view,
                item.namespace,
                item.name,
            )
        )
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

    # -- actions -------------------------------------------------------------

    def action_spec(
        self, runtime: str, kind: str, action: str
    ) -> Mapping[str, Any] | None:
        definition = self.definition(runtime, kind)
        if definition is None:
            return None
        return action_presentation(self.manifest, definition, action)

    def action_form(
        self,
        runtime: str,
        kind: str,
        action: str,
        *,
        namespace: str,
        name: str,
    ) -> KernelView | None:
        """Build a generic form view from an action's input schema."""
        definition = self.definition(runtime, kind)
        if definition is None:
            return None
        found = definition.action(action)
        if found is None:
            return None
        presentation = action_presentation(self.manifest, definition, action)
        if presentation is None:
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
        label = str(presentation.get("label") or found.name)
        data: dict[str, Any] = {
            "kind": kind,
            "view": f"action-{action}",
            "namespace": namespace,
            "name": name,
            "fields": tuple(fields_out),
            "body": "",
            "submit_action": presentation,
        }
        view = ProjectedView(
            kind=kind,
            view=f"action-{action}",
            surface="overlay",
            component="form",
            namespace=namespace,
            name=name,
            title=label,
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
        """Build the intent a UI sends back for one action."""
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
    """The action button's label with its configured chord hint, if any."""
    label = str(action.get("label") or action.get("name") or "")
    key = str(action.get("key") or "")
    if not key or "(" in label:
        return label
    chord = keys.get(key, "")
    return f"{label} ({chord})" if chord else label


__all__ = [
    "AggregatedItem",
    "DefinitionFrame",
    "FrontKernel",
    "IntentReply",
    "KernelView",
    "ResourceEventFrame",
    "ResourceSnapshotFrame",
    "action_hint",
]
