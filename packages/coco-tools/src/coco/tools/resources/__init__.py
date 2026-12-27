"""The ``tools/Task`` resource controller.

Background tasks belong to the tools plugin's task service: the service stays
the authority for processes and logs, and this controller projects each task
into an assembly-scoped ephemeral ``Task`` resource and routes ``stop`` back to
the service.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol

from coco.api.errors import ActionRejected, ResourceConflict
from coco.api.resources import ActionResult, ReconcileApi, Resource, ResourceIntent, ResourceRef
from coco.api.tasks import TaskInfo

if TYPE_CHECKING:
    from coco.api.context import Context


class TaskSource(Protocol):
    """The slice of the background-task service the controller reads."""

    def get(self, task_id: str) -> TaskInfo | None: ...

    def logs(self, task_id: str, tail: int | None = None) -> str: ...

    def stop(self, task_id: str) -> bool: ...


def _log_tail(source: TaskSource, task_id: str, lines: int = 20) -> str:
    try:
        text = source.logs(task_id, tail=lines)
    except Exception:
        return ""
    if not text:
        return ""
    # Resource status is display data; keep the tail bounded.
    return text[-4000:]


def _status_for(source: TaskSource, info: TaskInfo) -> dict[str, Any]:
    return {
        "state": info.state,
        "exit_code": info.exit_code,
        "started_at": info.started_at or None,
        "finished_at": info.finished_at,
        "log_tail": _log_tail(source, info.id),
    }


class TaskController:
    """Project background tasks and handle the ``stop`` action."""

    def __init__(self, ctx: Context, kind: str, source: TaskSource) -> None:
        self._ctx = ctx
        self._kind = kind
        self._source = source
        self._status: dict[str, dict[str, Any]] = {}
        self._created: set[str] = set()

    @property
    def kind(self) -> str:
        return self._kind

    async def handle_event(self, info: TaskInfo) -> None:
        """Project one task event's task into a resource and refresh status."""
        name = info.id
        status = _status_for(self._source, info)
        self._status[name] = status
        if name not in self._created:
            reply = await self._ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind=self._kind,
                    name=name,
                    spec={
                        "command": info.command,
                        "cwd": info.cwd,
                        "session": info.session,
                    },
                )
            )
            if reply.ok:
                self._created.add(name)
            else:
                # A pre-existing resource (for example a replayed event) can
                # still be refreshed through its own snapshot.
                existing, _ = self._ctx.resources.list(self._kind, namespace="")
                if any(resource.metadata.name == name for resource in existing):
                    self._created.add(name)
        if name in self._created:
            self._request(name)

    def _request(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._ctx.request_resource_reconcile(self._kind, "", name)

    # -- controller protocol -------------------------------------------------

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        name = resource.metadata.name
        info = self._source.get(name)
        if info is not None:
            status = _status_for(self._source, info)
            self._status[name] = status
        else:
            # Keep the last snapshot once the source forgets a finished task.
            status = self._status.get(name)
            if status is None:
                return
        await api.status(dict(status))

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del args
        if action != "stop":
            raise ActionRejected(f"unknown action {action!r} for a Task")
        if resource is None:
            raise ActionRejected("stop needs a Task target")
        name = resource.metadata.name
        if not self._source.stop(name):
            raise ActionRejected(f"task {name!r} is not running")
        info = self._source.get(name)
        if info is not None:
            status = _status_for(self._source, info)
            self._status[name] = status
            try:
                await api.status(dict(status))
            except ResourceConflict as exc:
                raise ActionRejected(str(exc)) from None
        self._request(name)
        return ActionResult(
            result={"task": name, "stopped": True},
            resources=(
                ResourceRef(
                    kind=resource.kind,
                    namespace=resource.metadata.namespace,
                    name=name,
                ),
            ),
        )

    async def on_deleted(self, resource: Resource) -> None:
        name = resource.metadata.name
        self._status.pop(name, None)
        self._created.discard(name)

    async def migrate(
        self, resource: Resource, api: ReconcileApi
    ) -> Mapping[str, Any] | None:
        del resource, api
        return None


__all__ = ["TaskController", "TaskSource"]
