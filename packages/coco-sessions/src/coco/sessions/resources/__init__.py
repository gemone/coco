"""The ``sessions/Session`` resource controller.

A ``Session`` resource is the assembly-scoped projection of one stored
conversation: the session store stays the authority for the transcript and its
metadata, and the driver observes the resource's actions through the
``sessions.*`` bus events. The controller never copies transcript content into
a resource -- only the picker fields the schema names.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from coco.api.errors import ActionRejected, ContractViolation
from coco.api.models import Event
from coco.api.resources import ActionResult, ReconcileApi, Resource, ResourceIntent, ResourceRef

if TYPE_CHECKING:
    from coco.api.context import Context

    from coco.sessions import SessionStore

#: Bus events the driver observes to act on a resource intent. They carry the
#: session id; the store and driver stay the owners of the switch itself.
SESSION_OPEN = "sessions.open"
SESSION_NEW = "sessions.new"
SESSION_RENAMED = "sessions.renamed"
SESSION_DELETED = "sessions.deleted"
SESSION_COMPACTING = "sessions.compacting"
SESSION_FORKED = "sessions.forked"

_STATUS_DEFAULTS: dict[str, Any] = {
    "title": "",
    "updated": None,
    "turns": 0,
    "project": {"key": "", "root": "", "name": ""},
    "cwd": "",
    "model": "",
    "compacting": False,
}


def _status_from_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """One complete status mapping: every schema key, defaults filled."""
    project = snapshot.get("project")
    if not isinstance(project, Mapping):
        project = _STATUS_DEFAULTS["project"]
    return {
        "title": str(snapshot.get("title", "")),
        "updated": snapshot.get("updated"),
        "turns": int(snapshot.get("turns", 0)),
        "project": {
            "key": str(project.get("key", "")),
            "root": str(project.get("root", "")),
            "name": str(project.get("name", "")),
        },
        "cwd": str(snapshot.get("cwd", "")),
        "model": str(snapshot.get("model", "")),
        "compacting": bool(snapshot.get("compacting", False)),
    }


class SessionController:
    """Project stored sessions into ``Session`` resources and route actions."""

    def __init__(self, store: SessionStore, ctx: Context, kind: str) -> None:
        self._store = store
        self._ctx = ctx
        self._kind = kind
        self._snapshots: dict[str, dict[str, Any]] = {}
        #: Sessions named by ``new`` before their first turn lands: they exist
        #: on disk as reservations and their resource is already visible.
        self._reserved: set[str] = set()
        self._sync_running = False
        self._sync_pending = False
        self._closed = False

    @property
    def kind(self) -> str:
        return self._kind

    # -- projection sync -----------------------------------------------------

    def kick(self) -> None:
        """Schedule a projection sync when a task group is available.

        Store mutations happen on the drive's thread; a context assembled
        without a task group has no loop to schedule on and keeps the previous
        resource state until ``sync`` is awaited explicitly.
        """
        if self._closed:
            return
        coro = self._drain()
        try:
            self._ctx.task(coro)
        except ContractViolation:
            coro.close()
        except Exception:
            coro.close()

    async def sync(self) -> None:
        """Bring every ``Session`` resource in line with the store now."""
        self._sync_pending = True
        await self._drain()

    async def _drain(self) -> None:
        if self._sync_running:
            self._sync_pending = True
            return
        self._sync_running = True
        try:
            while self._sync_pending and not self._closed:
                self._sync_pending = False
                await self._sync_once()
        finally:
            self._sync_running = False

    async def _sync_once(self) -> None:
        infos = {info.id: info for info in self._store.list_sessions()}
        self._reserved &= {name for name in self._reserved if name not in infos}
        existing, _ = self._ctx.resources.list(self._kind, namespace="")
        by_name = {resource.metadata.name: resource for resource in existing}
        for name in sorted(infos.keys() | self._reserved):
            if name in infos:
                info = infos[name]
                title = info.title
                project = info.project
                root = project or info.cwd
                snapshot = {
                    "title": title,
                    "updated": info.updated,
                    "turns": info.turns,
                    "project": {
                        "key": project,
                        "root": root,
                        "name": Path(root).name if root else "",
                    },
                    "cwd": info.cwd,
                    "model": info.model,
                    "compacting": self._snapshots.get(name, {}).get("compacting", False),
                }
            else:
                snapshot = dict(_STATUS_DEFAULTS)
                snapshot["project"] = dict(_STATUS_DEFAULTS["project"])
                snapshot["compacting"] = self._snapshots.get(name, {}).get("compacting", False)
                title = ""
            self._snapshots[name] = snapshot
            resource = by_name.get(name)
            if resource is None:
                reply = await self._ctx.apply_resource_intent(
                    ResourceIntent(
                        op="create",
                        kind=self._kind,
                        name=name,
                        spec={"title": title},
                    )
                )
                if not reply.ok:
                    self._snapshots.pop(name, None)
                    continue
            elif str(resource.spec.get("title", "")) != title:
                await self._ctx.apply_resource_intent(
                    ResourceIntent(
                        op="patch",
                        kind=self._kind,
                        namespace=resource.metadata.namespace,
                        name=name,
                        spec={"title": title},
                        resource_version=resource.metadata.resource_version,
                    )
                )
            self._request_reconcile(name)
        for name, resource in by_name.items():
            if name in infos or name in self._reserved:
                continue
            await self._ctx.apply_resource_intent(
                ResourceIntent(
                    op="delete",
                    kind=self._kind,
                    namespace=resource.metadata.namespace,
                    name=name,
                    resource_version=resource.metadata.resource_version,
                )
            )
            self._snapshots.pop(name, None)

    def _request_reconcile(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._ctx.request_resource_reconcile(self._kind, "", name)

    def set_compacting(self, session_id: str, active: bool) -> None:
        """Record a background compaction marker on the session's projection.

        The update is resource-driven and announces its namespaced lifecycle
        event; no UI callback is involved.
        """
        snapshot = self._snapshots.get(session_id)
        if snapshot is not None:
            snapshot["compacting"] = bool(active)
            self._request_reconcile(session_id)
        self._emit(SESSION_COMPACTING, {"id": session_id, "active": bool(active)})

    # -- controller protocol -------------------------------------------------

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        snapshot = self._snapshots.get(resource.metadata.name)
        if snapshot is None:
            # A resource created outside sync (a test or a restore): keep its
            # existing status rather than clobbering it with defaults.
            snapshot = dict(resource.status)
            snapshot.setdefault("project", dict(_STATUS_DEFAULTS["project"]))
            self._snapshots[resource.metadata.name] = snapshot
        await api.status(_status_from_snapshot(snapshot))

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        if action == "new":
            session_id = self._store.begin_new()
            self._reserved.add(session_id)
            snapshot = dict(_STATUS_DEFAULTS)
            snapshot["project"] = dict(_STATUS_DEFAULTS["project"])
            self._snapshots[session_id] = snapshot
            await self._ctx.apply_resource_intent(
                ResourceIntent(
                    op="create",
                    kind=self._kind,
                    name=session_id,
                    spec={"title": ""},
                )
            )
            # One event only: the front turns each into a ``/sessions <id>``
            # driver line, and a second emission would send the same switch
            # twice per click.
            self._emit(SESSION_NEW, {"id": session_id})
            return ActionResult(
                result={"session": session_id, "created": True},
                resources=(ResourceRef(kind=self._kind, name=session_id),),
            )
        if resource is None:
            raise ActionRejected(f"action {action!r} needs a Session target")
        name = resource.metadata.name
        if action == "open":
            if name not in self._snapshots and name not in {
                info.id for info in self._store.list_sessions()
            }:
                raise ActionRejected(f"no stored session {name!r}")
            self._emit(SESSION_OPEN, {"id": name})
            return ActionResult(
                result={"session": name, "opened": True},
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=name,
                    ),
                ),
            )
        if action == "rename":
            title = args.get("title")
            if not isinstance(title, str) or not title.strip():
                raise ActionRejected("rename requires a non-empty title")
            try:
                self._store.rename(name, title.strip())
            except ValueError as exc:
                raise ActionRejected(str(exc)) from None
            snapshot = self._snapshots.setdefault(
                name, dict(_STATUS_DEFAULTS, project=dict(_STATUS_DEFAULTS["project"]))
            )
            snapshot["title"] = title.strip()
            reply = await api.apply(
                ResourceIntent(
                    op="patch",
                    kind=self._kind,
                    namespace=resource.metadata.namespace,
                    name=name,
                    spec={"title": title.strip()},
                    resource_version=resource.metadata.resource_version,
                )
            )
            if not reply.ok:
                raise ActionRejected(reply.error)
            self._request_reconcile(name)
            self._emit(SESSION_RENAMED, {"id": name, "title": title.strip()})
            return ActionResult(
                result={"session": name, "title": title.strip(), "renamed": True},
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=name,
                    ),
                ),
            )
        if action == "fork":
            return await self._fork(resource, args)
        if action == "delete":
            try:
                self._store.drop(name)
            except ValueError as exc:
                raise ActionRejected(str(exc)) from None
            self._reserved.discard(name)
            self._snapshots.pop(name, None)
            reply = await api.apply(
                ResourceIntent(
                    op="delete",
                    kind=self._kind,
                    namespace=resource.metadata.namespace,
                    name=name,
                    resource_version=resource.metadata.resource_version,
                )
            )
            if not reply.ok:
                raise ActionRejected(reply.error)
            await self._ctx.purge_resource_namespace(name)
            self._emit(SESSION_DELETED, {"id": name})
            return ActionResult(
                result={"session": name, "deleted": True},
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=name,
                    ),
                ),
            )
        raise ActionRejected(f"unknown action {action!r} for a Session")

    async def _fork(self, resource: Resource, args: Mapping[str, Any]) -> ActionResult:
        """Branch the stored session ``resource`` names into a new session.

        The fork is a copy landed by the store (``SessionStore.fork``); the
        new session gets its own ``Session`` resource and ``sessions.forked``
        names it. ``until_turn`` cuts at the turn boundary as
        ``SessionStore.fork`` documents.
        """
        name = resource.metadata.name
        until_turn = args.get("until_turn")
        try:
            source = self._store.read(name)
        except ValueError as exc:
            raise ActionRejected(str(exc)) from None
        if self._store.unlanded(name) > 0:
            raise ActionRejected(
                f"cannot fork session {name!r}: it has unlanded messages"
            )
        try:
            forked = self._store.fork(source, until_turn=until_turn)
        except ValueError as exc:
            raise ActionRejected(str(exc)) from None
        snapshot = dict(_STATUS_DEFAULTS, project=dict(_STATUS_DEFAULTS["project"]))
        self._snapshots[forked.id] = snapshot
        reply = await self._ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind=self._kind,
                name=forked.id,
                spec={"title": ""},
            )
        )
        if not reply.ok and reply.error_code != "conflict":
            self._snapshots.pop(forked.id, None)
            raise ActionRejected(reply.error)
        self._request_reconcile(forked.id)
        self._emit(SESSION_FORKED, {"id": forked.id, "source": name})
        return ActionResult(
            result={"session": forked.id, "source": name, "forked": True},
            resources=(
                ResourceRef(
                    kind=resource.kind,
                    namespace=resource.metadata.namespace,
                    name=forked.id,
                ),
            ),
        )

    async def on_deleted(self, resource: Resource) -> None:
        self._snapshots.pop(resource.metadata.name, None)
        self._reserved.discard(resource.metadata.name)

    async def migrate(
        self, resource: Resource, api: ReconcileApi
    ) -> Mapping[str, Any] | None:
        del resource, api
        return None

    def close(self) -> None:
        self._closed = True

    def _emit(self, kind: str, detail: Mapping[str, Any]) -> None:
        # The bus event is how the driver learns of an action; the store and
        # driver remain authoritative, and a refusing bus never fails an
        # already-applied intent.
        with contextlib.suppress(Exception):
            self._ctx.try_emit(Event(kind=kind, detail=dict(detail)))


__all__ = [
    "SESSION_COMPACTING",
    "SESSION_DELETED",
    "SESSION_FORKED",
    "SESSION_NEW",
    "SESSION_OPEN",
    "SESSION_RENAMED",
    "SessionController",
]
