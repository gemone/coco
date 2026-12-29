"""The core resource runtime: definitions, storage, watch, reconcile and actions.

The runtime is the one place resource state lives. It owns the definition and
controller ledgers, the memory/SQLite store, the active-session cache, the
watch subscriptions, the reconcile work queue and the action dispatcher. Plugin
code reaches it only through the :class:`coco.api.context.Context` resource
methods or the :class:`coco.api.resources.ResourceApi` interface it exposes.
"""

from __future__ import annotations

import contextlib
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import anyio
from packaging.version import InvalidVersion, Version
from coco.api.errors import (
    ActionRejected,
    ContractViolation,
    MigrationError,
    ResourceConflict,
    ResourceCursorExpired,
    ResourceNotFound,
    ResourceValidationError,
)
from coco.api.models import Event, EventKind
from coco.api.resources import (
    MISSING,
    ActionResult,
    CommandResult,
    IntentReply,
    ObjectMeta,
    ReconcileApi,
    Resource,
    ResourceApi,
    ResourceController,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
    ResourceRef,
    ResourceWatch,
    validate_action_args,
    validate_fields,
)
from coco.core import constants
from coco.core.resources.definitions import (
    CORE_OWNER,
    LoadedPluginResources,
    MigrationDirSpec,
    builtin_definitions,
)
from coco.core.resources.migrations import apply_migration_group, pending_files
from coco.core.resources.store import (
    MemoryStore,
    SQLiteStore,
    StoredRow,
    _BaseStore,
    store_for_state_home,
)

ResourceKey = tuple[str, str, str]

_BUS_EVENT_KIND: Mapping[str, str] = {
    "added": EventKind.RESOURCE_ADDED,
    "modified": EventKind.RESOURCE_MODIFIED,
    "deleted": EventKind.RESOURCE_DELETED,
}


def _error_field(message: str) -> str:
    """The field path a validation message names, when it names one."""
    if ":" not in message:
        return ""
    head = message.split(":", 1)[0].strip()
    return head if head and " " not in head else ""


def _action_reply(request_id: str, result: Any) -> IntentReply:
    """Wrap one controller's domain result in a UI-agnostic reply."""
    if result is None:
        return IntentReply(request_id=request_id, ok=True)
    if isinstance(result, ActionResult):
        payload = result.result
        resources = tuple(result.resources)
    elif isinstance(result, CommandResult):
        payload = result
        resources = ()
    elif isinstance(result, Mapping):
        payload = dict(result)
        resources = ()
    elif isinstance(result, (str, list, tuple)):
        payload = result
        resources = ()
    else:
        return IntentReply(
            request_id=request_id,
            ok=False,
            error="controller returned an unsupported action result",
            error_code="invalid_result",
        )
    if not isinstance(payload, (CommandResult, Mapping, list, tuple, str, int, float, bool, type(None))):
        return IntentReply(
            request_id=request_id,
            ok=False,
            error="controller returned an unsupported action result",
            error_code="invalid_result",
        )
    return IntentReply(
        request_id=request_id,
        ok=True,
        result=payload,
        resources=resources,
    )


# --- builtin generic presentation controllers ---------------------------------


class NoticeController:
    """Builtin controller for ``core/Notice``: publish/dismiss generic notices."""

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        status = {
            key: resource.spec.get(key, default)
            for key, default in (
                ("level", "info"),
                ("text", ""),
                ("source", ""),
                ("session", None),
                ("dismissed", False),
            )
        }
        await api.status(status)

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del args
        if action != "dismiss":
            raise ActionRejected(f"unknown action {action!r} for a Notice")
        if resource is None:
            raise ActionRejected("dismiss needs a Notice target")
        reply = await api.apply(
            ResourceIntent(
                op="patch",
                kind=resource.kind,
                namespace=resource.metadata.namespace,
                name=resource.metadata.name,
                spec={"dismissed": True},
                resource_version=resource.metadata.resource_version,
            )
        )
        if not reply.ok:
            raise ActionRejected(reply.error)
        return None

    async def on_deleted(self, resource: Resource) -> None:
        del resource


class StatusItemController:
    """Builtin controller for ``core/StatusItem``: mirror contributed status data."""

    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        status = {
            key: resource.spec.get(key, default)
            for key, default in (
                ("id", ""),
                ("value", ""),
                ("active", True),
            )
        }
        await api.status(status)

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del resource, args, api
        raise ActionRejected(f"StatusItem has no action {action!r}")

    async def on_deleted(self, resource: Resource) -> None:
        del resource


_BUILTIN_CONTROLLERS: Mapping[str, ResourceController] = {
    "Notice": NoticeController(),
    "StatusItem": StatusItemController(),
}


# --- runtime-internal records --------------------------------------------------


@dataclass(slots=True)
class _WatchEntry:
    handler: Callable[[ResourceEvent], None]
    kind: str | None
    namespace: str
    owner: str | None
    since: int
    cancelled: bool = False
    wrapper: _Watch | None = None
    # Events handed to this watcher by replay at attach time. `_notify` skips
    # them so a concurrent live notification does not deliver them twice; the
    # values keep the events alive so their ids cannot be reused.
    replayed: dict[int, ResourceEvent] = field(default_factory=dict)
    # Set while the attach-time replay loop is delivering events. `_notify`
    # buffers matching live events on the entry instead of calling the handler
    # so delivery stays ordered and the handler is never entered concurrently.
    replaying: bool = False
    pending: list[ResourceEvent] = field(default_factory=list)


class _Watch:
    def __init__(self, runtime: ResourceRuntime, entry: _WatchEntry) -> None:
        self._runtime = runtime
        self._entry = entry
        self.cancelled = False
        entry.wrapper = self

    def cancel(self) -> None:
        self._runtime._cancel_watch(self._entry)


@dataclass(slots=True)
class _ReconcileWorker:
    key: ResourceKey
    pending: bool = True
    running: bool = False
    rerun: bool = False
    retrying: bool = False
    attempts: int = 0
    cancel_requested: bool = False
    scope: anyio.CancelScope | None = None
    done: anyio.Event = field(default_factory=anyio.Event)


@dataclass(slots=True)
class _Commit:
    event: ResourceEvent
    resource: Resource
    previous: Resource | None = None
    spec_changed: bool = False


class _ReconcileApi(ReconcileApi):
    """The write interface bound to one reconcile snapshot."""

    def __init__(
        self,
        runtime: ResourceRuntime,
        resource: Resource,
        definition: ResourceDefinition,
    ) -> None:
        self._runtime = runtime
        self._resource = resource
        self._definition = definition
        self.stale = False

    @property
    def resource(self) -> Resource:
        return self._resource

    async def status(self, status: Mapping[str, Any]) -> Resource:
        try:
            return await self._runtime.write_status(self._resource, status, self._definition)
        except ResourceConflict:
            self.stale = True
            raise

    async def apply(self, intent: ResourceIntent) -> IntentReply:
        return await self._runtime.apply(intent)


# --- the runtime ---------------------------------------------------------------


class ResourceRuntime(ResourceApi):
    """Own the resource definitions, instances, watch streams and workers."""

    def __init__(
        self,
        *,
        resources: Sequence[LoadedPluginResources] = (),
        state_home: Callable[[], Path | None] | Path | None = None,
        store: _BaseStore | None = None,
        emit: Callable[[Event], None] | None = None,
        runtime_id: str | None = None,
        clock: Callable[[], float] = time.time,
        task_group: Any = None,
    ) -> None:
        self._resources = tuple(resources)
        self._state_home = state_home
        self._store: _BaseStore | None = store
        self._emit = emit
        self._runtime_id = runtime_id
        self._clock = clock
        self._task_group = task_group

        self._lock = threading.RLock()
        self._started = False
        self._closed = False
        self._definitions: dict[str, ResourceDefinition] = {}
        self._definition_owner: dict[str, str] = {}
        self._definition_order: list[str] = []
        self._controllers: dict[str, ResourceController] = {}
        self._controller_owner: dict[str, str] = {}
        self._migrations: dict[str, tuple[MigrationDirSpec, ...]] = {}
        self._cache: dict[ResourceKey, Resource] = {}
        self._quarantined: set[ResourceKey] = set()
        self._active_session: str | None = None
        self._watchers: list[_WatchEntry] = []
        self._history: list[ResourceEvent] = []
        # Highest resource version that may be absent from _history: events
        # at or below it were evicted or pruned, or predate this runtime's
        # history. A cursor below it is rebuilt from the live cache.
        self._history_floor = 0
        self._data_version = 0
        # Version of the store snapshot the cache reflects: the version paired
        # with the rows loaded into it, or the latest version committed by an
        # in-process write. `list()` returns it so rows and cursor agree.
        self._cache_version = 0
        self._quarantine_pending: list[Resource] = []
        self._reported_migration_errors: set[tuple[str, str, str, str]] = set()
        self._resynced = False
        self._workers: dict[ResourceKey, _ReconcileWorker] = {}
        self._kind_semaphores: dict[str, anyio.Semaphore] = {}
        self._action_locks: dict[str, anyio.Lock] = {}
        self._background_tasks: set[Any] = set()
        self._poll_scope: anyio.CancelScope | None = None
        self._poll_stop = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._async_thread: int | None = None
        self._thread_dispatch: Callable[[Callable[[], None]], Any] | None = None
        self._capture_async_context()

    # --- public ResourceApi: definitions ------------------------------------

    def definitions(self) -> tuple[ResourceDefinition, ...]:
        with self._lock:
            self._ensure_started_locked()
            return tuple(self._definitions[name] for name in self._definition_order)

    def definition(self, kind: str) -> ResourceDefinition | None:
        with self._lock:
            self._ensure_started_locked()
            return self._definitions.get(kind)

    # --- public ResourceApi: reads -----------------------------------------

    @property
    def active_session(self) -> str | None:
        with self._lock:
            return self._active_session

    def get(self, kind: str, namespace: str, name: str) -> Resource | None:
        with self._lock:
            if self._closed:
                return None
            self._ensure_started_locked()
        self._sync_external()
        with self._lock:
            if self._store is None:
                return None
            resource = self._cache.get((kind, namespace, name))
            if resource is None and namespace == "":
                definition = self._definitions.get(kind)
                if definition is not None:
                    if definition.scope == "session" and self._active_session:
                        resource = self._cache.get(
                            (kind, self._active_session, name)
                        )
                    elif definition.scope == "assembly" and self._runtime_id:
                        resource = self._cache.get((kind, self._runtime_id, name))
            return resource

    def list(
        self, kind: str | None = None, namespace: str = "", since: int | None = None
    ) -> tuple[tuple[Resource, ...], int]:
        with self._lock:
            if self._closed:
                return (), 0
            self._ensure_started_locked()
        self._sync_external()
        with self._lock:
            if self._store is None:
                return (), 0
            rows = [
                resource
                for resource in self._cache.values()
                if (kind is None or resource.kind == kind)
                and (namespace == "" or resource.metadata.namespace == namespace)
                and (since is None or resource.metadata.resource_version > since)
            ]
            rows.sort(
                key=lambda item: (
                    item.kind,
                    item.metadata.namespace,
                    item.metadata.name,
                )
            )
            return tuple(rows), self._cache_version

    def watch(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
        owner: str | None = None,
    ) -> ResourceWatch:
        with self._lock:
            if self._closed:
                entry = _WatchEntry(handler, kind, namespace, owner, since)
                watch = _Watch(self, entry)
                watch.cancelled = True
                entry.cancelled = True
                return watch
            self._ensure_started_locked()
        self._sync_external()
        entry = _WatchEntry(
            handler=handler,
            kind=kind,
            namespace=namespace,
            owner=owner,
            since=since,
        )
        replay: list[ResourceEvent] = []
        with self._lock:
            if self._closed:
                watch = _Watch(self, entry)
                watch.cancelled = True
                entry.cancelled = True
                return watch
            if since > 0 and since < self._history_floor:
                raise ResourceCursorExpired(
                    f"watch cursor {since} predates retained resource history "
                    f"(floor {self._history_floor}); re-list the resource "
                    "snapshot and resume from its version"
                )
            self._watchers.append(entry)
            entry.replaying = True
            if since > 0:
                replay = [
                    event
                    for event in self._history
                    if event.resource_version > since
                    and self._matches(event, kind=kind, namespace=namespace)
                ]
                entry.replayed = {id(event): event for event in replay}
        try:
            for event in sorted(replay, key=lambda item: item.resource_version):
                if entry.cancelled:
                    break
                entry.since = max(entry.since, event.resource_version)
                self._call_watcher(entry, event)
            # Drain live events buffered while replaying, in version order.
            # Keep `replaying` set until the buffer empties so no handler is
            # ever entered concurrently with replay or drain delivery.
            while True:
                with self._lock:
                    batch, entry.pending = entry.pending, []
                    if not batch or entry.cancelled:
                        entry.replaying = False
                        break
                for event in sorted(batch, key=lambda item: item.resource_version):
                    with self._lock:
                        if entry.cancelled or id(event) in entry.replayed:
                            continue
                    self._call_watcher(entry, event)
        finally:
            with self._lock:
                entry.replaying = False
        return _Watch(self, entry)

    def _capture_async_context(self) -> None:
        try:
            import sniffio

            library = sniffio.current_async_library()
        except Exception:
            return
        try:
            if library == "asyncio":
                import asyncio

                loop = asyncio.get_running_loop()
                self._thread_dispatch = loop.call_soon_threadsafe
                self._async_thread = threading.get_ident()
            elif library == "trio":
                import trio

                token = trio.lowlevel.current_trio_token()
                self._thread_dispatch = token.run_sync_soon
                self._async_thread = threading.get_ident()
        except Exception:
            return

    def request_reconcile(
        self, kind: str, namespace: str = "", name: str = ""
    ) -> None:
        """Queue one reconcile for an existing resource without changing state."""
        with self._lock:
            if not self._started or self._closed or self._store is None:
                return
            definition = self._definitions.get(kind)
            if definition is None or not name:
                return
            if definition.scope == "user":
                if namespace:
                    return
                target_namespace = ""
            elif definition.scope == "session":
                target_namespace = namespace or self._active_session or ""
                if not target_namespace:
                    return
            else:
                target_namespace = namespace or self._runtime_id or ""
            key = (kind, target_namespace, name)
            if key not in self._cache:
                return
            if self._controllers.get(kind) is None:
                return
            task_group = self._task_group
        if task_group is not None:
            self._enqueue(key)
        else:
            self._schedule_inline_reconcile(key)

    def _schedule_inline_reconcile(self, key: ResourceKey) -> None:
        try:
            import sniffio

            library = sniffio.current_async_library()
        except Exception:
            return
        try:
            if library == "asyncio":
                import asyncio

                task = asyncio.get_running_loop().create_task(
                    self._reconcile_inline(key)
                )
                self._background_tasks.add(task)
                task.add_done_callback(self._background_tasks.discard)
            elif library == "trio":
                import trio

                trio.lowlevel.spawn_system_task(self._reconcile_inline, key)
        except Exception:
            return

    # --- public ResourceApi: write path ------------------------------------

    async def apply(self, intent: ResourceIntent) -> IntentReply:
        self._capture_async_context()
        with self._lock:
            if self._closed:
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error="resource runtime is shutting down",
                    error_code="unavailable",
                )
            self._ensure_started_locked()
        await self._process_quarantine()
        self._sync_external()
        if intent.op == "action":
            return await self._apply_action(intent)
        try:
            commit = self._commit_intent(intent)
        except ResourceValidationError as exc:
            message = str(exc)
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error=message,
                error_code="validation",
                error_field=_error_field(message),
            )
        except ResourceConflict as exc:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error=str(exc),
                error_code="conflict",
            )
        except ResourceNotFound as exc:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error=str(exc),
                error_code="not_found",
            )
        if commit is None:
            # Idempotent rewrite with identical spec: succeed without advancing
            # a version or causing any broadcast.
            return IntentReply(request_id=intent.request_id, ok=True)
        self._notify(commit.event)
        kind_definition = self._definition_for(commit.resource.kind)
        controller = self._controller_for(commit.resource.kind)
        inline_key: ResourceKey | None = None
        if commit.event.op == "deleted":
            self._emit_bus(commit.event)
            if controller is not None:
                if self._task_group is not None:
                    with contextlib.suppress(Exception):
                        self._task_group.start_soon(
                            self._run_on_deleted, controller, commit.resource
                        )
                else:
                    await self._run_on_deleted(controller, commit.resource)
        elif commit.spec_changed and controller is not None and kind_definition is not None:
            key = self._key_of(commit.resource)
            if self._task_group is not None:
                self._enqueue(key)
            else:
                inline_key = key
            self._emit_bus(commit.event)
        else:
            self._emit_bus(commit.event)
        if inline_key is not None:
            await self._reconcile_inline(inline_key)
        return IntentReply(request_id=intent.request_id, ok=True)

    # --- public ResourceApi: session scope ---------------------------------

    async def activate_session(self, namespace: str) -> None:
        await self.set_session(namespace)

    async def leave_session(self, namespace: str) -> None:
        with self._lock:
            self._ensure_started_locked()
            self._leave_session_locked(namespace)

    async def purge_namespace(self, namespace: str) -> None:
        self._capture_async_context()
        with self._lock:
            self._ensure_started_locked()
        self._sync_external()
        events: list[ResourceEvent] = []
        with self._lock:
            assert self._store is not None
            session_kinds = {
                name
                for name, definition in self._definitions.items()
                if definition.scope == "session"
            }
            for kind in sorted(session_kinds):
                rows, _ = self._store.list_rows(kind=kind, namespace=namespace)
                for row in rows:
                    try:
                        deleted, version = self._store.delete_row(
                            kind, namespace, row.name, row.resource_version
                        )
                    except (ResourceConflict, ResourceNotFound):
                        continue
                    old = self._cache.pop(row.key, None)
                    resource = old if old is not None else row.to_resource()
                    events.append(
                        ResourceEvent(
                            op="deleted",
                            resource=resource,
                            resource_version=version,
                        )
                    )
                    del deleted, old
            for key in list(self._cache):
                kind, ns, _ = key
                if ns != namespace or kind not in session_kinds:
                    continue
                resource = self._cache.pop(key)
                if self._is_persisted(self._definitions[kind]):
                    continue
                version = self._store.allocate_version()
                events.append(
                    ResourceEvent(op="deleted", resource=resource, resource_version=version)
                )
            if self._active_session == namespace:
                self._active_session = None
            for key in list(self._workers):
                if key[0] in session_kinds and key[1] == namespace:
                    self._cancel_worker_locked(key)
            # Drop earlier churn for the purged resources, keeping the deletion
            # events emitted just below so in-window cursors can replay them.
            self._prune_history_locked(
                lambda item: item.resource.metadata.namespace == namespace
                and item.resource.kind in session_kinds
            )
            ordered_events = sorted(
                events, key=lambda item: item.resource_version
            )
            for event in ordered_events:
                self._record_event(event)
        for event in ordered_events:
            self._notify(event)
            self._emit_bus(event)

    async def set_session(self, namespace: str | None) -> None:
        self._capture_async_context()
        with self._lock:
            self._ensure_started_locked()
        target = namespace or None
        with self._lock:
            current = self._active_session
            if current == target:
                return
            if current is not None:
                self._leave_session_locked(current)
            self._active_session = target
            if target is None:
                return
            loaded: list[ResourceKey] = []
            for definition in self._definitions.values():
                if definition.scope != "session" or definition.retention != "session":
                    continue
                loaded.extend(self._load_persisted_locked(definition, target))
        await self._process_quarantine()
        if self._task_group is not None:
            for key in loaded:
                if self._controller_for(key[0]) is not None:
                    self._enqueue(key)

    # --- ownership: definitions and controllers ----------------------------

    def register_definition(self, owner: str, definition: ResourceDefinition) -> None:
        """Register one definition under an owner key (plugin or application)."""
        with self._lock:
            self._ensure_started_locked()
            self._register_definition_locked(owner, definition)
            if definition.retention != "ephemeral":
                if definition.scope == "user":
                    self._load_persisted_locked(definition, "")
                elif definition.scope == "session" and self._active_session:
                    self._load_persisted_locked(definition, self._active_session)

    def register_controller(
        self, owner: str, kind: str, controller: ResourceController
    ) -> ResourceDefinition:
        with self._lock:
            self._ensure_started_locked()
            qualified = kind
            if "/" in kind:
                declared_owner, _, _ = kind.partition("/")
                if declared_owner != owner:
                    raise ContractViolation(
                        f"plugin {owner!r} cannot register a controller for "
                        f"resource kind {kind!r} owned by {declared_owner!r}"
                    )
            else:
                qualified = f"{owner}/{kind}"
            definition = self._definitions.get(qualified)
            if definition is None and self._definition_owner.get(qualified) != owner:
                # A disposed plugin setting up again restores its plan-time
                # definitions and reloads its persisted rows.
                self._restore_owner_locked(owner)
                definition = self._definitions.get(qualified)
            if definition is None or self._definition_owner.get(qualified) != owner:
                raise ContractViolation(
                    f"plugin {owner!r} registered a controller for undeclared "
                    f"resource kind {kind!r}"
                )
            existing = self._controller_owner.get(qualified)
            if existing is not None:
                raise ContractViolation(
                    f"resource kind {qualified!r} already has a controller "
                    f"(owned by {existing!r})"
                )
            self._controllers[qualified] = controller
            self._controller_owner[qualified] = owner
            if self._quarantine_pending and self._task_group is not None:
                with contextlib.suppress(Exception):
                    self._task_group.start_soon(self._process_quarantine)
            return definition

    async def dispose(self, owner: str) -> list[str]:
        """Alias of :meth:`dispose_owner`."""
        return await self.dispose_owner(owner)

    async def dispose_owner(self, owner: str) -> list[str]:
        """Undo one owner's resource registrations, keeping persisted rows.

        Cancels its watch subscriptions and pending/in-flight reconciles, revokes
        its controllers and definitions, drops its cached instances and
        broadcasts deletion for its ephemeral instances. Persisted rows stay in
        the store for a later setup to reload.
        """
        problems: list[str] = []
        self._capture_async_context()
        with self._lock:
            self._ensure_started_locked()
            owned_kinds = [
                name for name, entry in self._definition_owner.items() if entry == owner
            ]
            for entry in self._watchers:
                if entry.owner == owner:
                    self._mark_watch_cancelled(entry)
            workers: list[_ReconcileWorker] = []
            for key in list(self._workers):
                if key[0] in owned_kinds:
                    worker = self._workers.get(key)
                    if worker is not None:
                        self._cancel_worker_locked(key)
                        workers.append(worker)
            for kind in owned_kinds:
                self._controllers.pop(kind, None)
                self._controller_owner.pop(kind, None)
            # Clear cached instances of the owner's kinds. Ephemeral ones are
            # really gone and are broadcast; persisted rows remain on disk.
            owned_set = set(owned_kinds)
            ephemeral_events: list[ResourceEvent] = []
            assert self._store is not None
            for key in list(self._cache):
                if key[0] not in owned_set:
                    continue
                resource = self._cache.pop(key)
                definition = self._definitions.get(key[0])
                if definition is None or self._is_persisted(definition):
                    continue
                version = self._store.allocate_version()
                ephemeral_events.append(
                    ResourceEvent(op="deleted", resource=resource, resource_version=version)
                )
            for kind in owned_kinds:
                self._definitions.pop(kind, None)
                self._definition_owner.pop(kind, None)
                if kind in self._definition_order:
                    self._definition_order.remove(kind)
            self._migrations.pop(owner, None)
        for worker in workers:
            await self._wait_worker(worker)
        for event in sorted(ephemeral_events, key=lambda item: item.resource_version):
            self._record_event(event)
            self._notify(event)
            self._emit_bus(event)
        return problems

    def apply_plan(self, resources: Sequence[LoadedPluginResources]) -> None:
        """Adopt a new plan's resource declarations after a profile switch."""
        with self._lock:
            new_resources = tuple(resources)
            if not self._started:
                self._resources = new_resources
                return
            new_owners = {item.owner for item in new_resources}
            existing_owners = {
                owner for owner in self._definition_owner.values() if owner != CORE_OWNER
            }
            for owner in existing_owners - new_owners:
                for kind in [
                    name
                    for name, entry in self._definition_owner.items()
                    if entry == owner
                ]:
                    self._definitions.pop(kind, None)
                    self._definition_owner.pop(kind, None)
                    self._controllers.pop(kind, None)
                    self._controller_owner.pop(kind, None)
                    if kind in self._definition_order:
                        self._definition_order.remove(kind)
                for key in list(self._cache):
                    if key[0] not in self._definitions:
                        self._cache.pop(key, None)
                self._migrations.pop(owner, None)
            self._resources = new_resources
            for loaded in new_resources:
                if loaded.owner in existing_owners:
                    continue
                self._register_loaded_locked(loaded)

    def reload_sync(self) -> None:
        """Queue a reconcile for every active resource, keeping cursors intact."""
        with self._lock:
            if not self._started or self._closed:
                return
            keys = list(self._cache)
        if self._task_group is not None:
            for key in keys:
                if self._controller_for(key[0]) is not None:
                    self._enqueue(key)

    async def reload(self) -> None:
        self.reload_sync()

    async def start(self) -> None:
        """Ensure the runtime has loaded its definitions and store."""
        self._capture_async_context()
        with self._lock:
            self._ensure_started_locked()
        await self._process_quarantine()
        with self._lock:
            if self._resynced:
                return
            self._resynced = True
            keys = list(self._cache)
        reconcile_keys = [
            key for key in keys if self._controller_for(key[0]) is not None
        ]
        if self._task_group is not None:
            for key in reconcile_keys:
                self._enqueue(key)
        else:
            for key in reconcile_keys:
                await self._reconcile_inline(key)

    async def shutdown(self) -> None:
        """Stop intents, cancel workers, close watches and release the store."""
        self._capture_async_context()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self._workers.values())
            for key in list(self._workers):
                self._cancel_worker_locked(key)
            for entry in self._watchers:
                self._mark_watch_cancelled(entry)
            self._watchers.clear()
            if self._poll_scope is not None:
                self._poll_scope.cancel()
            self._poll_stop.set()
            poll_thread = self._poll_thread
            self._poll_thread = None
        for worker in workers:
            await self._wait_worker(worker, timeout=1.0)
        if poll_thread is not None and poll_thread.is_alive():
            poll_thread.join(timeout=1.0)
        with self._lock:
            store = self._store
            self._store = None
            self._cache.clear()
            self._history.clear()
            self._history_floor = 0
            self._workers.clear()
        if store is not None:
            store.close()

    # --- status writes -------------------------------------------------------

    async def write_status(
        self,
        snapshot: Resource,
        status: Mapping[str, Any],
        definition: ResourceDefinition,
    ) -> Resource:
        self._capture_async_context()
        if self._closed:
            raise ResourceConflict("resource runtime is shutting down")
        self._sync_external()
        normalized = validate_fields(
            definition.schema.status, status, where="status"
        )
        key = (
            snapshot.kind,
            snapshot.metadata.namespace,
            snapshot.metadata.name,
        )
        with self._lock:
            self._ensure_started_locked()
            current = self._cache.get(key)
            if current is None:
                raise ResourceConflict(
                    f"resource {key[0]}/{key[1]}/{key[2]} is no longer present; "
                    f"status snapshot is stale"
                )
            if current.metadata.resource_version != snapshot.metadata.resource_version:
                raise ResourceConflict(
                    f"resource {key[0]}/{key[1]}/{key[2]} version conflict: "
                    f"stale status snapshot {snapshot.metadata.resource_version}, "
                    f"current {current.metadata.resource_version}"
                )
            if dict(current.status) == normalized:
                return current
            assert self._store is not None
            expected = snapshot.metadata.resource_version
            if self._is_persisted(definition):
                stored = self._store.update_row(
                    key[0],
                    key[1],
                    key[2],
                    expected,
                    spec=dict(current.spec),
                    status=normalized,
                    generation=current.metadata.generation,
                    schema_version=definition.version,
                    schema_hash=definition.schema_hash,
                )
                updated = stored.to_resource()
            else:
                version = self._store.allocate_version()
                updated = self._build_resource(
                    current,
                    spec=dict(current.spec),
                    status=normalized,
                    generation=current.metadata.generation,
                    version=version,
                    schema_version=definition.version,
                    schema_hash=definition.schema_hash,
                )
            self._cache[key] = updated
            event = ResourceEvent(
                op="modified",
                resource=updated,
                resource_version=updated.metadata.resource_version,
            )
        self._record_event(event)
        self._notify(event)
        self._emit_bus(event)
        return updated

    # --- write transaction ---------------------------------------------------

    def _commit_intent(self, intent: ResourceIntent) -> _Commit | None:
        if intent.op not in ("create", "update", "patch", "delete"):
            raise ResourceValidationError(f"unknown intent operation {intent.op!r}")
        with self._lock:
            assert self._store is not None
            definition = self._definitions.get(intent.kind)
            if definition is None:
                known = ", ".join(self._definition_order) or "(none)"
                raise ResourceValidationError(
                    f"unknown resource kind {intent.kind!r}; known: {known}"
                )
            namespace = self._namespace_for(definition, intent.namespace)
            if intent.op == "create":
                return self._create_locked(intent, definition, namespace)
            if intent.op == "delete":
                return self._delete_locked(intent, definition, namespace)
            return self._update_locked(intent, definition, namespace)

    def _namespace_for(self, definition: ResourceDefinition, requested: str) -> str:
        if definition.scope == "user":
            if requested:
                raise ResourceValidationError(
                    f"resource kind {definition.type!r} is user-scoped and uses "
                    f"the empty namespace"
                )
            return ""
        if definition.scope == "session":
            namespace = requested or self._active_session or ""
            if not namespace:
                raise ResourceValidationError(
                    f"session-scoped resource kind {definition.type!r} needs a "
                    f"namespace or an active session"
                )
            return namespace
        return requested or self._runtime_id or ""

    def _create_locked(
        self,
        intent: ResourceIntent,
        definition: ResourceDefinition,
        namespace: str,
    ) -> _Commit:
        if not intent.name:
            raise ResourceValidationError(
                f"creating a {definition.type!r} resource requires a name"
            )
        spec_raw: Any = intent.spec if intent.spec is not None else {}
        if not isinstance(spec_raw, Mapping):
            raise ResourceValidationError("spec must be a mapping")
        spec = validate_fields(definition.schema.spec, spec_raw, where="spec")
        status = validate_fields(
            definition.schema.status, {}, where="status", require_required=False
        )
        key = (definition.type, namespace, intent.name)
        if key in self._cache:
            raise ResourceConflict(
                f"resource {definition.type}/{namespace}/{intent.name} already exists"
            )
        assert self._store is not None
        persisted = self._is_persisted(definition)
        if persisted:
            probe = self._store.get_row(definition.type, namespace, intent.name)
            if probe is not None:
                raise ResourceConflict(
                    f"resource {definition.type}/{namespace}/{intent.name} already exists"
                )
        uid = str(uuid.uuid4())
        created_at = self._clock()
        row = StoredRow(
            kind=definition.type,
            namespace=namespace,
            name=intent.name,
            uid=uid,
            schema_version=definition.version,
            schema_hash=definition.schema_hash,
            labels={},
            annotations={},
            resource_version=0,
            generation=1,
            created_at=created_at,
            spec=spec,
            status=status,
        )
        if persisted:
            stored = self._store.create_row(row)
            resource = stored.to_resource()
        else:
            version = self._store.allocate_version()
            base = row.to_resource()
            resource = replace(
                base, metadata=replace(base.metadata, resource_version=version)
            )
        self._cache[key] = resource
        self._quarantined.discard(key)
        event = ResourceEvent(
            op="added",
            resource=resource,
            resource_version=resource.metadata.resource_version,
        )
        self._record_event(event)
        return _Commit(event=event, resource=resource, spec_changed=True)

    def _update_locked(
        self,
        intent: ResourceIntent,
        definition: ResourceDefinition,
        namespace: str,
    ) -> _Commit | None:
        if not intent.name:
            raise ResourceValidationError(
                f"updating a {definition.type!r} resource requires a name"
            )
        key = (definition.type, namespace, intent.name)
        current = self._cache.get(key)
        if current is None:
            raise ResourceNotFound(
                f"resource {definition.type}/{namespace}/{intent.name} not found"
            )
        expected = (
            current.metadata.resource_version
            if intent.resource_version is None
            else intent.resource_version
        )
        if expected != current.metadata.resource_version:
            raise ResourceConflict(
                f"resource {key[0]}/{key[1]}/{key[2]} version conflict: "
                f"expected {expected}, current {current.metadata.resource_version}"
            )
        if intent.spec is None:
            raise ResourceValidationError(f"{intent.op} requires spec")
        raw_spec: Any = intent.spec
        if not isinstance(raw_spec, Mapping):
            raise ResourceValidationError("spec must be a mapping")
        if intent.op == "patch":
            merged: dict[str, Any] = dict(current.spec)
            merged.update(raw_spec)
            spec_raw: Mapping[str, Any] = merged
        else:
            spec_raw = raw_spec
        spec = validate_fields(definition.schema.spec, spec_raw, where="spec")
        self._check_immutable(definition, current.spec, spec)
        if spec == dict(current.spec):
            return None
        generation = current.metadata.generation + 1
        version = self._update_row_locked(
            definition,
            current,
            spec=spec,
            status=dict(current.status),
            generation=generation,
            expected=current.metadata.resource_version,
        )
        event = ResourceEvent(
            op="modified",
            resource=version,
            resource_version=version.metadata.resource_version,
        )
        self._record_event(event)
        return _Commit(
            event=event,
            resource=version,
            previous=current,
            spec_changed=True,
        )

    def _delete_locked(
        self,
        intent: ResourceIntent,
        definition: ResourceDefinition,
        namespace: str,
    ) -> _Commit:
        if not intent.name:
            raise ResourceValidationError(
                f"deleting a {definition.type!r} resource requires a name"
            )
        key = (definition.type, namespace, intent.name)
        current = self._cache.get(key)
        quarantined_row: StoredRow | None = None
        if current is None and key in self._quarantined:
            assert self._store is not None
            quarantined_row = self._store.get_row(key[0], key[1], key[2])
            if quarantined_row is not None:
                current = quarantined_row.to_resource()
        if current is None:
            raise ResourceNotFound(
                f"resource {definition.type}/{namespace}/{intent.name} not found"
            )
        expected = (
            current.metadata.resource_version
            if intent.resource_version is None
            else intent.resource_version
        )
        if expected != current.metadata.resource_version:
            raise ResourceConflict(
                f"resource {key[0]}/{key[1]}/{key[2]} version conflict: "
                f"expected {expected}, current {current.metadata.resource_version}"
            )
        assert self._store is not None
        if self._is_persisted(definition):
            old, version = self._store.delete_row(
                key[0], key[1], key[2], expected
            )
            resource = old.to_resource()
            del current
        else:
            resource = current
            version = self._store.allocate_version()
        self._cache.pop(key, None)
        self._quarantined.discard(key)
        if quarantined_row is not None:
            self._quarantine_pending = [
                item
                for item in self._quarantine_pending
                if (item.kind, item.metadata.namespace, item.metadata.name) != key
            ]
        event = ResourceEvent(
            op="deleted",
            resource=resource,
            resource_version=version,
        )
        self._record_event(event)
        return _Commit(event=event, resource=resource)

    def _update_row_locked(
        self,
        definition: ResourceDefinition,
        current: Resource,
        *,
        spec: dict[str, Any],
        status: dict[str, Any],
        generation: int,
        expected: int,
    ) -> Resource:
        key = (
            current.kind,
            current.metadata.namespace,
            current.metadata.name,
        )
        assert self._store is not None
        if self._is_persisted(definition):
            stored = self._store.update_row(
                key[0],
                key[1],
                key[2],
                expected,
                spec=spec,
                status=status,
                generation=generation,
                schema_version=definition.version,
                schema_hash=definition.schema_hash,
            )
            updated = stored.to_resource()
        else:
            version = self._store.allocate_version()
            updated = self._build_resource(
                current,
                spec=spec,
                status=status,
                generation=generation,
                version=version,
                schema_version=definition.version,
                schema_hash=definition.schema_hash,
            )
        self._cache[key] = updated
        return updated

    def _build_resource(
        self,
        current: Resource,
        *,
        spec: dict[str, Any],
        status: dict[str, Any],
        generation: int,
        version: int,
        schema_version: str,
        schema_hash: str,
    ) -> Resource:
        meta = replace(
            current.metadata,
            resource_version=version,
            generation=generation,
            schema_version=schema_version,
            schema_hash=schema_hash,
        )
        return Resource(
            kind=current.kind,
            metadata=meta,
            spec=MappingProxyType(spec),
            status=MappingProxyType(status),
        )

    def _check_immutable(
        self,
        definition: ResourceDefinition,
        old_spec: Mapping[str, Any],
        new_spec: Mapping[str, Any],
    ) -> None:
        for path in sorted(definition.immutable):
            old = _lookup_path(old_spec, path)
            new = _lookup_path(new_spec, path)
            if old != new:
                raise ResourceValidationError(
                    f"spec.{path}: immutable field cannot change"
                )

    # --- actions -------------------------------------------------------------

    async def _apply_action(self, intent: ResourceIntent) -> IntentReply:
        with self._lock:
            definition = self._definitions.get(intent.kind)
            if definition is None:
                known = ", ".join(self._definition_order) or "(none)"
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=f"unknown resource kind {intent.kind!r}; known: {known}",
                    error_code="unknown_kind",
                )
            action = definition.action(intent.action)
            if action is None:
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=f"unknown action {intent.action!r} for {intent.kind!r}",
                    error_code="unknown_action",
                )
            controller = self._controllers.get(intent.kind)
            if controller is None:
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=f"no controller registered for resource kind {intent.kind!r}",
                    error_code="no_controller",
                )
            try:
                args = validate_action_args(action, intent.args)
            except ResourceValidationError as exc:
                message = str(exc)
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=message,
                    error_code="validation",
                    error_field=_error_field(message),
                )
            if action.kind_level:
                key = (intent.kind, intent.namespace, intent.name)
            else:
                try:
                    namespace = self._namespace_for(definition, intent.namespace)
                except ResourceValidationError as exc:
                    message = str(exc)
                    return IntentReply(
                        request_id=intent.request_id,
                        ok=False,
                        error=message,
                        error_code="validation",
                        error_field=_error_field(message),
                    )
                key = (intent.kind, namespace, intent.name)
            lock_key = intent.kind if action.kind_level else repr(key)
            lock = self._action_locks.get(lock_key)
            if lock is None:
                lock = anyio.Lock()
                self._action_locks[lock_key] = lock
            target = None if action.kind_level else self._cache.get(key)
        if self._closed:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error="resource runtime is shutting down",
                error_code="unavailable",
            )
        if not action.kind_level and target is None:
            return IntentReply(
                request_id=intent.request_id,
                ok=False,
                error=f"resource {key[0]}/{key[1]}/{key[2]} not found",
                error_code="not_found",
            )
        async with lock:
            if not action.kind_level:
                with self._lock:
                    target = self._cache.get(key)
                if target is None:
                    return IntentReply(
                        request_id=intent.request_id,
                        ok=False,
                        error=f"resource {key[0]}/{key[1]}/{key[2]} not found",
                        error_code="not_found",
                    )
            api = _ReconcileApi(self, target or _empty_resource(intent.kind), definition)
            try:
                result = await controller.on_action(target, action.name, args, api)
            except ActionRejected as exc:
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=str(exc),
                    error_code="rejected",
                )
            except ResourceValidationError as exc:
                message = str(exc)
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=message,
                    error_code="validation",
                    error_field=_error_field(message),
                )
            except ResourceConflict as exc:
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=str(exc),
                    error_code="conflict",
                )
            except anyio.get_cancelled_exc_class():
                raise
            except Exception as exc:
                self._emit_error(exc)
                return IntentReply(
                    request_id=intent.request_id,
                    ok=False,
                    error=str(exc),
                    error_code="internal",
                )
        return _action_reply(intent.request_id, result)

    async def _run_on_deleted(
        self, controller: ResourceController, resource: Resource
    ) -> None:
        try:
            await controller.on_deleted(resource)
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:
            self._emit_error(exc)

    # --- reconcile workers ---------------------------------------------------

    def _enqueue(self, key: ResourceKey) -> None:
        with self._lock:
            if self._closed or key not in self._cache:
                return
            worker = self._workers.get(key)
            if worker is not None:
                if worker.running:
                    worker.rerun = True
                else:
                    worker.pending = True
                return
            if self._task_group is None:
                return
            worker = _ReconcileWorker(key=key)
            self._workers[key] = worker
        self._task_group.start_soon(self._worker_loop, worker)

    async def _worker_loop(self, worker: _ReconcileWorker) -> None:
        scope = anyio.CancelScope()
        with self._lock:
            worker.scope = scope
            if worker.cancel_requested:
                scope.cancel()
        try:
            with scope:
                await self._worker_body(worker)
        except anyio.get_cancelled_exc_class():
            pass
        finally:
            with self._lock:
                self._workers.pop(worker.key, None)
            worker.done.set()

    async def _worker_body(self, worker: _ReconcileWorker) -> None:
        while True:
            with self._lock:
                if self._closed or worker.cancel_requested:
                    return
                if not (worker.pending or worker.rerun or worker.retrying):
                    return
                delay = 0.0
                if worker.retrying and not (worker.pending or worker.rerun):
                    delay = min(
                        constants.RESOURCE_BACKOFF_BASE
                        * (2 ** max(worker.attempts - 1, 0)),
                        constants.RESOURCE_BACKOFF_CAP,
                    )
            if delay > 0:
                await anyio.sleep(delay)
            with self._lock:
                if self._closed or worker.cancel_requested:
                    return
                worker.pending = False
                worker.rerun = False
                worker.retrying = False
                if worker.key not in self._cache:
                    return
                resource = self._cache[worker.key]
                definition = self._definitions.get(worker.key[0])
                controller = self._controllers.get(worker.key[0])
            if definition is None or controller is None:
                with self._lock:
                    if not (worker.pending or worker.rerun or worker.retrying):
                        return
                continue
            api = _ReconcileApi(self, resource, definition)
            failure: Exception | None = None
            with self._lock:
                worker.running = True
            try:
                semaphore = self._semaphore_for(definition)
                async with semaphore:
                    await controller.reconcile(resource, api)
            except anyio.get_cancelled_exc_class():
                raise
            except Exception as exc:
                failure = exc
            finally:
                with self._lock:
                    worker.running = False
            with self._lock:
                if api.stale:
                    worker.rerun = True
                if failure is not None:
                    worker.attempts += 1
                    worker.retrying = True
                else:
                    worker.attempts = 0
                keep_going = worker.pending or worker.rerun or worker.retrying
            if failure is not None and not isinstance(failure, ResourceConflict):
                self._emit_error(failure)
            if not keep_going:
                return

    def _semaphore_for(self, definition: ResourceDefinition) -> anyio.Semaphore:
        with self._lock:
            semaphore = self._kind_semaphores.get(definition.type)
            if semaphore is None:
                semaphore = anyio.Semaphore(max(1, definition.concurrency))
                self._kind_semaphores[definition.type] = semaphore
            return semaphore

    async def _reconcile_inline(self, key: ResourceKey) -> None:
        """Run reconcile in the caller's task when no task group is supplied."""
        for _ in range(8):
            with self._lock:
                if self._closed or key not in self._cache:
                    return
                resource = self._cache[key]
                definition = self._definitions.get(key[0])
                controller = self._controllers.get(key[0])
            if definition is None or controller is None:
                return
            api = _ReconcileApi(self, resource, definition)
            try:
                semaphore = self._semaphore_for(definition)
                async with semaphore:
                    await controller.reconcile(resource, api)
            except anyio.get_cancelled_exc_class():
                raise
            except ResourceConflict:
                if api.stale:
                    continue
                return
            except Exception as exc:
                self._emit_error(exc)
                return
            if not api.stale:
                return

    def _cancel_worker_locked(self, key: ResourceKey) -> None:
        worker = self._workers.get(key)
        if worker is None:
            return
        worker.cancel_requested = True
        worker.pending = False
        worker.rerun = False
        worker.retrying = False
        if worker.scope is not None:
            worker.scope.cancel()

    async def _wait_worker(
        self, worker: _ReconcileWorker, *, timeout: float = 2.0
    ) -> None:
        with anyio.move_on_after(timeout):
            await worker.done.wait()

    # --- watch / history / events -------------------------------------------

    def _record_event(self, event: ResourceEvent) -> None:
        with self._lock:
            self._cache_version = max(self._cache_version, event.resource_version)
            self._history.append(event)
            overflow = len(self._history) - constants.RESOURCE_HISTORY_LIMIT
            if overflow > 0:
                dropped = self._history[:overflow]
                del self._history[:overflow]
                self._history_floor = max(
                    self._history_floor,
                    max(item.resource_version for item in dropped),
                )

    def _prune_history_locked(
        self, predicate: Callable[[ResourceEvent], bool]
    ) -> None:
        removed = [event for event in self._history if predicate(event)]
        if not removed:
            return
        kept = [event for event in self._history if not predicate(event)]
        self._history.clear()
        self._history.extend(kept)
        self._history_floor = max(
            self._history_floor,
            max(event.resource_version for event in removed),
        )

    def _notify(self, event: ResourceEvent) -> None:
        with self._lock:
            entries = [
                entry
                for entry in self._watchers
                if not entry.cancelled
                and event.resource_version > entry.since
                and id(event) not in entry.replayed
                and self._matches(
                    event, kind=entry.kind, namespace=entry.namespace
                )
            ]
            # Buffer live events for watchers still replaying their attach-time
            # snapshot; the replay loop drains them in version order afterwards.
            for entry in entries:
                if entry.replaying:
                    entry.pending.append(event)
            direct = [
                entry
                for entry in entries
                if not entry.replaying and not entry.cancelled
            ]
        for entry in direct:
            with self._lock:
                if entry.cancelled or id(event) in entry.replayed:
                    continue
            self._call_watcher(entry, event)

    def _call_watcher(self, entry: _WatchEntry, event: ResourceEvent) -> None:
        with self._lock:
            if entry.cancelled:
                return
        with contextlib.suppress(Exception):
            entry.handler(event)

    @staticmethod
    def _matches(
        event: ResourceEvent,
        *,
        kind: str | None,
        namespace: str,
    ) -> bool:
        return (
            (kind is None or event.resource.kind == kind)
            and (
                namespace == ""
                or event.resource.metadata.namespace == namespace
            )
        )

    @staticmethod
    def _mark_watch_cancelled(entry: _WatchEntry) -> None:
        entry.cancelled = True
        if entry.wrapper is not None:
            entry.wrapper.cancelled = True

    def _cancel_watch(self, entry: _WatchEntry) -> None:
        with self._lock:
            self._mark_watch_cancelled(entry)
            if entry in self._watchers:
                self._watchers.remove(entry)

    def _emit_bus(self, event: ResourceEvent) -> None:
        if self._emit is None:
            return
        kind = _BUS_EVENT_KIND.get(event.op)
        if kind is None:
            return
        detail = {
            "kind": event.resource.kind,
            "namespace": event.resource.metadata.namespace,
            "name": event.resource.metadata.name,
            "resource_version": event.resource_version,
        }
        with contextlib.suppress(Exception):
            self._emit(Event(kind=kind, detail=detail))

    def _emit_error(self, exc: BaseException) -> None:
        if self._emit is None:
            return
        with contextlib.suppress(Exception):
            self._emit(
                Event(
                    kind=EventKind.ERROR,
                    detail={"category": "resource", "text": str(exc)},
                )
            )

    # --- external (other process) changes -----------------------------------

    def _sync_external(self) -> None:
        with self._lock:
            if not self._started or self._store is None:
                return
            version = self._store.data_version()
            if version == self._data_version:
                return
            self._data_version = version
            events = self._reload_external_locked()
        self._deliver_external(events)

    def _deliver_external(self, events: list[ResourceEvent]) -> None:
        current = threading.get_ident()
        on_loop = self._async_thread is None or current == self._async_thread
        for event in sorted(events, key=lambda item: item.resource_version):
            self._record_event(event)
            if on_loop or self._thread_dispatch is None:
                self._notify(event)
            else:
                with contextlib.suppress(Exception):
                    self._thread_dispatch(lambda item=event: self._notify(item))

    def _poll_thread_main(self) -> None:
        while not self._poll_stop.wait(constants.RESOURCE_POLL_INTERVAL):
            if self._closed:
                return
            try:
                self._sync_external()
            except Exception:
                return

    def _reload_external_locked(self) -> list[ResourceEvent]:
        assert self._store is not None
        events: list[ResourceEvent] = []
        # Rows and version come from one read snapshot, so the cached rows and
        # the version `list()` returns always describe the same store state.
        all_rows, snapshot_version = self._store.list_rows()
        by_target: dict[tuple[str, str], list[StoredRow]] = {}
        for row in all_rows:
            by_target.setdefault((row.kind, row.namespace), []).append(row)
        for definition in self._definitions.values():
            if not self._is_persisted(definition):
                continue
            namespaces: list[str] = []
            if definition.scope == "user":
                namespaces.append("")
            elif definition.scope == "session" and self._active_session:
                namespaces.append(self._active_session)
            for namespace in namespaces:
                rows = by_target.get((definition.type, namespace), ())
                desired: dict[ResourceKey, Resource] = {}
                for row in rows:
                    validated = self._validate_row(row, definition)
                    if validated is None:
                        continue
                    desired[row.key] = self._row_resource(row, *validated)
                known_keys = [
                    key
                    for key in self._cache
                    if key[0] == definition.type and key[1] == namespace
                ]
                for key in known_keys:
                    if key not in desired:
                        old = self._cache.pop(key)
                        events.append(
                            ResourceEvent(
                                op="deleted",
                                resource=old,
                                resource_version=snapshot_version,
                            )
                        )
                for key, resource in desired.items():
                    old = self._cache.get(key)
                    if old is None:
                        self._cache[key] = resource
                        events.append(
                            ResourceEvent(
                                op="added",
                                resource=resource,
                                resource_version=resource.metadata.resource_version,
                            )
                        )
                    elif (
                        dict(old.spec) != dict(resource.spec)
                        or dict(old.status) != dict(resource.status)
                        or old.metadata.generation != resource.metadata.generation
                        or old.metadata.resource_version
                        != resource.metadata.resource_version
                    ):
                        self._cache[key] = resource
                        events.append(
                            ResourceEvent(
                                op="modified",
                                resource=resource,
                                resource_version=resource.metadata.resource_version,
                            )
                        )
        self._cache_version = max(self._cache_version, snapshot_version)
        return events

    # --- startup, loading and validation -------------------------------------

    def _ensure_started_locked(self) -> None:
        if self._started:
            return
        self._capture_async_context()
        self._started = True
        self._start_store_locked()
        seen: dict[str, str] = {}
        for definition in builtin_definitions():
            self._register_definition_locked(CORE_OWNER, definition)
            seen[definition.type] = CORE_OWNER
            controller = _BUILTIN_CONTROLLERS.get(definition.kind)
            if controller is not None:
                self._controllers[definition.type] = controller
                self._controller_owner[definition.type] = CORE_OWNER
        for loaded in self._resources:
            self._register_loaded_locked(loaded, seen=seen)
        assert self._store is not None
        self._data_version = self._store.data_version()
        self._history_floor = max(
            self._history_floor, self._store.current_version()
        )
        if isinstance(self._store, SQLiteStore):
            if self._task_group is not None:
                with contextlib.suppress(Exception):
                    self._task_group.start_soon(self._poll_loop)
            elif self._poll_thread is None:
                self._poll_thread = threading.Thread(
                    target=self._poll_thread_main,
                    name="coco-resource-poll",
                    daemon=True,
                )
                self._poll_thread.start()

    def _start_store_locked(self) -> None:
        if self._store is not None:
            return
        home: Path | None = (
            self._state_home() if callable(self._state_home) else self._state_home
        )
        self._store = store_for_state_home(home)

    def _restore_owner_locked(self, owner: str) -> None:
        for loaded in self._resources:
            if loaded.owner != owner:
                continue
            self._migrations[loaded.owner] = loaded.migrations
            self._verify_migration_checksums_locked(loaded)
            for definition in loaded.definitions:
                if definition.type in self._definitions:
                    continue
                self._register_definition_locked(owner, definition)
                if definition.retention != "ephemeral":
                    if definition.scope == "user":
                        self._load_persisted_locked(definition, "")
                    elif definition.scope == "session" and self._active_session:
                        self._load_persisted_locked(definition, self._active_session)

    def _register_loaded_locked(
        self,
        loaded: LoadedPluginResources,
        *,
        seen: dict[str, str] | None = None,
    ) -> None:
        self._migrations[loaded.owner] = loaded.migrations
        self._verify_migration_checksums_locked(loaded)
        for definition in loaded.definitions:
            existing = self._definitions.get(definition.type)
            owner = self._definition_owner.get(definition.type)
            if existing is not None or (seen is not None and definition.type in seen):
                raise ContractViolation(
                    f"duplicate resource type {definition.type!r}: declared by "
                    f"{owner or (seen.get(definition.type) if seen is not None else None)!r} "
                    f"and {loaded.owner!r}"
                )
            self._register_definition_locked(loaded.owner, definition)
            if seen is not None:
                seen[definition.type] = loaded.owner
            if self._is_persisted(definition) and definition.scope == "user":
                self._load_persisted_locked(definition, "")

    def _register_definition_locked(
        self, owner: str, definition: ResourceDefinition
    ) -> None:
        if definition.type in self._definitions:
            raise ContractViolation(
                f"duplicate resource type {definition.type!r}"
            )
        self._definitions[definition.type] = definition
        self._definition_owner[definition.type] = owner
        self._definition_order.append(definition.type)

    def _load_persisted_locked(
        self, definition: ResourceDefinition, namespace: str
    ) -> list[ResourceKey]:
        assert self._store is not None
        loaded_keys: list[ResourceKey] = []
        owner = self._definition_owner.get(definition.type, CORE_OWNER)
        loaded_resources = self._loaded_for_owner(owner)
        dirs = loaded_resources.migrations if loaded_resources is not None else ()
        rows, version = self._store.list_rows(
            kind=definition.type, namespace=namespace
        )
        self._cache_version = max(self._cache_version, version)
        up_groups: dict[str, list[StoredRow]] = {}
        down_groups: dict[str, list[StoredRow]] = {}
        for row in sorted(rows, key=lambda item: item.resource_version):
            # An instance stamped with a newer plugin version is an explicit
            # downgrade (the plugin distribution was rolled back). Its paired
            # down migrations run for the version range even when the current
            # schema would still validate the row, so data introduced by the
            # newer version is cleaned up.
            if _version_newer(row.schema_version, definition.version):
                down_groups.setdefault(row.schema_version, []).append(row)
                continue
            validated = self._validate_row(row, definition)
            if validated is not None:
                resource: Resource
                if (
                    row.schema_version != definition.version
                    or row.schema_hash != definition.schema_hash
                    or (
                        row.schema_hash == definition.schema_hash
                        and (row.spec != validated[0] or row.status != validated[1])
                    )
                ):
                    stored = self._restamp_row_locked(row, definition, validated)
                    if stored is None:
                        continue
                    row = stored
                    resource = self._row_resource(row, *validated)
                else:
                    resource = self._row_resource(row, *validated)
                self._cache[row.key] = resource
                self._quarantined.discard(row.key)
                loaded_keys.append(row.key)
                continue
            up_groups.setdefault(row.schema_version, []).append(row)
        for old_version in sorted(up_groups, key=_version_sort_key):
            self._migrate_group_locked(
                definition,
                owner,
                dirs,
                old_version,
                up_groups[old_version],
                loaded_keys,
                direction="up",
                current_version=definition.version,
            )
        for old_version in sorted(down_groups, key=_version_sort_key, reverse=True):
            self._migrate_group_locked(
                definition,
                owner,
                dirs,
                old_version,
                down_groups[old_version],
                loaded_keys,
                direction="down",
                current_version=definition.version,
            )
        return loaded_keys

    def _restamp_row_locked(
        self,
        row: StoredRow,
        definition: ResourceDefinition,
        validated: tuple[dict[str, Any], dict[str, Any]],
    ) -> StoredRow | None:
        assert self._store is not None
        if (
            row.schema_version == definition.version
            and row.schema_hash == definition.schema_hash
            and row.spec == validated[0]
            and row.status == validated[1]
        ):
            return row
        try:
            stored = self._store.update_row(
                row.kind,
                row.namespace,
                row.name,
                row.resource_version,
                spec=validated[0],
                status=validated[1],
                generation=row.generation,
                schema_version=definition.version,
                schema_hash=definition.schema_hash,
            )
        except (ResourceConflict, ResourceNotFound) as exc:
            self._quarantine_rows_locked(
                definition,
                [row],
                exc,
                old_version=row.schema_version,
                emit_error=True,
            )
            return None
        self._cache_version = max(self._cache_version, stored.resource_version)
        return stored

    def _migrate_group_locked(
        self,
        definition: ResourceDefinition,
        owner: str,
        dirs: Sequence[MigrationDirSpec],
        old_version: str,
        rows: list[StoredRow],
        loaded_keys: list[ResourceKey],
        *,
        direction: str = "up",
        current_version: str | None = None,
    ) -> None:
        assert self._store is not None
        target_version = definition.version if current_version is None else current_version

        def checksum_of(file: Any) -> str | None:
            assert self._store is not None
            return self._store.migration_checksum(
                owner,
                file.target_version,
                file.name,
                direction=file.direction,
            )

        try:
            working = apply_migration_group(
                rows,
                dirs,
                owner=owner,
                old_version=old_version,
                checksum_of=checksum_of,
                current_version=target_version,
                direction=direction,
            )
            original_by_key = {row.key: row for row in rows}
            working_by_key = {item.key: item for item in working}
            updates: list[StoredRow] = []
            inserts: list[StoredRow] = []
            for item in working:
                kind_definition = self._definitions.get(item.kind)
                if (
                    kind_definition is None
                    or self._definition_owner.get(item.kind) != owner
                ):
                    raise MigrationError(
                        f"migration produced unknown or foreign resource kind {item.kind!r}"
                    )
                spec = validate_fields(
                    kind_definition.schema.spec, item.spec, where="spec"
                )
                status = validate_fields(
                    kind_definition.schema.status,
                    item.status,
                    where="status",
                    require_required=False,
                )
                original = original_by_key.get(item.key)
                if original is not None:
                    generation = original.generation + (
                        1 if spec != original.spec else 0
                    )
                    updates.append(
                        StoredRow(
                            kind=item.kind,
                            namespace=item.namespace,
                            name=item.name,
                            uid=original.uid,
                            schema_version=kind_definition.version,
                            schema_hash=kind_definition.schema_hash,
                            labels=dict(original.labels),
                            annotations=dict(original.annotations),
                            resource_version=original.resource_version,
                            generation=generation,
                            created_at=original.created_at,
                            spec=spec,
                            status=status,
                        )
                    )
                else:
                    inserts.append(
                        StoredRow(
                            kind=item.kind,
                            namespace=item.namespace,
                            name=item.name,
                            uid=str(uuid.uuid4()),
                            schema_version=kind_definition.version,
                            schema_hash=kind_definition.schema_hash,
                            labels={},
                            annotations={},
                            resource_version=0,
                            generation=1,
                            created_at=self._clock(),
                            spec=spec,
                            status=status,
                        )
                    )
            delete_keys = [
                key for key in original_by_key if key not in working_by_key
            ]
            updated_rows, inserted_rows, deleted_rows = self._store.replace_rows(
                updates, inserts, delete_keys
            )
        except Exception as exc:
            self._quarantine_rows_locked(
                definition,
                rows,
                exc,
                old_version=old_version,
                emit_error=True,
            )
            return
        # The group succeeded: record its applied files as immutable.
        now = self._clock()
        for file in pending_files(
            dirs,
            old_version,
            current_version=target_version,
            direction=direction,
        ):
            recorded = self._store.migration_checksum(
                owner,
                file.target_version,
                file.name,
                direction=file.direction,
            )
            if recorded is not None and recorded != file.checksum:
                continue
            self._store.record_migration(
                owner,
                file.target_version,
                file.name,
                file.checksum,
                now,
                direction=file.direction,
            )
        events: list[ResourceEvent] = []
        for old_row, deletion_version in deleted_rows:
            self._cache.pop(old_row.key, None)
            self._quarantined.discard(old_row.key)
            events.append(
                ResourceEvent(
                    op="deleted",
                    resource=old_row.to_resource(),
                    resource_version=deletion_version,
                )
            )
        for new_row in updated_rows:
            resource = new_row.to_resource()
            self._cache[new_row.key] = resource
            self._quarantined.discard(new_row.key)
            loaded_keys.append(new_row.key)
            events.append(
                ResourceEvent(
                    op="modified",
                    resource=resource,
                    resource_version=new_row.resource_version,
                )
            )
        for new_row in inserted_rows:
            resource = new_row.to_resource()
            self._cache[new_row.key] = resource
            self._quarantined.discard(new_row.key)
            loaded_keys.append(new_row.key)
            events.append(
                ResourceEvent(
                    op="added",
                    resource=resource,
                    resource_version=new_row.resource_version,
                )
            )
        for key in [row.key for row in rows]:
            self._quarantined.discard(key)
        for event in sorted(events, key=lambda item: item.resource_version):
            self._record_event(event)
            self._notify(event)
            self._emit_bus(event)

    def _quarantine_rows_locked(
        self,
        definition: ResourceDefinition,
        rows: list[StoredRow],
        exc: BaseException,
        *,
        old_version: str,
        emit_error: bool,
    ) -> None:
        for row in rows:
            self._cache.pop(row.key, None)
            self._quarantined.add(row.key)
            resource = row.to_resource()
            if not any(
                (item.kind, item.metadata.namespace, item.metadata.name) == row.key
                for item in self._quarantine_pending
            ):
                self._quarantine_pending.append(resource)
        if emit_error and self._emit is not None:
            text = (
                f"quarantined {len(rows)} {definition.type} resource(s) at "
                f"schema version {old_version!r}: {exc}"
            )
            with contextlib.suppress(Exception):
                self._emit(
                    Event(
                        kind=EventKind.ERROR,
                        detail={"category": "resource", "text": text},
                    )
                )

    async def _process_quarantine(self) -> None:
        with self._lock:
            pending = list(self._quarantine_pending)
            self._quarantine_pending.clear()
        if not pending:
            return
        changed_keys: list[ResourceKey] = []
        for resource in pending:
            key = self._key_of(resource)
            with self._lock:
                if key not in self._quarantined:
                    continue
                definition = self._definitions.get(resource.kind)
                controller = self._controllers.get(resource.kind)
                migrate = getattr(controller, "migrate", None) if controller else None
                if definition is None or not callable(migrate):
                    self._quarantine_pending.append(resource)
                    continue
            api = _ReconcileApi(self, resource, definition)
            migrate_fn: Any = migrate
            try:
                result: Any = await migrate_fn(resource, api)
            except anyio.get_cancelled_exc_class():
                raise
            except Exception as exc:
                self._emit_error(exc)
                continue
            if result is None:
                continue
            if not isinstance(result, Mapping):
                self._emit_error(
                    ResourceValidationError(
                        "controller migrate must return None or a mapping with spec/status"
                    )
                )
                continue
            try:
                spec = validate_fields(
                    definition.schema.spec,
                    result.get("spec", dict(resource.spec)),
                    where="spec",
                )
                status = validate_fields(
                    definition.schema.status,
                    result.get("status", dict(resource.status)),
                    where="status",
                )
            except ResourceValidationError as exc:
                self._emit_error(exc)
                continue
            with self._lock:
                if key not in self._quarantined or self._store is None:
                    continue
                row = self._store.get_row(*key)
                if row is None:
                    self._quarantined.discard(key)
                    continue
                generation = row.generation + (1 if spec != row.spec else 0)
                try:
                    stored = self._store.update_row(
                        key[0],
                        key[1],
                        key[2],
                        row.resource_version,
                        spec=spec,
                        status=status,
                        generation=generation,
                        schema_version=definition.version,
                        schema_hash=definition.schema_hash,
                    )
                except (ResourceConflict, ResourceNotFound) as exc:
                    self._emit_error(exc)
                    continue
                updated = stored.to_resource()
                self._cache[key] = updated
                self._quarantined.discard(key)
                self._quarantine_pending = [
                    item
                    for item in self._quarantine_pending
                    if self._key_of(item) != key
                ]
                event = ResourceEvent(
                    op="modified",
                    resource=updated,
                    resource_version=updated.metadata.resource_version,
                )
                self._record_event(event)
                self._notify(event)
                self._emit_bus(event)
                changed_keys.append(key)
        if self._task_group is not None:
            for key in changed_keys:
                if self._controller_for(key[0]) is not None:
                    self._enqueue(key)

    def _loaded_for_owner(self, owner: str) -> LoadedPluginResources | None:
        for loaded in self._resources:
            if loaded.owner == owner:
                return loaded
        return None

    def _verify_migration_checksums_locked(
        self, loaded: LoadedPluginResources
    ) -> None:
        assert self._store is not None
        for directory in loaded.migrations:
            for file in directory.files:
                candidates = [file]
                if file.down is not None:
                    candidates.append(file.down)
                for candidate in candidates:
                    recorded = self._store.migration_checksum(
                        loaded.owner,
                        candidate.target_version,
                        candidate.name,
                        direction=candidate.direction,
                    )
                    if recorded is None or recorded == candidate.checksum:
                        continue
                    marker = (
                        loaded.owner,
                        candidate.direction,
                        candidate.target_version,
                        candidate.name,
                    )
                    if marker in self._reported_migration_errors:
                        continue
                    self._reported_migration_errors.add(marker)
                    if self._emit is not None:
                        with contextlib.suppress(Exception):
                            self._emit(
                                Event(
                                    kind=EventKind.ERROR,
                                    detail={
                                        "category": "resource",
                                        "text": (
                                            f"migration {loaded.owner} {candidate.direction} "
                                            f"{candidate.target_version}/{candidate.name} "
                                            f"checksum changed: recorded {recorded}, "
                                            f"current {candidate.checksum}; "
                                            f"skipping this migration"
                                        ),
                                    },
                                )
                            )

    def _validate_row(
        self, row: StoredRow, definition: ResourceDefinition
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        try:
            spec = validate_fields(
                definition.schema.spec, row.spec, where="spec"
            )
            status = validate_fields(
                definition.schema.status,
                row.status,
                where="status",
                require_required=False,
            )
        except ResourceValidationError:
            return None
        return spec, status

    def _row_resource(
        self,
        row: StoredRow,
        spec: dict[str, Any],
        status: dict[str, Any],
    ) -> Resource:
        return Resource(
            kind=row.kind,
            metadata=ObjectMeta(
                uid=row.uid,
                resource_version=row.resource_version,
                generation=row.generation,
                labels=MappingProxyType(dict(row.labels)),
                annotations=MappingProxyType(dict(row.annotations)),
                created_at=row.created_at,
                schema_version=row.schema_version,
                schema_hash=row.schema_hash,
                namespace=row.namespace,
                name=row.name,
            ),
            spec=MappingProxyType(spec),
            status=MappingProxyType(status),
        )

    def _leave_session_locked(self, namespace: str) -> None:
        session_kinds = {
            kind
            for kind, definition in self._definitions.items()
            if definition.scope == "session"
        }
        for key in list(self._cache):
            kind, ns, _ = key
            if ns != namespace:
                continue
            definition = self._definitions.get(kind)
            if definition is None or definition.scope != "session":
                continue
            self._cache.pop(key, None)
            if key in self._workers:
                self._cancel_worker_locked(key)
        if self._active_session == namespace:
            self._active_session = None
        self._prune_history_locked(
            lambda event: event.resource.metadata.namespace == namespace
            and event.resource.kind in session_kinds
        )

    async def _poll_loop(self) -> None:
        scope = anyio.CancelScope()
        with self._lock:
            self._poll_scope = scope
            if self._closed:
                scope.cancel()
        try:
            with scope:
                while True:
                    await anyio.sleep(constants.RESOURCE_POLL_INTERVAL)
                    with self._lock:
                        if self._closed:
                            return
                    self._sync_external()
        except anyio.get_cancelled_exc_class():
            pass

    # --- small helpers -------------------------------------------------------

    def _is_persisted(self, definition: ResourceDefinition) -> bool:
        return definition.retention in ("session", "durable")

    def _definition_for(self, kind: str) -> ResourceDefinition | None:
        with self._lock:
            return self._definitions.get(kind)

    def _controller_for(self, kind: str) -> ResourceController | None:
        with self._lock:
            return self._controllers.get(kind)

    @staticmethod
    def _key_of(resource: Resource) -> ResourceKey:
        return (
            resource.kind,
            resource.metadata.namespace,
            resource.metadata.name,
        )


def _version_newer(instance_version: str, definition_version: str) -> bool:
    try:
        return Version(instance_version) > Version(definition_version)
    except Exception:
        return False


def _version_sort_key(value: str) -> tuple[int, Any]:
    try:
        return (0, Version(value))
    except InvalidVersion:
        return (1, value)


def _empty_resource(kind: str) -> Resource:
    return Resource(
        kind=kind,
        metadata=ObjectMeta(),
        spec=MappingProxyType({}),
        status=MappingProxyType({}),
    )


def _lookup_path(mapping: Mapping[str, Any], path: str) -> Any:
    current: Any = mapping
    for segment in path.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return MISSING
        current = current[segment]
    return current


__all__ = [
    "MemoryStore",
    "NoticeController",
    "ResourceRuntime",
    "SQLiteStore",
    "StatusItemController",
    "StoredRow",
]
