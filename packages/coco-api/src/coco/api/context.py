"""The Context protocol: everything a plugin can see of the core.

The protocol is contract; the implementation is the core's ``RealContext``,
which owns the capability table, the hook registry and the ownership ledger.
Runtime owns the task group and the setup / teardown sequence around it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, overload

import pluggy
from coco.api.assembly import ProjectRef
from coco.api.config import Section
from coco.api.models import Event

if TYPE_CHECKING:
    from coco.api.resources import (
        IntentReply,
        Resource,
        ResourceApi,
        ResourceController,
        ResourceDefinition,
        ResourceEvent,
        ResourceIntent,
        ResourceWatch,
    )

T = TypeVar("T")
SectionT = TypeVar("SectionT", bound=Section)
ShutdownCallback = Callable[[], Awaitable[None] | None]
EventHandler = Callable[[Event], Awaitable[None]]


class Subscription(Protocol):
    """One subscriber's stream.

    ``stream`` names it, scoped to the plugin that created it, so a log line
    can be attributed to a stream even when several plugins handle the same
    causal chain. ``cancelled`` turns true once :meth:`cancel` ran (or the
    plugin was disposed).
    """

    stream: str
    #: True after :meth:`cancel`; delivery stops, the backlog is dropped.
    cancelled: bool

    def cancel(self) -> None:
        """Stop delivery, discarding whatever is still queued for this stream.

        The event being handled, if any, finishes first. A cancelled stream is
        gone: re-subscribe to receive again. Disposal does this automatically.
        """
        ...


class Context(Protocol):
    """The only surface between a plugin and the core.

    Synchronous methods touch registries only. Work that must wait goes through
    ``task()`` or finishes inside the plugin's own ``setup``.
    """

    @property
    def root(self) -> Path:
        """The assembly's working directory (project root, or process cwd for
        a legacy single-project run).  Tools and hooks read this instead of
        ``Path.cwd()`` so several runtimes in one process stay isolated."""
        ...

    @property
    def project(self) -> ProjectRef | None:
        """The project this assembly belongs to, when the host names one."""
        ...

    @property
    def plugin(self) -> str:
        """This plugin's entry-point key -- the same name the profile lists.

        It answers while this plugin's setup is in progress; outside setup the
        value is empty.
        """
        ...
    #: Hook call relay. Call a hook as ``ctx.hook.<spec_name>()``; pluggy gathers
    #: every registered implementation and returns the results per its spec. A
    #: hook name nobody declared is not present: ``getattr(ctx.hook, name, None)``
    #: before calling.
    hook: pluggy.HookRelay

    def provide(self, cap: type[T], name: str, obj: T) -> None:
        """Register an implementation declared in the plugin's ``provides``.

        Registered during setup, dropped again when the plugin is disposed.
        """
        ...

    def select(self, cap: type[T], name: str | None = None) -> T:
        """Resolve an implementation.

        ``None`` honours the operator's ``select`` map. Several implementations
        with no ``select`` entry leave the capability without a default;
        this then raises ``CapabilityNotFound`` naming the registered
        implementations. An explicit ``name`` always bypasses the default.
        """
        ...

    def try_select(self, cap: type[T], name: str | None = None) -> T | None:
        """``select`` for soft dependencies.

        Returns ``None`` whenever nothing usable is registered -- no provider at
        all, or none under that name. It cannot distinguish "this capability does
        not exist" from "its plugin has not been set up yet": ask during or after
        that plugin's setup, not before.
        """
        ...

    def register_hookspecs(self, spec: type) -> None:
        """Declare an extension point. Lives for the process: pluggy cannot remove specs.

        Call this before registering any implementation of it. The core refuses
        an implementation whose spec was never declared -- pluggy itself would
        record it silently and never fire it.
        """
        ...

    def register_hooks(self, obj: object) -> None:
        """Contribute extension-point implementations. Charged to the plugin being set up."""
        ...

    def emit(self, event: Event) -> None:
        """Emit an event. Synchronous; delivery is the runtime's business.

        Delivery is never inline: the call returns before any handler runs, so
        a handler that emits cannot recurse. The trace is inherited when called
        inside a handler, so a cascade across plugins stays one chain.

        Delivery ends per subscription, not per call: disposal cancels a
        plugin's subscriptions before its shutdown callbacks run, so an event
        emitted from your own callback will not reach you. Do work that must be
        observed before ``teardown`` returns.
        """
        ...

    def subscribe(
        self,
        handler: EventHandler,
        *,
        kinds: Iterable[str] | None = None,
        capacity: int | None = None,
        name: str = "",
    ) -> Subscription:
        """Attach a handler. Charged to the plugin being set up and cancelled on disposal.

        Delivery contract:

        - Events of one trace reach this handler one at a time, in priority
          order then arrival order. Different traces may be handled concurrently.
        - ``kinds`` filters before delivery; ``capacity`` bounds the backlog per
          trace, and a full backlog is reported rather than silently dropped.
        - A handler must be ``async def``. An exception it raises stops
          delivery to nothing else -- the bus reports it and the next event is
          handled normally. A ``BusOverflow`` is the one exception that means
          more: a bus bound was hit, the bus stays poisoned, and every later
          ``emit`` raises it again.

        The subscription's ``stream`` is ``plugin:name``, naming the stream, not
        the causal chain; read the chain with ``coco.api.tracing.current()``.
        """
        ...

    def task(self, coro: Awaitable[None]) -> None:
        """Register a long-lived task, cancelled when the plugin is disposed.

        There is no handle: a plugin cannot cancel or await one task, only all of
        them together at disposal. An unhandled exception is not routed to the
        bus's error sink; it reaches the driver's task group. Catch inside the
        task if it can fail.
        """
        ...

    def on_shutdown(self, cb: ShutdownCallback) -> None:
        """Register a shutdown callback, run in reverse order.

        Each callback is bounded by a timeout when the plugin is disposed; one
        that never returns is abandoned and reported, not waited on.
        """
        ...

    @overload
    def config(self) -> Mapping[str, Any]:
        """This plugin's own ``[<plugin>]`` table, verbatim, empty when it has none.

        Sections are namespaced by plugin key, so one plugin never sees
        another's options. The raw door stays open only for a plugin that
        declares no ``config_spec``: a declared plugin reads its section
        through its spec alone, so the raw call there is a
        ``ContractViolation`` -- one door per plugin keeps a declared section
        from being read past its declared types.

        Setup-only in both forms: outside setup there is no plugin the
        question could be about, and asking raises. The mapping is the merged
        snapshot and must not be mutated.
        """
        ...

    @overload
    def config(self, spec: type[SectionT]) -> SectionT:
        """This plugin's section, converted through its declared struct.

        ``spec`` must be the struct the plugin declared as ``config_spec``: the
        section was converted at plan time -- defaults applied, constraints
        enforced, unknown keys refused -- and the instance handed back is
        frozen. Naming a struct the plugin did not declare is a
        ``ContractViolation``; there is no second, ad-hoc conversion path.

        Setup-only, like the raw form.
        """
        ...

    def store(self, name: str) -> Path:
        """The plugin's declared storage slot: a directory the core owns and creates,
        ``<state or data home>/<plugin key>/<name>/`` by the slot's kind. Declared in
        ``Plugin.stores``; an undeclared name is a ``ContractViolation`` -- the core
        stores nothing a plugin did not register. A plugin relocates a slot only
        through a path field it declares in its own section. Setup-only, like ``config``.
        """
        ...

    def try_emit(self, event: Event) -> None:
        """Emit without consequence: a bus that is closed, overflowing or
        refusing drops the event instead of disturbing the caller. For a
        plugin's own record-keeping -- lifecycle notes, journal fodder --
        where the emission must never block the operation it describes.
        """
        ...

    def state_home(self) -> Path:
        """The user's state root, with the relocation levers honored
        (``COCO_STATE_HOME``, then the config's ``core.paths.state``, then a
        colocating ``COCO_CONFIG_HOME``, then the platform's). The one resolution
        a plugin's own state file should build on, so it lands where the
        core's state files do.
        """
        ...

    def config_home(self) -> Path:
        """The user's configuration root, with the relocation lever honored
        (``COCO_CONFIG_HOME``, then the platform's; the config has no say, as
        the file that would declare it is the one found through it). The one
        root a plugin reads the operator's deployed files from -- global
        guidance, say -- so they sit where the core's own config.yaml does; a
        plugin's own state files build on ``state_home()`` instead.
        """
        ...

    def plugin_tables(self) -> Mapping[str, Any]:
        """The assembly's merged plugin tables, read-only.

        The tables the plan validated: the profile file's carried sections,
        the global sections, then the ``profiles.<name>`` overrides, merged one
        level deep. Unlike ``config`` this is available outside plugin setup,
        so drivers and projections read the same effective configuration a
        plugin sees. ``reload`` and a profile switch refresh it with the rest
        of the assembly snapshot. The mapping must not be mutated.
        """
        ...

    def secret(self, name: str) -> str | None:
        """Read a secret; plugins do not touch credential files or ``os.environ``.

        ``None`` means "not configured", covering both a missing file and a
        missing key. Every value is coerced to ``str``. A malformed credentials
        file raises ``ConfigError``; a file that exists but cannot be read
        raises the OS error -- coco cannot name that problem for you.
        """
        ...

    # --- resource layer ------------------------------------------------------

    @property
    def resources(self) -> ResourceApi:
        """The core resource interface: definitions, list/watch, intents."""
        ...

    @property
    def active_session(self) -> str | None:
        """The active session namespace, as ``set_resource_session`` set it.

        ``None`` when no session is active. Plugins keeping per-session state
        outside the resource store key it by this id instead of inferring the
        session from process state.
        """
        ...

    def register_resource_controller(self, kind: str, controller: ResourceController) -> None:
        """Register the controller for a declared resource kind during setup.

        ``kind`` is the local kind declared in one of this plugin's resource
        files (or the fully qualified ``<plugin-key>/<Kind>``). Definitions and
        controllers correspond one-to-one; registration is charged to the
        plugin being set up and revoked on disposal.
        """
        ...

    def resource_definitions(self) -> tuple[ResourceDefinition, ...]:
        """Every active resource definition, in plan/owner order."""
        ...

    def resource_definition(self, kind: str) -> ResourceDefinition | None:
        """One active definition by fully qualified type."""
        ...

    def list_resources(
        self,
        kind: str | None = None,
        namespace: str = "",
        since: int | None = None,
    ) -> tuple[tuple[Resource, ...], int]:
        """An instance snapshot and the current global resource version.

        With ``since`` set, only instances changed after that version are
        returned, so a reconnect can resume after a previous watch cursor.
        """
        ...

    def request_resource_reconcile(
        self, kind: str, namespace: str = "", name: str = ""
    ) -> None:
        """Request a reconcile for one existing resource without changing spec.

        Used by domain-driven projection controllers to refresh status after
        state changes outside the resource store. Generation and resourceVersion
        stay unchanged and no event is emitted; unknown kinds/resources,
        missing controllers and an unstarted or closed runtime are ignored.
        """
        ...

    def watch_resources(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch:
        """Stream committed resource deltas in resource-version order.

        ``since`` replays committed events after that version. A cursor older
        than the retained history window raises ``ResourceCursorExpired``;
        re-list the resource snapshot and resume from its current version.
        """
        ...

    async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
        """Validate, route and answer one resource intent."""
        ...

    async def set_resource_session(self, namespace: str | None) -> None:
        """Make ``namespace`` the active session for session-scoped resources.

        Entering loads that session's persisted rows; leaving unloads them from
        the active cache and watch stream. ``None`` leaves the session scope.
        """
        ...

    def can_switch_profile(self) -> bool:
        """Whether this runtime can switch profiles in place.

        True when the context is hosted by a runtime that bound a profile
        switcher; outside plugin setup ``switch_profile`` is then callable.
        The terminal CLI runs without a switcher and restarts the process
        instead.
        """
        ...

    async def switch_profile(self, profile: str) -> Any:
        """Switch the live runtime to ``profile``; returns the new plan.

        Available to a driver outside plugin setup; a runtime host binds the
        callback. Planning or setup failures leave the previous assembly in
        place (a failed added plugin is rolled back and removed plugins are
        restored) and raise a ``CocoError``.
        """
        ...

    async def purge_resource_namespace(self, namespace: str) -> None:
        """Delete every session-retention row in ``namespace`` and broadcast it."""
        ...
