"""Context implementation: capability table, hook registry, ownership accounting.

Ownership accounting is the part the core cannot delegate, and the reason
"plugin" is a mechanism rather than a label: every registration is tagged with
the plugin that made it, so disposal undoes exactly that plugin's work and leaves
everyone else alone. The plugin's profile key and its owner in this ledger are
the same string, seen from the profile's side and the ledger's side.

Disposal order is fixed: cancel the plugin's scope, its subscriptions, its hooks,
then run its shutdown callbacks in reverse, and finally drop the capability names
it provided.
"""

import copy
import inspect
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
import contextlib
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar, cast, overload

import anyio
import pluggy
from coco.api.assembly import ProjectRef
from coco.api.config import AppConfig, Section
from coco.api.context import Context, EventHandler, ShutdownCallback, Subscription
from coco.api.errors import CapabilityNotFound, ContractViolation
from coco.api.hooks import PLUGGY_PROJECT
from coco.api.models import Event
from coco.api.plugin import StoreSlot
from coco.api.resources import IntentReply, Resource, ResourceDefinition, ResourceEvent, ResourceIntent, ResourceWatch
from coco.core import paths, registry, sections
from coco.core.config import plugin_tables
from coco.core.constants import SHUTDOWN_TIMEOUT
from coco.core.credentials import load as load_credentials
from coco.core.crypto import decrypt, is_encrypted, load_or_create_keyfile
from coco.core.resolve import Plan, names

T = TypeVar("T")
SectionT = TypeVar("SectionT", bound=Section)


def _frozen_tables(tables: Mapping[str, Any]) -> Mapping[str, Any]:
    """A read-only copy of a merged plugin table set: the top mapping refuses
    assignment and nested values are detached from the plan/context's own."""
    return MappingProxyType(copy.deepcopy(dict(tables)))


class RealContext(Context):
    def __init__(
        self,
        *,
        plan: Plan,
        config: AppConfig,
        bus: Any = None,
        task_group: anyio.abc.TaskGroup | None = None,
        resource_store: Any = None,
    ) -> None:
        self._tg = task_group
        self._plan = plan
        self._app_config = config
        self._bus = bus
        self._resource_store = resource_store
        self._resource_runtime: Any = None

        self._pm = pluggy.PluginManager(PLUGGY_PROJECT)
        self.hook = self._pm.hook
        #: The spec classes already declared, so the contract's several
        #: contributors can each declare it without racing the first.
        self._specs: set[type] = set()

        #: Each plan entry's declared section struct (``None`` = the raw table
        #: passes through), and every listed section already converted through
        #: it. ``config`` hands these out; a section that fails conversion is a
        #: ConfigError here, before any setup runs, exactly as at plan time.
        #: The tables come off the plan -- the merged chain the assembly was
        #: validated against -- never off the config's global sections alone.
        self._config_specs: dict[str, type[Section] | None] = {
            entry.key: getattr(entry.cls, "config_spec", None) for entry in plan.order
        }
        self._configs = sections.configs(plan.order, plan.plugin_config)
        #: The merged plugin tables the plan was validated against, exposed
        #: read-only outside setup and replaced on reload and profile switches.
        self._plugin_tables: Mapping[str, Any] = _frozen_tables(plan.plugin_config)

        #: (capability, implementation name) -> (owner, object). The canonical
        #: map: the owner can never disagree with the capability it was
        #: registered with, and ``_caps_of`` indexes it by owner, written only
        #: beside it.
        self._caps: dict[tuple[type, str], tuple[str, object]] = {}
        self._caps_of: dict[str, list[tuple[type, str]]] = defaultdict(list)
        self._declared = {e.key: set(e.cls.provides) for e in plan.order}
        #: Each plugin's slots by name, the declaration `store` grants against.
        self._stores: dict[str, dict[str, StoreSlot]] = {
            e.key: {s.name: s for s in e.cls.stores} for e in plan.order
        }
        self._hooks: dict[str, list[object]] = defaultdict(list)
        self._shutdown: dict[str, list[ShutdownCallback]] = defaultdict(list)
        self._subs: dict[str, list[Subscription]] = defaultdict(list)
        #: The cancel scope of every task a plugin started, so disposal can stop
        #: them all. One scope per task: a scope may only be entered once.
        self._tasks: dict[str, list[anyio.CancelScope]] = defaultdict(list)
        self._current: str | None = None
        #: Decoded lazily on first `secret()` call; None means "not read yet".
        self._secrets: dict[str, str] | None = None
        #: The runtime's profile-switch callback, bound by a hosted session.
        self._profile_switcher: Callable[[str], Awaitable[Plan]] | None = None

    # --- setup time: everything registered here is charged to the installing owner

    @contextmanager
    def installing(self, key: str) -> Iterator[None]:
        if self._current is not None:
            raise RuntimeError(f"setup is not reentrant: {self._current!r} still open")
        self._current = key
        try:
            yield
        finally:
            self._current = None

    @property
    def plugin(self) -> str:
        """This plugin's entry-point key while its setup is in progress; empty
        outside it, so a stale plugin's name can never be mistaken for one's own."""
        return self._current or ""

    @property
    def root(self) -> Path:
        """The assembly's working directory, fixed at plan time."""
        return self._plan.root

    @property
    def project(self) -> ProjectRef | None:
        """The project reference the host attached to this assembly, if any."""
        return self._plan.project

    @property
    def profile(self) -> str:
        """The active profile name."""
        return self._plan.profile

    @property
    def app_config(self) -> AppConfig:
        """The current configuration snapshot; runtime owns replacing it."""
        return self._app_config

    def plugin_tables(self) -> Mapping[str, Any]:
        """The assembly's merged plugin tables, read-only."""
        return self._plugin_tables

    @overload
    def config(self) -> Mapping[str, Any]: ...

    @overload
    def config(self, spec: type[SectionT]) -> SectionT: ...

    def config(self, spec: type[Section] | None = None) -> Mapping[str, Any] | Section:
        """This plugin's section: the raw table, or the instance of its declared struct.

        One door per plugin. A plugin that declares no ``config_spec`` reads the
        raw table; a declared plugin reads the converted, frozen instance through
        its struct alone -- the raw call there would read past the declared types,
        so it is a ``ContractViolation``, as is naming a struct the plugin did
        not declare.

        Setup-time, like every other door here: outside setup there is no
        plugin whose configuration could be meant, so asking is a violation
        rather than a silently wrong answer.
        """
        if self._current is None:
            raise ContractViolation("configuration is only available during plugin setup")
        declared = self._config_specs.get(self._current)
        if spec is None:
            if declared is not None:
                raise ContractViolation(
                    f"plugin {self._current!r} declares its configuration; "
                    f"read it through ctx.config({declared.__name__})"
                )
            return self._configs.get(self._current, {})
        if spec is not declared:
            named = declared.__name__ if declared is not None else "no config_spec"
            raise ContractViolation(
                f"plugin {self._current!r} asked for its configuration as {spec.__name__!r}; "
                f"it declares {named}"
            )
        # Reached only for a plan key whose declared struct `spec` is, and the
        # plan converted every such key: the instance is there, already frozen.
        return cast(Section, self._configs[self._current])

    def store(self, name: str) -> Path:
        """The plugin's declared storage slot: ``<home>/<plugin key>/<name>/``, created.

        Setup-time, like ``config``: outside setup there is no plugin the slot
        could belong to, so asking is a violation, as is a name the plugin did
        not declare -- the core stores nothing a plugin did not register. The
        slot's kind picks the home, resolved on every call from the current
        config, so a reload that moves ``core.paths`` moves the next grant.
        """
        owner = self._owner_required()
        slot = self._stores.get(owner, {}).get(name)
        if slot is None:
            raise ContractViolation(
                f"plugin {owner!r} asked for store {name!r} but declares none"
            )
        declared = self._app_config.core.paths
        home = paths.data_home(declared) if slot.kind == "data" else paths.state_home(declared)
        granted = home / owner / name
        granted.mkdir(parents=True, exist_ok=True)
        return granted

    def _owner_required(self) -> str:
        if self._current is None:
            raise ContractViolation("registration is only allowed during plugin setup")
        return self._current

    def provide(self, cap: type[T], name: str, obj: T) -> None:
        owner = self._owner_required()
        if (cap, name) not in self._declared.get(owner, set()):
            raise ContractViolation(
                f"plugin {owner!r} did not declare {cap.__name__} implementation {name!r}; "
                f"declare it in `provides` instead of registering ad hoc"
            )
        if (cap, name) in self._caps:
            raise ContractViolation(
                f"{cap.__name__} {name!r} already provided by {self._caps[(cap, name)][0]!r}"
            )
        self._caps[(cap, name)] = (owner, obj)
        self._caps_of[owner].append((cap, name))

    def register_hookspecs(self, spec: type) -> None:
        """Declare an extension point. Process-lifetime: pluggy has no un-register.

        Ownership-accounted the same way as every other registration, so this
        cannot happen outside setup. It is deliberately not undone on dispose:
        a hookspec is a contract, and other plugins may still implement it.

        Declaring the same spec class twice is one declaration, not a
        conflict: a contract may have several shipped contributors, and each
        of them declares the spec it implements without depending on setup
        order. A *different* class reusing a hook name is still refused by
        pluggy -- that is a competing contract, not the same one repeated.
        """
        self._owner_required()
        if spec in self._specs:
            return
        self._pm.add_hookspecs(spec)
        self._specs.add(spec)

    def register_hooks(self, obj: object) -> None:
        """Register extension-point implementations.

        pluggy does not police this: an implementation whose spec is unknown is
        recorded anyway and never fires. A typo or a setup-order mistake would
        then look like a contribution that silently does nothing, so it is
        refused here instead: the spec has to be registered first.
        """
        owner = self._owner_required()
        missing, async_hooks = self._inspect_hooks(obj)
        if missing:
            raise ContractViolation(
                f"plugin {owner!r} implements undeclared hook(s) "
                f"{names(missing)}; declare the spec with "
                f"`register_hookspecs` first"
            )
        if async_hooks:
            raise ContractViolation(
                f"plugin {owner!r} implements hook(s) {names(async_hooks)} "
                f"with the wrong sync/async shape: against a synchronous "
                f"spec an awaitable is never awaited, against an awaitable "
                f"spec a plain value cannot be awaited"
            )
        self._pm.register(obj)
        self._hooks[owner].append(obj)

    def _inspect_hooks(self, obj: object) -> tuple[list[str], list[str]]:
        """Hook names this object implements that are undeclared, or whose
        sync/async shape disagrees with the spec's."""
        missing: list[str] = []
        async_hooks: list[str] = []
        for attr in dir(obj):
            opts = self._pm.parse_hookimpl_opts(obj, attr)
            if opts is None:
                continue
            specname = opts.get("specname") or attr
            hook = getattr(self._pm.hook, specname, None)
            if hook is None or not hook.has_spec():
                missing.append(specname)
            else:
                spec_is_async = inspect.iscoroutinefunction(hook.spec.function)
                impl_is_async = inspect.iscoroutinefunction(getattr(obj, attr))
                if impl_is_async != spec_is_async:
                    async_hooks.append(specname)
        return missing, async_hooks

    def task(self, coro: Awaitable[None]) -> None:
        """Start a task that runs until it finishes or the plugin is disposed.

        Each task gets its own supervisor: a task started on the caller's stack
        would be cancelled when ``setup`` returns, and the driver's task group
        cannot cancel one task alone. The supervisor opens a one-task group and
        hands back its cancel scope, which disposal keeps.

        A fresh scope per task, not one per plugin: a cancel scope may be entered
        once, so a shared one would fail on the plugin's second task.
        """
        own_tg = self._tg
        if own_tg is None:
            raise ContractViolation("no task group: core does not own one, a driver must supply it")
        owner = self._owner_required()
        scope = anyio.CancelScope()
        self._tasks[owner].append(scope)

        async def supervise() -> None:
            with scope:
                await coro

        own_tg.start_soon(supervise)

    def on_shutdown(self, cb: ShutdownCallback) -> None:
        self._shutdown[self._owner_required()].append(cb)

    def subscribe(
        self,
        handler: EventHandler,
        *,
        kinds: Iterable[str] | None = None,
        capacity: int | None = None,
        name: str = "",
    ) -> Subscription:
        """Subscribe through the bus, stamped with this plugin's stream id.

        The bus is the only delivery mechanism the core has, so a plugin gets at
        it here rather than by holding a bus reference. Disposal cancels the
        subscription: a disposed plugin must not keep receiving events.
        """
        bus = self._bus_required()
        owner = self._owner_required()
        sub = bus.subscribe(
            handler, kinds=kinds, capacity=capacity, name=name, namespace=owner
        )
        self._subs[owner].append(sub)
        return sub

    # --- resource layer -----------------------------------------------------

    def _resources(self) -> Any:
        if self._resource_runtime is None:
            from coco.core.resources.runtime import ResourceRuntime

            self._resource_runtime = ResourceRuntime(
                resources=self._plan.resources,
                state_home=lambda: self.state_home(),
                store=self._resource_store,
                emit=self.try_emit,
                runtime_id=self._plan.runtime_id,
                task_group=self._tg,
            )
        return self._resource_runtime

    @property
    def resources(self) -> Any:
        """The core resource interface: definitions, list/watch, intents."""
        return self._resources()

    @property
    def active_session(self) -> str | None:
        """The active resource session namespace, or ``None`` when none is set."""
        runtime = self._resource_runtime
        return None if runtime is None else runtime.active_session

    def register_resource_controller(self, kind: str, controller: Any) -> None:
        """Register the controller for one declared kind, charged to this plugin."""
        owner = self._owner_required()
        self._resources().register_controller(owner, kind, controller)

    def resource_definitions(self) -> tuple[ResourceDefinition, ...]:
        return self._resources().definitions()

    def resource_definition(self, kind: str) -> ResourceDefinition | None:
        return self._resources().definition(kind)

    def list_resources(
        self,
        kind: str | None = None,
        namespace: str = "",
        since: int | None = None,
    ) -> tuple[tuple[Resource, ...], int]:
        return self._resources().list(kind, namespace, since)

    def request_resource_reconcile(
        self, kind: str, namespace: str = "", name: str = ""
    ) -> None:
        self._resources().request_reconcile(kind, namespace, name)

    def watch_resources(
        self,
        handler: Callable[[ResourceEvent], None],
        *,
        since: int = 0,
        kind: str | None = None,
        namespace: str = "",
    ) -> ResourceWatch:
        owner = self._current
        return self._resources().watch(
            handler, since=since, kind=kind, namespace=namespace, owner=owner
        )

    async def apply_resource_intent(self, intent: ResourceIntent) -> IntentReply:
        return await self._resources().apply(intent)

    async def set_resource_session(self, namespace: str | None) -> None:
        await self._resources().set_session(namespace)

    async def purge_resource_namespace(self, namespace: str) -> None:
        await self._resources().purge_namespace(namespace)

    async def shutdown_resources(self) -> None:
        """Close the resource runtime: cancel workers, watches and the store."""
        if self._resource_runtime is not None:
            await self._resource_runtime.shutdown()

    # --- runtime ------------------------------------------------------------

    def select(self, cap: type[T], name: str | None = None) -> T:
        impl = name if name is not None else self._plan.selected.get(cap)
        found = self._caps.get((cap, impl)) if impl is not None else None
        if found is not None:
            return cast(T, found[1])
        if impl is not None:
            registered = names(key[1] for key in self._caps if key[0] is cap)
            raise CapabilityNotFound(
                f"no implementation {impl!r} of {cap.__name__}; registered: {registered}"
            )
        registered_names = [key[1] for key in self._caps if key[0] is cap]
        if not registered_names:
            raise CapabilityNotFound(f"nothing registered for {cap.__name__} in this profile")
        raise CapabilityNotFound(
            f"no default {cap.__name__} selected; name one of: {names(registered_names)}"
        )

    def try_select(self, cap: type[T], name: str | None = None) -> T | None:
        try:
            return self.select(cap, name)
        except CapabilityNotFound:
            return None

    def emit(self, event: Event) -> None:
        """Emit through the bus. A context without one is a driver mistake."""
        self._bus_required().emit(event)

    def _bus_required(self) -> Any:
        """The event bus, or a contract violation naming the driver's mistake."""
        if self._bus is None:
            raise ContractViolation("no event bus: core does not own one, a driver must supply it")
        return self._bus

    def try_emit(self, event: Event) -> None:
        """Emit without consequence: the bus's refusals drop the event rather
        than disturbing the caller. For a plugin's own record-keeping, where
        the emission must never block the operation it describes."""
        with contextlib.suppress(Exception):
            self.emit(event)

    def state_home(self) -> Path:
        """The user's state root, with every relocation lever honored:
        ``COCO_STATE_HOME``, the config's ``core.paths.state``, a colocating
        ``COCO_CONFIG_HOME``, then the platform's. The one resolution a
        plugin's own state file should build on, so it lands where the core's
        state files do -- read per call, so a reload that moves it moves the
        next caller's answer too."""
        return paths.state_home(self._app_config.core.paths)

    def config_home(self) -> Path:
        """The user's configuration root, with the relocation lever honored:
        ``COCO_CONFIG_HOME``, then the platform's. No config tier -- the file
        that would declare it is the one found through it. The one root a
        plugin reads the operator's deployed files from, so they sit where the
        core's own configuration does; read per call, like ``state_home``, so
        a relocated environment moves the next caller's answer too."""
        return paths.config_home()

    def reload(self) -> None:
        """Re-read the data the assembly reads, without re-solving it.

        The plan and the capability table stay as they are. The app config is
        re-read from disk and the plugin tables are merged again the way the
        plan merged them -- the profile file's carried sections re-read beside
        the global sections and the profile's overrides, so a rewritten profile
        is picked up like a rewritten config -- then the declared sections are
        converted again and the decoded credentials are dropped, so the next
        ``secret`` call sees the file as it is now. Everything is computed
        before anything is swapped in: a config that fails to load, a profile
        that fails to read or a section that fails to validate leaves the old
        snapshot in place. Re-solving the assembly is a profile switch, not a
        reload.
        """
        from coco.core.config import load

        app = load(self._plan.root if self._plan.project is not None else None)
        carried = registry.profile(self._plan.profile, registry.profile_files(app)).carried
        tables = plugin_tables(app, carried, self._plan.profile)
        converted = sections.configs(self._plan.order, tables)
        self._app_config = app
        self._configs = converted
        self._plugin_tables = _frozen_tables(tables)
        self._secrets = None
        if self._resource_runtime is not None:
            self._resource_runtime.reload_sync()

    def apply_plan(self, plan: Plan, config: AppConfig) -> None:
        """Replace the plan/config snapshot after the runtime swapped plugins.

        Everything is computed before any field is replaced, so a declaration
        or section that fails conversion leaves the previous snapshot intact.
        Capability, hook, subscription and task registries are deliberately
        untouched: runtime owns disposing removed plugins and setting up added
        ones around this call.
        """
        config_specs = {
            entry.key: getattr(entry.cls, "config_spec", None) for entry in plan.order
        }
        converted = sections.configs(plan.order, plan.plugin_config)
        tables = _frozen_tables(plan.plugin_config)
        declared = {entry.key: set(entry.cls.provides) for entry in plan.order}
        stores = {
            entry.key: {slot.name: slot for slot in entry.cls.stores}
            for entry in plan.order
        }
        self._plan = plan
        self._app_config = config
        self._config_specs = config_specs
        self._configs = converted
        self._plugin_tables = tables
        self._declared = declared
        self._stores = stores
        self._secrets = None
        if self._resource_runtime is not None:
            self._resource_runtime.apply_plan(plan.resources)

    def reorder_hooks(self, order: Sequence[str]) -> list[str]:
        """Re-register hook objects in plan order; returns cleanup problems.

        Pluggy calls the newest registration first, so the profile order is
        rebuilt from scratch after a switch; plugin instances and state stay.
        """
        entries = [
            (key, obj) for key in order for obj in self._hooks.get(key, [])
        ]
        problems: list[str] = []
        for key, obj in entries:
            try:
                self._pm.unregister(obj)
            except Exception as exc:
                problems.append(f"{key}: hook unregister failed: {exc!r}")
        for key, obj in entries:
            try:
                self._pm.register(obj)
            except Exception as exc:
                problems.append(f"{key}: hook re-register failed: {exc!r}")
        return problems

    def bind_profile_switcher(
        self, switcher: Callable[[str], Awaitable[Plan]] | None
    ) -> None:
        """Attach the hosted runtime's profile-switch callback."""
        self._profile_switcher = switcher

    def can_switch_profile(self) -> bool:
        """Whether a profile switcher is bound: ``switch_profile`` is callable."""
        return self._profile_switcher is not None

    async def switch_profile(self, profile: str) -> Plan:
        """Switch the live runtime to ``profile`` and return the new plan.

        Available to a driver outside plugin setup; a runtime host binds the
        callback. Planning or setup failures leave the previous assembly in
        place (a failed added plugin is rolled back and removed plugins are
        restored).
        """
        if self._current is not None:
            raise ContractViolation(
                "profile switching is only available outside plugin setup"
            )
        switcher = self._profile_switcher
        if switcher is None:
            raise ContractViolation(
                "this context is not hosted by a runtime that can switch profiles"
            )
        return await switcher(profile)

    def secret(self, name: str) -> str | None:
        """Read a secret, decoding the credential file once.

        The file is read lazily on first use and kept: a transport reading a token
        per request would otherwise pay a stat, a read and a full YAML parse on
        every model call. A value stored as ``enc:v1:`` decrypts transparently
        against the machine keyfile.
        """
        if self._secrets is None:
            self._secrets = load_credentials()
        value = self._secrets.get(name)
        if value is not None and is_encrypted(value):
            return decrypt(value, load_or_create_keyfile(paths.keyfile()))
        return value

    # --- disposal -----------------------------------------------------------

    async def dispose(self, key: str) -> list[str]:
        """Undo one plugin's registrations; return problem descriptions.

        Each step is tried independently so one broken cleanup cannot abort
        another plugin's. Errors are collected and reported together.
        """
        problems: list[str] = []
        for scope in self._tasks.pop(key, []):
            scope.cancel()

        for sub in self._subs.pop(key, []):
            sub.cancel()

        if self._resource_runtime is not None:
            try:
                problems.extend(await self._resource_runtime.dispose_owner(key))
            except Exception as exc:
                problems.append(f"{key}: resource disposal failed: {exc!r}")

        for obj in reversed(self._hooks.pop(key, [])):
            try:
                self._pm.unregister(obj)
            except Exception as exc:
                problems.append(f"{key}: hook unregister failed: {exc!r}")

        for cb in reversed(self._shutdown.pop(key, [])):
            try:
                with anyio.move_on_after(SHUTDOWN_TIMEOUT) as guard:
                    result = cb()
                    if isinstance(result, Awaitable):
                        await result
                if guard.cancelled_caught:
                    problems.append(f"{key}: shutdown callback timed out")
            except Exception as exc:
                problems.append(f"{key}: shutdown callback failed: {exc!r}")

        for cap_key in self._caps_of.pop(key, []):
            self._caps.pop(cap_key, None)
        return problems
