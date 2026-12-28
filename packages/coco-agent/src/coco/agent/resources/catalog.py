"""The agent's catalog projections: ``Model``, ``Provider``, ``Profile`` and
``Command`` resources.

Configuration layers, ``state.yaml`` and the profile files remain the
authority; every resource is a read-only projection rebuilt from them on
reconcile or after an action writes a layer. Credential values never enter a
resource -- only the credential's name does.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from coco.agent import state
from coco.agent.catalogue import (
    CatalogueError,
    SelectionError,
    choices,
    parse_params,
    persist_model,
    provider_layer,
    providers,
    set_effort,
)
from coco.agent.commands import RUNTIME_COMMANDS
from coco.agent.provider import ECHO_IMPL
from coco.api.context import Context
from coco.api.errors import ActionRejected, CocoError, DiscoveryError
from coco.api.models import Event
from coco.api.provider import Model
from coco.api.resources import ActionResult, CommandResult, ReconcileApi, Resource, ResourceIntent, ResourceRef
from coco.core import registry
from coco.core.config import load
from coco.core.discovery import plugins
from coco.core.paths import config_file
from coco.core.yaml import read_yaml, write_yaml

#: Bus events the driver observes to apply a catalog action's effect.
MODEL_SELECTED = "agent.model.selected"
PROFILE_SELECTED = "agent.profile.selected"
COMMAND_INVOKE = "agent.command.invoke"

_CATALOG = ("Model", "Provider", "Profile", "Command")


def _root(ctx: Context) -> Path | None:
    return ctx.root if ctx.project is not None else None


def _load_config(ctx: Context) -> Any:
    root = _root(ctx)
    return load() if root is None else load(root)


def _reload(ctx: Context) -> None:
    """Refresh the context's merged tables after a configuration write."""
    reload = getattr(ctx, "reload", None)
    if callable(reload):
        reload()


def _active_profile(config: Any) -> str:
    return str(getattr(config.core, "profile", "") or "")


def _adapter_types() -> tuple[str, ...]:
    try:
        found = plugins()
    except DiscoveryError:
        return ()
    names = {
        impl
        for discovered in found.values()
        for capability, impl in discovered.cls.provides
        if capability is Model and impl != ECHO_IMPL
    }
    return tuple(sorted(names))


def _remember_profile(name: str) -> None:
    path = config_file()
    table = read_yaml(path, what="configuration")
    core = table.get("core")
    core = dict(core) if isinstance(core, Mapping) else {}
    core["profile"] = name
    table["core"] = core
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, table)


def _emit(ctx: Context, kind: str, detail: Mapping[str, Any]) -> None:
    with contextlib.suppress(Exception):
        ctx.try_emit(Event(kind=kind, detail=dict(detail)))


def _desired_models(tables: Mapping[str, Any]) -> dict[str, dict[str, Any]] | None:
    try:
        found = choices(tables)
    except (CatalogueError, CocoError):
        return None
    desired: dict[str, dict[str, Any]] = {}
    for choice in found:
        desired[choice.selection] = {
            "spec": {
                "provider": choice.provider,
                "name": choice.name,
                "wire_id": choice.spec.id,
                "type": choice.type,
                "params": dict(choice.spec.params),
                "meta": dict(choice.meta),
            }
        }
    return desired


def _desired_providers(
    ctx: Context, tables: Mapping[str, Any]
) -> dict[str, dict[str, Any]] | None:
    try:
        found = providers(tables)
    except (CatalogueError, CocoError):
        return None
    root = _root(ctx)
    desired: dict[str, dict[str, Any]] = {}
    for provider in found:
        desired[provider.name] = {
            "spec": {
                "name": provider.name,
                "type": provider.type,
                "url": provider.url,
                "secret_name": provider.secret,
                "timeout": provider.timeout,
                "extra_body": dict(provider.extra_body),
                "models": [
                    {
                        "name": item.name,
                        "id": item.id,
                        "params": dict(item.params),
                        "meta": dict(item.meta),
                    }
                    for item in provider.models
                ],
                "layer": provider_layer(provider.name, root=root),
            }
        }
    return desired


def _desired_profiles(config: Any) -> dict[str, dict[str, Any]] | None:
    try:
        found = registry.profile_files(config)
    except CocoError:
        return None
    active = _active_profile(config)
    desired: dict[str, dict[str, Any]] = {}
    for name in sorted(found):
        try:
            definition = registry.profile(name, found)
        except CocoError:
            summary = ""
        else:
            summary = ", ".join(definition.plugins) or "(no plugins)"
        desired[name] = {
            "spec": {"name": name, "summary": summary},
            "status": {"current": name == active},
        }
    return desired


def _desired_commands(ctx: Context) -> dict[str, dict[str, Any]]:
    desired: dict[str, dict[str, Any]] = {
        name: {"spec": {"name": name, "summary": summary, "source": "runtime"}}
        for name, summary in RUNTIME_COMMANDS
    }
    caller = getattr(ctx.hook, "commands", None)
    if caller is None:
        return desired
    try:
        for batch in caller() or ():
            for command in batch:
                name = getattr(command, "name", "")
                summary = getattr(command, "summary", "")
                if (
                    isinstance(name, str)
                    and name
                    and name not in desired
                ):
                    desired[name] = {
                        "spec": {
                            "name": name,
                            "summary": str(summary),
                            "source": "plugin",
                        }
                    }
    except Exception:
        return desired
    return desired


class CatalogProjection:
    """The ephemeral catalog resource set for one assembly."""

    def __init__(self, ctx: Context, owner: str) -> None:
        self._ctx = ctx
        self.kind = {name: f"{owner}/{name}" for name in _CATALOG}
        self._snapshots: dict[tuple[str, str], dict[str, Any]] = {}
        self._syncing = False
        self._again = False
        self._controllers: dict[str, Any] = {
            "Model": ModelController(self),
            "Provider": ProviderController(self),
            "Profile": ProfileController(self),
            "Command": CommandController(self),
        }

    @property
    def ctx(self) -> Context:
        return self._ctx

    def controllers(self) -> Mapping[str, Any]:
        return self._controllers

    def status(self, kind: str, name: str) -> dict[str, Any] | None:
        snapshot = self._snapshots.get((kind, name))
        if snapshot is None or snapshot.get("status") is None:
            return None
        return dict(snapshot["status"])

    async def sync(self) -> None:
        """Rebuild every catalog kind from the current authority sources."""
        if self._syncing:
            self._again = True
            return
        self._syncing = True
        try:
            while True:
                self._again = False
                await self._sync_once()
                if not self._again:
                    break
        finally:
            self._syncing = False

    async def _sync_once(self) -> None:
        ctx = self._ctx
        try:
            config = _load_config(ctx)
        except Exception:
            return
        tables = ctx.plugin_tables()
        await self._diff_kind("Model", _desired_models(tables))
        await self._diff_kind("Provider", _desired_providers(ctx, tables))
        await self._diff_kind("Profile", _desired_profiles(config))
        await self._diff_kind("Command", _desired_commands(ctx))

    async def _diff_kind(
        self, kind: str, desired: dict[str, dict[str, Any]] | None
    ) -> None:
        if desired is None:
            return
        qualified = self.kind[kind]
        existing = {
            resource.metadata.name: resource
            for resource in self._ctx.resources.list(qualified, namespace="")[0]
        }
        for name in sorted(desired):
            entry = desired[name]
            spec = entry["spec"]
            status = entry.get("status")
            key = (kind, name)
            resource = existing.get(name)
            previous = self._snapshots.get(key, {}).get("status")
            self._snapshots[key] = {"spec": spec, "status": status}
            if resource is None:
                reply = await self._ctx.apply_resource_intent(
                    ResourceIntent(
                        op="create", kind=qualified, name=name, spec=spec
                    )
                )
                if not reply.ok:
                    self._snapshots.pop(key, None)
                continue
            if dict(resource.spec) != spec:
                with contextlib.suppress(Exception):
                    await self._ctx.apply_resource_intent(
                        ResourceIntent(
                            op="patch",
                            kind=qualified,
                            namespace=resource.metadata.namespace,
                            name=name,
                            spec=spec,
                            resource_version=resource.metadata.resource_version,
                        )
                    )
                continue
            if status is not None and (
                previous != status or dict(resource.status) != status
            ):
                self._request_refresh(kind, name)
        for name, resource in existing.items():
            if name in desired:
                continue
            with contextlib.suppress(Exception):
                await self._ctx.apply_resource_intent(
                    ResourceIntent(
                        op="delete",
                        kind=qualified,
                        namespace=resource.metadata.namespace,
                        name=name,
                        resource_version=resource.metadata.resource_version,
                    )
                )
            self._snapshots.pop((kind, name), None)

    def _request_refresh(self, kind: str, name: str) -> None:
        with contextlib.suppress(Exception):
            self._ctx.request_resource_reconcile(self.kind[kind], "", name)


# --- controllers ---------------------------------------------------------------


class _CatalogController:
    def __init__(self, catalog: CatalogProjection) -> None:
        self._catalog = catalog

    @property
    def ctx(self) -> Context:
        return self._catalog.ctx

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


class ModelController(_CatalogController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        del resource, api

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del api
        if action not in ("select", "set-effort"):
            raise ActionRejected(f"unknown action {action!r} for a Model")
        if resource is None:
            raise ActionRejected(f"{action} needs a Model target")
        selection = resource.metadata.name
        if not selection:
            provider = str(resource.spec.get("provider", ""))
            name = str(resource.spec.get("name", ""))
            selection = f"{provider}/{name}"
        ctx = self.ctx
        try:
            from coco.agent.catalogue import resolve

            resolve(ctx.plugin_tables(), selection)
        except (SelectionError, CatalogueError) as exc:
            raise ActionRejected(str(exc)) from None
        if action == "select":
            try:
                state.write_selection(selection)
            except (CocoError, OSError) as exc:
                raise ActionRejected(f"cannot remember selection: {exc}") from None
            _emit(
                ctx,
                MODEL_SELECTED,
                {"selection": selection, "session": str(args.get("session", ""))},
            )
            return ActionResult(
                result={"model": selection, "selected": True},
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=resource.metadata.name,
                    ),
                ),
            )
        level = str(args.get("level", ""))
        try:
            shown = set_effort(selection, level, root=_root(ctx))
        except (ValueError, CocoError, OSError) as exc:
            raise ActionRejected(str(exc)) from None
        _reload(ctx)
        await self._catalog.sync()
        return ActionResult(
            result={"model": selection, "reasoning_effort": shown},
            resources=(
                ResourceRef(
                    kind=resource.kind,
                    namespace=resource.metadata.namespace,
                    name=resource.metadata.name,
                ),
            ),
        )


class ProviderController(_CatalogController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        del resource, api

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del api
        ctx = self.ctx
        root = _root(ctx)
        if action == "add-model":
            if resource is None:
                raise ActionRejected("add-model needs a Provider target")
            provider = resource.metadata.name
            try:
                current = {item.name for item in providers(ctx.plugin_tables())}
            except (CatalogueError, CocoError) as exc:
                raise ActionRejected(str(exc)) from None
            if provider not in current:
                raise ActionRejected(f"provider {provider!r} is no longer configured")
            name = str(args.get("name", "")).strip()
            model_id = str(args.get("model", "")).strip()
            if not name or "/" in name:
                raise ActionRejected("model name: required and must not contain '/'")
            if not model_id:
                raise ActionRejected("model id: required")
            try:
                params = parse_params(str(args.get("params", "")))
                selection = persist_model(
                    provider,
                    name,
                    model_id,
                    under=provider,
                    params=params,
                    root=root,
                )
            except (ValueError, CocoError, OSError) as exc:
                raise ActionRejected(str(exc)) from None
            return await self._selected(ctx, selection, provider=provider, name=name)
        if action == "add-provider":
            provider = str(args.get("provider", "")).strip()
            type_name = str(args.get("type", "")).strip()
            name = str(args.get("name", "")).strip()
            model_id = str(args.get("model", "")).strip()
            url = str(args.get("url", "")).strip()
            secret = str(args.get("secret", "")).strip()
            if not provider:
                raise ActionRejected("provider: required")
            if "/" in provider:
                raise ActionRejected("provider: must not contain '/'")
            available = _adapter_types()
            if type_name not in available:
                known = ", ".join(available) or "none"
                raise ActionRejected(
                    f"type: unknown adapter {type_name!r}; available: {known}"
                )
            if not name:
                raise ActionRejected("model name: required")
            if "/" in name:
                raise ActionRejected("model name: must not contain '/'")
            if not model_id:
                raise ActionRejected("model id: required")
            try:
                params = parse_params(str(args.get("params", "")))
                selection = persist_model(
                    provider,
                    name,
                    model_id,
                    under=None,
                    type_name=type_name,
                    url=url,
                    secret=secret,
                    params=params,
                    root=root,
                )
            except (ValueError, CocoError, OSError) as exc:
                raise ActionRejected(str(exc)) from None
            return await self._selected(ctx, selection, provider=provider, name=name)
        raise ActionRejected(f"unknown action {action!r} for a Provider")

    async def _selected(
        self, ctx: Context, selection: str, *, provider: str, name: str
    ) -> ActionResult:
        try:
            state.write_selection(selection)
        except (CocoError, OSError) as exc:
            raise ActionRejected(f"cannot remember selection: {exc}") from None
        _emit(ctx, MODEL_SELECTED, {"selection": selection, "session": ""})
        _reload(ctx)
        await self._catalog.sync()
        return ActionResult(
            result={"model": selection, "provider": provider, "name": name},
            resources=(ResourceRef(kind=self._catalog.kind["Model"], name=selection),),
        )


class ProfileController(_CatalogController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        catalog = self._catalog
        await catalog.sync()
        status = catalog.status("Profile", resource.metadata.name)
        if status is None or dict(resource.status) == status:
            return
        with contextlib.suppress(Exception):
            await api.status(status)

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del args, api
        if action != "select":
            raise ActionRejected(f"unknown action {action!r} for a Profile")
        if resource is None:
            raise ActionRejected("select needs a Profile target")
        name = resource.metadata.name
        ctx = self.ctx
        try:
            config = _load_config(ctx)
            available = registry.profile_files(config)
        except CocoError as exc:
            raise ActionRejected(str(exc)) from None
        if name not in available:
            known = ", ".join(sorted(available)) or "none"
            raise ActionRejected(
                f"profile {name!r} does not exist; available: {known}"
            )
        if ctx.can_switch_profile():
            try:
                await ctx.switch_profile(name)
            except (CocoError, OSError) as exc:
                raise ActionRejected(str(exc)) from None
            try:
                _remember_profile(name)
            except (CocoError, OSError) as exc:
                raise ActionRejected(f"cannot save profile: {exc}") from None
            # The switched-to profile may not install agent-loop, taking this
            # catalog and its resource kinds down with it.
            present = ctx.resource_definition(self._catalog.kind["Profile"]) is not None
            if present:
                await self._catalog.sync()
            return ActionResult(
                result={
                    "profile": name,
                    "restart": False,
                    "message": f"switched to profile {name!r}",
                },
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=name,
                    ),
                )
                if present
                else (),
            )
        try:
            _remember_profile(name)
        except (CocoError, OSError) as exc:
            raise ActionRejected(f"cannot save profile: {exc}") from None
        await self._catalog.sync()
        _emit(ctx, PROFILE_SELECTED, {"profile": name})
        return ActionResult(
            result={"profile": name, "restart": True},
            resources=(
                ResourceRef(
                    kind=resource.kind,
                    namespace=resource.metadata.namespace,
                    name=name,
                ),
            ),
        )


class CommandController(_CatalogController):
    async def reconcile(self, resource: Resource, api: ReconcileApi) -> None:
        del resource, api

    async def on_action(
        self,
        resource: Resource | None,
        action: str,
        args: Mapping[str, Any],
        api: ReconcileApi,
    ) -> ActionResult | None:
        del api
        if action != "invoke":
            raise ActionRejected(f"unknown action {action!r} for a Command")
        if resource is None:
            raise ActionRejected("invoke needs a Command target")
        name = resource.metadata.name
        arguments = str(args.get("arguments", ""))
        ctx = self.ctx
        runtime = {item for item, _ in RUNTIME_COMMANDS}
        if name in runtime:
            _emit(ctx, COMMAND_INVOKE, {"name": name, "arguments": arguments})
            return ActionResult(
                result={"command": name, "arguments": arguments, "delegated": True},
                resources=(
                    ResourceRef(
                        kind=resource.kind,
                        namespace=resource.metadata.namespace,
                        name=name,
                    ),
                ),
            )
        caller = getattr(ctx.hook, "commands", None)
        matches: list[Any] = []
        if caller is not None:
            with contextlib.suppress(Exception):
                for batch in caller() or ():
                    matches.extend(
                        command
                        for command in batch
                        if getattr(command, "name", "") == name
                    )
        if not matches:
            raise ActionRejected(f"unknown command /{name}")
        command = matches[0]
        try:
            result = command.run(ctx, arguments)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            raise ActionRejected(str(exc)) from None
        return ActionResult(
            result=None if result is None else CommandResult(level="info", text=str(result)),
            resources=(
                ResourceRef(
                    kind=resource.kind,
                    namespace=resource.metadata.namespace,
                    name=name,
                ),
            ),
        )


__all__ = [
    "COMMAND_INVOKE",
    "MODEL_SELECTED",
    "PROFILE_SELECTED",
    "CatalogProjection",
    "CommandController",
    "ModelController",
    "ProfileController",
    "ProviderController",
]
