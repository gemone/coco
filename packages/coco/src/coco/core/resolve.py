"""Capability resolution: check feasibility, order setup, fix `select` targets.

Purely static — it never calls ``setup``. ``coco doctor`` and
``coco explain`` stop here, which is what lets assembly be inspected
without running anything.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coco.api.assembly import ProjectRef
from coco.api.config import AppConfig
from coco.api.errors import (
    CapabilityNotFound,
    ConfigError,
    ContractViolation,
    DependencyCycle,
    DependencyMissing,
    DiscoveryError,
)
from coco.core import sections
from coco.core.config import plugin_tables
from coco.core.discovery import Discovered
from coco.core.resources.definitions import (
    LoadedPluginResources,
    builtin_definitions,
    load_plugin_resources,
)


@dataclass(frozen=True, slots=True)
class Plan:
    """The resolved assembly. Pure data; nothing is instantiated yet.

    ``plugin_config`` is the merged table set the assembly was validated
    against -- the one source a context reads a plugin's section from.
    """

    order: tuple[Discovered, ...]
    selected: Mapping[type, str]  # capability -> chosen impl
    profile: str
    plugin_config: dict[str, Any]
    root: Path = field(default_factory=Path.cwd)
    project: ProjectRef | None = None
    runtime_id: str | None = None
    #: Resources declared by the assembled plugins, loaded and statically
    #: validated at plan time; builtins are added by the resource runtime.
    resources: tuple[LoadedPluginResources, ...] = ()


def names(values: Mapping[str, object] | Iterable[str]) -> str:
    """The one spelling of "these names, or none" in user-facing errors."""
    return ", ".join(sorted(values)) or "(none)"


def _collect(
    names_: list[str], discovered: Mapping[str, Discovered], profile: str
) -> list[Discovered]:
    """Resolve the profile's names. Duplicates are rejected here, before any
    provider exists: the profile listing a plugin twice is a profile mistake, not
    a dependency problem, and it must not surface as a cycle."""
    seen: set[str] = set()
    entries = []
    for name in names_:
        if name in seen:
            raise ContractViolation(f"plugin {name!r} is listed more than once in this profile")
        seen.add(name)
        found = discovered.get(name)
        if found is None:
            raise DiscoveryError(
                f"profile {profile!r} names plugin {name!r}, which was not discovered; "
                f"available: {names(discovered)}"
            )
        entries.append(found)
    return entries


def _providers(entries: list[Discovered]) -> dict[type, dict[str, str]]:
    """Two plugins claiming one implementation name is a hard failure: `select`
    would have no way to name one of them."""
    providers: dict[type, dict[str, str]] = defaultdict(dict)
    for entry in entries:
        for cap, impl in entry.cls.provides:
            owner = providers[cap].get(impl)
            if owner is None:
                providers[cap][impl] = entry.key
            elif owner == entry.key:
                # A declaration bug, not a profile one: the same plugin names the
                # same implementation twice.
                raise ContractViolation(
                    f"plugin {entry.key!r} declares {cap.__name__} {impl!r} more than once"
                )
            else:
                raise ContractViolation(
                    f"{cap.__name__} implementation {impl!r} is claimed by both "
                    f"{owner!r} and {entry.key!r}"
                )
    return dict(providers)


def _selected(
    providers: Mapping[type, Mapping[str, str]],
    config: AppConfig,
    universe: set[str],
) -> dict[type, str]:
    """Resolve each capability's implementation.

    The core knows no capability names of its own: the set comes from what the
    assembled plugins declare in ``provides``, and ``select`` keys are the
    protocol class names those plugins used. Named selection is the normal
    path: a capability with several implementations and no entry stays
    unselected, and its callers name one per use. Only a single provider is
    auto-selected, because there is nothing to choose; no other default is
    forced.

    ``universe`` is every capability any discovered plugin provides. A ``select``
    key outside this profile but inside the universe is left alone -- the config
    is global, so one profile's choice must not fail another profile. A key
    outside the universe is a typo and fails.
    """
    chosen: dict[type, str] = {}
    named: dict[str, type] = {}
    for cap in providers:
        first = named.setdefault(cap.__name__, cap)
        if first is not cap:
            raise ContractViolation(
                f"two capability protocols are both named {cap.__name__!r} "
                f"({first.__module__}, {cap.__module__}); "
                f"select could not tell them apart"
            )

    for key, impl in config.select.items():
        cap = named.get(key)
        if cap is None:
            if key in universe:
                continue  # this profile does not use it; another one might
            raise CapabilityNotFound(
                f"select {key} = {impl!r} names no capability; known: "
                f"{names(universe)}"
            )
        available = providers[cap]
        if impl not in available:
            raise CapabilityNotFound(
                f"select {key} = {impl!r} has no provider; available: "
                f"{names(available)}"
            )
        chosen[cap] = impl

    for cap, available in providers.items():
        if cap not in chosen and len(available) == 1:
            chosen[cap] = next(iter(available))
    return chosen


def _toposort(
    entries: list[Discovered], providers: Mapping[type, Mapping[str, str]]
) -> list[Discovered]:
    """Kahn's algorithm. Ties break on profile order, never on discovery order:
    discovery order is not stable across machines."""
    position = {e.key: i for i, e in enumerate(entries)}
    by_key = {e.key: e for e in entries}
    edges: dict[str, set[str]] = defaultdict(set)
    indegree = {e.key: 0 for e in entries}

    for entry in entries:
        for cap in entry.cls.requires:
            owners = providers.get(cap, {})
            if not owners:
                raise DependencyMissing(
                    f"plugin {entry.key!r} requires {cap.__name__}, which nothing provides"
                )
            for provider_key in owners.values():
                if provider_key != entry.key and entry.key not in edges[provider_key]:
                    edges[provider_key].add(entry.key)
                    indegree[entry.key] += 1

    ready = sorted((k for k, v in indegree.items() if not v), key=position.__getitem__)
    order: list[Discovered] = []
    while ready:
        key = ready.pop(0)
        order.append(by_key[key])
        for dependent in edges[key]:
            indegree[dependent] -= 1
            if not indegree[dependent]:
                ready.append(dependent)
        ready.sort(key=position.__getitem__)

    if len(order) != len(entries):
        raise DependencyCycle(
            "dependency cycle among: " + names(set(by_key) - {e.key for e in order})
        )
    return order


def _check_exclusive(entries: list[Discovered], profile: str) -> None:
    """A plugin bound to profiles installs in those alone. The binding is read
    off the class like every other declaration, so the refusal belongs to
    planning: it names the plugin and both profile names, before any setup.
    A binding that is not a tuple of profile names is the plugin's broken
    declaration, which no profile can fix."""
    for entry in entries:
        bound = getattr(entry.cls, "exclusive_profiles", ())
        if not isinstance(bound, tuple) or not all(isinstance(name, str) for name in bound):
            raise ContractViolation(
                f"plugin {entry.key!r} declares exclusive_profiles {bound!r}, "
                f"which is not a tuple of profile names"
            )
        if bound and profile not in bound:
            label = "profile" if len(bound) == 1 else "profiles"
            listed = ", ".join(repr(name) for name in bound)
            raise ConfigError(
                f"plugin {entry.key!r} is exclusive to {label} {listed}; "
                f"profile {profile!r} cannot install it"
            )


def _check_overrides(order: list[Discovered], config: AppConfig, profile: str) -> None:
    """Every plugin ``profiles.<profile>`` overrides must be in the assembly: an
    override for a plugin the profile does not install would never apply, and
    silently so. The profile's own overrides only -- another profile's are its
    business."""
    installed = {entry.key for entry in order}
    stray = sorted(config.profiles.get(profile, {}).keys() - installed)
    if stray:
        raise ConfigError(
            f"profile {profile!r} overrides plugin {stray[0]!r}, which it does not install"
        )


def solve(
    names: list[str],
    discovered: Mapping[str, Discovered],
    config: AppConfig,
    profile: str,
    plugin_config: Mapping[str, Any] | None = None,
) -> Plan:
    """Resolve ``names`` into a plan for ``profile``.

    ``plugin_config`` is the effective plugin tables, as ``plan_for`` merges
    them. ``None`` -- a caller that has no profile file at hand -- reads the
    tables off ``config`` alone: the global sections under the
    ``profiles.<profile>`` overrides, nothing carried.
    """
    entries = _collect(names, discovered, profile)
    providers = _providers(entries)
    # Every capability anything discovered provides, whether or not this profile
    # uses it: that is what tells a typo apart from another profile's choice.
    universe = {
        cap.__name__
        for item in discovered.values()
        for cap, _ in item.cls.provides
    }
    order = _toposort(entries, providers)
    selected = _selected(providers, config, universe)
    # After the structural checks, so a cycle, a missing provider or a bad
    # select keeps precedence; before the conversion, so a binding that
    # refuses the profile, or an override that cannot apply, is reported even
    # when a section is bad too.
    _check_exclusive(entries, profile)
    _check_overrides(order, config, profile)
    tables = plugin_tables(config, {}, profile) if plugin_config is None else plugin_config
    # Last, so every error above it keeps precedence over a bad section. The
    # raise is the point: the converted instances are built again where they
    # are handed out, never carried on the plan.
    sections.configs(order, tables)
    resources = _load_resources(order)
    return Plan(
        order=tuple(order),
        selected=selected,
        profile=profile,
        plugin_config=dict(tables),
        resources=resources,
    )


def _load_resources(order: list[Discovered]) -> tuple[LoadedPluginResources, ...]:
    """Load and validate every plugin's resource definitions and migrations.

    Validation is static and happens here, before any setup: bad YAML, unknown
    keys, schema/field errors, illegal scope/retention pairs, unknown bindings,
    bad actions, immutable paths, malformed migration directories and duplicate
    fully-qualified resource types all fail the plan.
    """
    loaded: list[LoadedPluginResources] = []
    seen: dict[str, str] = {item.type: "core" for item in builtin_definitions()}
    for entry in order:
        resources = load_plugin_resources(entry)
        for definition in resources.definitions:
            owner = seen.get(definition.type)
            if owner is not None:
                raise ContractViolation(
                    f"duplicate resource type {definition.type!r}: declared by "
                    f"{owner!r} and {resources.owner!r}"
                )
            seen[definition.type] = resources.owner
        loaded.append(resources)
    return tuple(loaded)
