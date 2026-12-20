"""Planning: discover, then solve. No side effects.

This is the core's answer to "what would run?", and it stops before anything is
instantiated. Discovery does import each plugin module to read its declarations,
so module-level code runs; what does not run is any ``setup``. That is why
`coco explain` and `coco doctor` can report on an assembly — and why a broken
profile fails here, loudly, rather than halfway through setup.

The split from `runtime` is the point: planning is static and belongs to core;
setting plugins up is execution and belongs to a driver.
"""

from collections.abc import Mapping
from dataclasses import replace
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import cast

from coco.api.assembly import AssemblyRequest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.core import discovery, registry, resolve
from coco.core.config import load, plugin_tables
from coco.core.resolve import Plan, names


def plan(request: AssemblyRequest) -> Plan:
    """Resolve an assembly request into a plan without instantiating anything.

    ``request.sources`` replaces entry-point discovery when the host supplies
    it; ``request.extra`` merges on top with the historical override/append
    semantics.  A pre-merged ``request.config`` skips config loading, while a
    project root still selects the project config layer.
    """
    project = request.project
    root = project.root if project is not None else Path.cwd()
    config = request.config
    if config is None:
        config = load(project.root if project is not None else None)
    found = dict(
        request.sources if request.sources is not None else discovery.plugins()
    )
    files = (
        registry.profile_files(config)
        if request.profile_files is None
        else request.profile_files
    )
    name = request.profile or config.core.profile
    definition = registry.profile(name, files)
    _check_profile_names(config, files)
    listing = list(definition.plugins)
    if request.extra:
        found.update(request.extra)
        listing.extend(request.extra)
    tables = plugin_tables(config, definition.carried, name)
    solved = resolve.solve(listing, found, config, name, plugin_config=tables)
    return replace(
        solved,
        root=root,
        project=project,
        runtime_id=request.runtime_id,
    )


def plan_for(
    config: AppConfig,
    *,
    profile: str | None = None,
    discovered: Mapping[str, discovery.Discovered] | None = None,
    profiles: Mapping[str, Path | Traversable] | None = None,
    extra: Mapping[str, discovery.Discovered] | None = None,
) -> Plan:
    """Backward-compatible profile planning wrapper.

    New callers should build an :class:`AssemblyRequest` and call :func:`plan`;
    this preserves the old keyword surface for the CLI, tests, and existing
    hosts.
    """
    request = AssemblyRequest(
        profile=profile,
        config=config,
        sources=cast(Mapping[str, discovery.Discovered] | None, discovered),
        extra=cast(Mapping[str, discovery.Discovered], extra or {}),
        profile_files=cast(Mapping[str, Path] | None, profiles),
    )
    return plan(request)


def _check_profile_names(config: AppConfig, files: Mapping[str, Path | Traversable]) -> None:
    """Every name under ``profiles:`` must resolve to a registered profile: an
    override for a profile that does not exist is a typo that would never
    apply. Checked whole, and for every plan -- not only the one being run."""
    missing = sorted(config.profiles.keys() - files.keys())
    if missing:
        raise ConfigError(f"profile {missing[0]!r} does not exist; available: {names(files)}")
