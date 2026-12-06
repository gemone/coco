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
from importlib.resources.abc import Traversable
from pathlib import Path

from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.core import discovery, registry, resolve
from coco.core.config import plugin_tables
from coco.core.resolve import Plan, names


def plan_for(
    config: AppConfig,
    *,
    profile: str | None = None,
    discovered: Mapping[str, discovery.Discovered] | None = None,
    profiles: Mapping[str, Path | Traversable] | None = None,
    extra: Mapping[str, discovery.Discovered] | None = None,
) -> Plan:
    """Resolve a profile into a plan without instantiating anything.

    The default lives on ``CoreConfig.profile``, in one place: a second fallback
    here would be unreachable and would quietly disagree with the first.

    ``extra`` is the driver's injection seam: driver-contributed plugins join
    the plan without touching profile files or entry points. The entries merge
    into the discovered map -- a colliding key replaces the discovered one --
    and their keys are appended to the profile's own names, so ordering and
    validation are identical to a discovered plugin; a name the profile also
    lists fails exactly the way listing it twice in the profile would.

    The plugin tables the plan is validated against merge here, low to high:
    what the profile file carries, the global sections, the
    ``profiles.<name>`` overrides (``coco.core.config.plugin_tables``), and
    the plan carries the result. Every name under ``profiles:`` must be a
    registered profile, whatever profile is being planned -- the section is
    global, so one typo would otherwise fail nothing and apply never.
    """
    name = profile or config.core.profile
    found = dict(discovered if discovered is not None else discovery.plugins())
    files = registry.profile_files(config) if profiles is None else profiles
    definition = registry.profile(name, files)
    _check_profile_names(config, files)
    listing = list(definition.plugins)
    if extra:
        found.update(extra)
        listing.extend(extra)
    tables = plugin_tables(config, definition.carried, name)
    return resolve.solve(listing, found, config, name, plugin_config=tables)


def _check_profile_names(config: AppConfig, files: Mapping[str, Path | Traversable]) -> None:
    """Every name under ``profiles:`` must resolve to a registered profile: an
    override for a profile that does not exist is a typo that would never
    apply. Checked whole, and for every plan -- not only the one being run."""
    missing = sorted(config.profiles.keys() - files.keys())
    if missing:
        raise ConfigError(f"profile {missing[0]!r} does not exist; available: {names(files)}")
