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
from coco.core import discovery, registry, resolve
from coco.core.resolve import Plan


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
    """
    name = profile or config.core.profile
    found = dict(discovered if discovered is not None else discovery.plugins())
    listing = list(registry.plugin_names(name, profiles))
    if extra:
        found.update(extra)
        listing.extend(extra)
    return resolve.solve(listing, found, config, name)
