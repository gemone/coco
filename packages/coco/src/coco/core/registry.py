"""Profile registry.

A profile is data: a list of plugin names. It never imports plugin classes —
that is what keeps a bundled plugin and a third-party one on the same footing,
since the profile cannot tell them apart. Which implementation a capability
uses is not a profile decision: the `[select]` map lives in the configuration
layers.

Two sources, user first: ``<config>/profiles/<name>.toml`` -- where ``<config>``
comes from ``core.paths`` -- then the
profiles shipped inside the `coco.profiles` data package. A user profile shadows
a bundled one of the same name.

The data package is optional. A core-only build may ship no profiles at all, in
which case the registry simply has nothing bundled to offer.
"""

from collections.abc import Mapping
from importlib.metadata import entry_points
from importlib.resources.abc import Traversable
from importlib.resources import files
from typing import Any

from coco.api.errors import ConfigError, DiscoveryError
from coco.core import paths
from coco.core.resolve import names
from coco.core.toml import read_toml

BUNDLED_PACKAGE = "coco.profiles"

#: Entry points in this group name packages that ship bundled profiles, the way
#: ``coco.plugins`` names plugins.
PROFILE_PACKAGE_GROUP = "coco.profile_packages"


def _bundled_roots() -> list[Traversable]:
    """Every bundled profile root: the core's own, then entry-point packages.

    A profile package that cannot be loaded is a discovery error naming the
    entry point -- the same standard a broken plugin entry point is held to.
    Two roots shipping the same profile name is a discovery error whichever
    two roots they are; entry-point roots are visited by name so the rejection
    is deterministic.
    """
    roots: list[Traversable] = []
    shipped: dict[str, str] = {}

    def take(label: str, root: Traversable) -> None:
        for item in root.iterdir():
            if item.name.endswith(".toml"):
                profile = item.name.removesuffix(".toml")
                if profile in shipped:
                    raise DiscoveryError(
                        f"profile {profile!r} ships from two packages: "
                        f"{shipped[profile]!r} and {label!r}"
                    )
                shipped[profile] = label
        roots.append(root)

    try:
        root = files(BUNDLED_PACKAGE)
    except (ModuleNotFoundError, TypeError):
        pass
    else:
        if root.is_dir():
            take(BUNDLED_PACKAGE, root)

    declared = sorted(entry_points(group=PROFILE_PACKAGE_GROUP), key=lambda ep: ep.name)
    for ep in declared:
        try:
            root = files(ep.load())
        except Exception as exc:
            raise DiscoveryError(f"profile package {ep.name!r} failed to load: {exc!r}") from exc
        if root.is_dir():
            take(ep.name, root)
    return roots


def profile_files() -> dict[str, Any]:
    """Where each visible profile lives, by name. User shadows bundled.

    The sources are read differently -- a user profile is a ``Path``, a bundled
    one is an importlib ``Traversable`` -- and that difference is confined to
    this function so nothing else has to know about it.
    """
    found: dict[str, Any] = {}
    for root in _bundled_roots():
        # `.name` and removesuffix, not `.stem`: a Traversable is not a Path.
        for item in root.iterdir():
            if item.name.endswith(".toml"):
                found[item.name.removesuffix(".toml")] = item
    here = paths.profiles_dir()
    if here.is_dir():
        for item in here.glob("*.toml"):
            found[item.stem] = item
    return found


def plugin_names(name: str, found: Mapping[str, Any] | None = None) -> list[str]:
    """Read the plugin list for ``name``. A user profile shadows a bundled one.

    ``found`` lets a caller that is already sweeping every profile pass the
    lookup in, instead of re-scanning both directories once per profile.
    """
    path = (found if found is not None else profile_files()).get(name)
    if path is None:
        raise DiscoveryError(
            f"profile {name!r} does not exist; available: {names(profile_files())}"
        )
    data = read_toml(path, what="profile")

    declared = data.get("plugins", [])
    if not isinstance(declared, list) or not all(isinstance(n, str) for n in declared):
        raise ConfigError(f"profile {name!r}: plugins must be a list of strings")
    return list(declared)
