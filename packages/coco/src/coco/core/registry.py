"""Profile registry.

A profile is data: a list of plugin names, plus whatever configuration sections
the file carries for that assembly. It never imports plugin classes — that is
what keeps a bundled plugin and a third-party one on the same footing, since
the profile cannot tell them apart. Which implementation a capability
uses is not a profile decision: the `select` map lives in the configuration
layers.

The sources, highest first: the user's ``<config>/profiles/<name>.yaml``
(``<config>`` comes from ``core.paths``), the ``core.profile_paths``
directories in the order they are declared, the profiles shipped inside the
`coco.profiles` data package, then the packages the ``coco.profile_packages``
entry points name. A source higher in that order shadows a profile of the same
name below it.

The data package is optional. A core-only build may ship no profiles at all,
in which case the registry simply has nothing bundled to offer.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from importlib.resources.abc import Traversable
from importlib.resources import files
from pathlib import Path
from typing import Any

from coco.api.config import AppConfig
from coco.api.errors import ConfigError, DiscoveryError
from coco.core import paths
from coco.core.resolve import names
from coco.core.yaml import read_yaml

BUNDLED_PACKAGE = "coco.profiles"

#: Entry points in this group name packages that ship bundled profiles, the way
#: ``coco.plugins`` names plugins.
PROFILE_PACKAGE_GROUP = "coco.profile_packages"


@dataclass(frozen=True)
class ProfileDefinition:
    """One profile file, read whole.

    ``plugins`` is the listing. ``carried`` is every other top-level key, each
    a table: the lowest configuration layer for the assembly, below the user's
    own file.
    """

    plugins: list[str]
    carried: dict[str, Any]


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
            if item.name.endswith(".yaml"):
                profile = item.name.removesuffix(".yaml")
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


def _profile_dirs(config: AppConfig | None) -> list[Path]:
    """The ``core.profile_paths`` directories, ``~`` expanded and resolved
    against the config home when relative, in declared order. One that does
    not exist is left out: the list names places to look, not files that must
    be there."""
    if config is None:
        return []
    home = paths.config_home()
    dirs: list[Path] = []
    for entry in config.core.profile_paths:
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = home / path
        if path.is_dir():
            dirs.append(path)
    return dirs


def profile_files(config: AppConfig | None = None) -> dict[str, Any]:
    """Where each visible profile lives, by name. A user profile shadows an
    extra one, an extra one shadows a bundled one.

    ``config`` brings in ``core.profile_paths``: its directories sit between
    the user's and the bundled package's, an earlier entry shadowing a later
    one. Without it only the user directory and the bundled roots are read.

    The sources are read differently -- a user or extra profile is a ``Path``,
    a bundled one is an importlib ``Traversable`` -- and that difference is
    confined to this function so nothing else has to know about it.
    """
    found: dict[str, Any] = {}
    for root in _bundled_roots():
        # `.name` and removesuffix, not `.stem`: a Traversable is not a Path.
        for item in root.iterdir():
            if item.name.endswith(".yaml"):
                found[item.name.removesuffix(".yaml")] = item
    extras: dict[str, Any] = {}
    for directory in _profile_dirs(config):
        for item in directory.glob("*.yaml"):
            extras.setdefault(item.stem, item)  # the first directory to ship it wins
    found.update(extras)
    here = paths.profiles_dir()
    if here.is_dir():
        for item in here.glob("*.yaml"):
            found[item.stem] = item
    return found


def profile(name: str, found: Mapping[str, Any] | None = None) -> ProfileDefinition:
    """Read ``name``'s profile file whole: the plugin list and the sections it
    carries. A user profile shadows a bundled one.

    ``found`` lets a caller that is already sweeping every profile pass the
    lookup in, instead of re-scanning the directories once per profile.
    """
    path = (found if found is not None else profile_files()).get(name)
    if path is None:
        raise DiscoveryError(
            f"profile {name!r} does not exist; available: {names(profile_files())}"
        )
    data = read_yaml(path, what="profile")

    declared = data.get("plugins", [])
    if not isinstance(declared, list) or not all(isinstance(n, str) for n in declared):
        raise ConfigError(f"profile {name!r}: plugins must be a list of strings")
    carried: dict[str, Any] = {}
    for key, value in data.items():
        if key == "plugins":
            continue
        if not isinstance(value, Mapping):
            raise ConfigError(f"profile {name!r}: section {key!r} must be a table")
        carried[key] = dict(value)
    return ProfileDefinition(plugins=list(declared), carried=carried)


def plugin_names(name: str, found: Mapping[str, Any] | None = None) -> list[str]:
    """The plugin list for ``name``: ``profile`` read for its listing alone."""
    return profile(name, found).plugins
