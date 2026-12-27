"""Packaging metadata: a distribution ships the plugins its profiles name.

A profile resolves plugin names, not code: the distribution that ships a
profile must depend on every plugin distribution the profile lists, or a
clean install of that distribution alone fails at plan time. The workspace
root installs every package, so only this check sees the gap.
"""

from __future__ import annotations

import importlib.util
import re
import tomllib
from importlib.metadata import entry_points
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

#: The profile files every workspace package ships, code or data.
PROFILES = sorted(ROOT.glob("packages/*/src/coco/*/profiles/*.yaml"))

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def plugin_distributions() -> dict[str, str]:
    """Plugin entry-point key -> the distribution providing it."""
    found: dict[str, str] = {}
    for point in entry_points(group="coco.plugins"):
        dist = point.dist
        if dist is not None:
            found[point.name] = dist.name.lower().replace("_", "-")
    return found


def requirement_names(pyproject: Path) -> set[str]:
    """The distribution names a pyproject's dependencies name."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    names = set()
    for requirement in data["project"]["dependencies"]:
        match = _NAME.match(requirement)
        if match is not None:
            names.add(match.group().lower().replace("_", "-"))
    return names


@pytest.mark.parametrize(
    "profile_file",
    PROFILES,
    ids=[f"{path.relative_to(ROOT).parts[1]}/{path.name}" for path in PROFILES],
)
def test_the_shipping_distribution_depends_on_every_plugin_the_profile_lists(profile_file: Path):
    """Every listed plugin resolves to an installed distribution, and every
    one another package provides is in the shipping distribution's own
    dependencies -- its own entry points excepted."""
    owner = profile_file.relative_to(ROOT).parts[1]
    listed = yaml.safe_load(profile_file.read_text(encoding="utf-8"))["plugins"] or []
    providers = plugin_distributions()
    requires = requirement_names(ROOT / "packages" / owner / "pyproject.toml")

    unknown = sorted(name for name in listed if name not in providers)
    missing = sorted(
        name
        for name in listed
        if name in providers
        and providers[name] != owner
        and providers[name] not in requires
    )

    assert not unknown, f"{profile_file.name} names plugins nothing provides: {unknown}"
    assert not missing, f"{owner} must depend on the plugins its profile lists: {missing}"


def test_the_flet_front_is_absent_from_the_workspace():
    """The desktop front is gone: no ``gui`` command entry point, and neither
    the Flet package nor the old ``coco.flet`` module is importable."""
    commands = {point.name for point in entry_points(group="coco.commands")}
    assert "gui" not in commands
    assert importlib.util.find_spec("flet") is None
    assert importlib.util.find_spec("coco.flet") is None
