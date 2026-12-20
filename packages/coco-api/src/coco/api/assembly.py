"""Assembly contracts shared by the core and external hosts.

An assembly is a resolved set of plugins plus the repository root and
configuration it runs against.  The core builds one from a profile; an external
host may supply its own plugin sources, pre-loaded configuration, or external
profile files.  Both paths use the same ``AssemblyRequest`` and the same
validation, setup, ownership and teardown rules.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from coco.api.config import AppConfig
from coco.api.errors import ContractViolation

if TYPE_CHECKING:
    from coco.api.plugin import Plugin


@dataclass(frozen=True, slots=True)
class ProjectRef:
    """A project root the assembly runs against.

    ``key`` is the host's stable project identity; ``root`` is the working
    directory tools and context hooks use.  The core never scans or registers
    projects -- it only carries this reference.
    """

    key: str
    root: Path
    name: str = ""
    profile: str = ""

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("ProjectRef.key must not be empty")
        object.__setattr__(self, "root", Path(self.root))


@dataclass(frozen=True, slots=True)
class PluginSource:
    """Where one plugin in an assembly comes from.

    ``cls`` carries the static declarations planning reads (``provides``,
    ``requires``, ``config_spec``, ``exclusive_profiles``).  ``factory`` lets a
    host construct the instance with dependencies; ``None`` means ``cls()``.
    A factory returning a prebuilt instance is allowed, but that instance is
    single-use: the runtime owns its setup and teardown once.
    """

    key: str
    cls: type[Plugin]
    dist: str = "?"
    version: str = "?"
    factory: Callable[[], Plugin] | None = None

    def __post_init__(self) -> None:
        from coco.api.plugin import Plugin

        declared: Any = self.cls
        if not isinstance(declared, type) or not issubclass(declared, Plugin):
            raise ContractViolation(
                f"plugin source {self.key!r} declares a class that is not a Plugin: {self.cls!r}"
            )
        factory: Any = self.factory
        if factory is not None and not callable(factory):
            raise ContractViolation(
                f"plugin source {self.key!r} declares a non-callable factory: {factory!r}"
            )

    def build(self) -> Plugin:
        """Instantiate the plugin, validating the factory's return type."""
        plugin = self.cls() if self.factory is None else self.factory()
        if not isinstance(plugin, self.cls):
            raise ContractViolation(
                f"plugin source {self.key!r} built {plugin!r}, "
                f"which is not an instance of {self.cls.__name__}"
            )
        return plugin


@dataclass(frozen=True, slots=True)
class AssemblyRequest:
    """What to assemble, and which sources the host makes available.

    ``profile`` picks the profile name; ``None`` lets ``CoreConfig.profile``
    decide.  ``project`` gives the working directory and project identity;
    ``None`` keeps the process cwd.  ``config`` lets an external host supply a
    merged ``AppConfig``; otherwise the core loads it from the project root.
    ``sources`` replaces entry-point discovery when supplied, while ``extra``
    adds or overrides individual plugins on top of whatever discovery finds.
    ``profile_files`` supplies external profile files using the same precedence
    rules as ``plan_for``'s historical mapping.
    """

    profile: str | None = None
    project: ProjectRef | None = None
    config: AppConfig | None = None
    sources: Mapping[str, PluginSource] | None = None
    extra: Mapping[str, PluginSource] = field(default_factory=dict)
    profile_files: Mapping[str, Path] | None = None
    runtime_id: str | None = None
