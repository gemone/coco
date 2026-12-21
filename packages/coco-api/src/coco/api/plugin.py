"""Plugin base class.

Identity comes from the entry point key, so a plugin never maintains a ``name``
string of its own. That removes the whole class of "declared name differs from
entry point name" bugs.

Lifecycle is runtime's job: the core only loads and organizes. ``setup`` and
``teardown`` are the two hooks runtime calls, in resolved order.
"""

from dataclasses import dataclass
from typing import ClassVar, Literal

from coco.api.config import Section
from coco.api.context import Context

#: Capability type -> the implementation name this plugin provides, e.g.
#: ``((ChatTransport, "echo"),)``.
Provides = tuple[tuple[type, str], ...]


@dataclass(frozen=True)
class StoreSlot:
    """A storage slot a plugin asks the core for: ``name`` is the directory name
    under the plugin's namespace, ``kind`` picks the home (``state`` for small
    local state, ``data`` for bulk data).

    The name is one bare directory name: empty, a separator or a dot segment
    would address something other than a slot of the plugin's own, so the
    declaration is refused at construction.
    """

    name: str
    kind: Literal["state", "data"] = "state"

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.name in (".", "..")
            or "/" in self.name
            or "\\" in self.name
            or ".." in self.name
        ):
            raise ValueError("store slot names are bare directory names")


class Plugin:
    """Base class for every plugin.

    ``provides`` states which implementation names this plugin will register. The
    names have to be declared here rather than appearing for the first time in
    ``setup``: ``select`` validation and ``coco doctor`` both run before setup,
    and neither can check a name it cannot see yet.

    ``config_spec`` declares this plugin's configuration section as a ``Section``
    struct, on the class like ``provides``: the plan validates the declaration
    before any setup runs, and ``ctx.config(Spec)`` hands back the converted,
    frozen instance. ``None`` -- the default -- keeps the raw ``[<plugin>]``
    table passing through verbatim, the third-party adoption path.

    ``exclusive_profiles`` names the profiles this plugin is meant for. Empty
    -- the default -- installs it wherever a profile lists it; a non-empty
    tuple binds it to those names, and an assembly from any other profile that
    installs it fails at planning, naming the plugin and both profile names.
    The binding is read off the class at planning, like ``provides``, so it is
    checked before any setup runs.

    ``stores`` declares the storage slots the plugin asks the core for. A slot
    is a request, not an address: the core grants
    ``<state or data home>/<plugin key>/<name>/`` and creates it, so a plugin
    that declares nothing gets no storage -- ``ctx.store`` refuses. A plugin
    relocates a granted slot only through a path field of its own section.

    ``requires`` are hard dependencies and take part in ordering. ``wants`` are
    soft: they do not affect ordering, and the plugin handles their absence
    itself with ``ctx.try_select``.
    """

    provides: ClassVar[Provides] = ()
    config_spec: ClassVar[type[Section] | None] = None
    exclusive_profiles: ClassVar[tuple[str, ...]] = ()
    stores: ClassVar[tuple[StoreSlot, ...]] = ()
    requires: ClassVar[tuple[type, ...]] = ()
    wants: ClassVar[tuple[type, ...]] = ()
    #: Glob patterns for YAML resource definitions inside this plugin's
    #: package directory; loaded and validated at discovery/plan time.
    resource_files: ClassVar[tuple[str, ...]] = ()
    #: Migration root relative to the plugin package directory; a missing
    #: directory means no migrations. ``None`` or ``""`` disables it.
    migration_dir: ClassVar[str | None] = "migrations"

    async def setup(self, ctx: Context) -> None:
        """Wire up. Connections, discovery, and fetches all finish here and get cached."""

    async def teardown(self) -> None:
        """Clean up.

        Runs before the plugin's ``ctx.on_shutdown`` callbacks, which then run in
        reverse registration order. Both happen on disposal, whether the process
        is shutting down or setup failed.
        """
