"""Plugin base class.

Identity comes from the entry point key, so a plugin never maintains a ``name``
string of its own. That removes the whole class of "declared name differs from
entry point name" bugs.

Lifecycle is runtime's job: the core only loads and organizes. ``setup`` and
``teardown`` are the two hooks runtime calls, in resolved order.
"""

from typing import ClassVar

from coco.api.config import Section
from coco.api.context import Context

#: Capability type -> the implementation name this plugin provides, e.g.
#: ``((ChatTransport, "echo"),)``.
Provides = tuple[tuple[type, str], ...]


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

    ``requires`` are hard dependencies and take part in ordering. ``wants`` are
    soft: they do not affect ordering, and the plugin handles their absence
    itself with ``ctx.try_select``.
    """

    provides: ClassVar[Provides] = ()
    config_spec: ClassVar[type[Section] | None] = None
    requires: ClassVar[tuple[type, ...]] = ()
    wants: ClassVar[tuple[type, ...]] = ()

    async def setup(self, ctx: Context) -> None:
        """Wire up. Connections, discovery, and fetches all finish here and get cached."""

    async def teardown(self) -> None:
        """Clean up.

        Runs before the plugin's ``ctx.on_shutdown`` callbacks, which then run in
        reverse registration order. Both happen on disposal, whether the process
        is shutting down or setup failed.
        """
