"""The command contract: an extension point, not a capability.

Commands are many-contributors: any number of plugins contribute commands, the
chat drive dispatches them, and the front lists them for slash completion.
That is an extension point (pluggy hookspec), not a capability (``[select]``
picks one of many) -- the distinction ``coco.api.hooks`` documents. The hook is
synchronous and returns command objects whose ``run()`` is async, which is
compatible: pluggy gathers the objects, the drive awaits ``run()``.
"""

from collections.abc import Iterable
from typing import Protocol

from coco.api.context import Context
from coco.api.hooks import hookspec
from coco.api.plugin import Plugin


class Command(Protocol):
    """One slash command a plugin contributes.

    ``name`` is bare (no leading slash). The drive dispatches ``/name args``;
    the front lists ``name`` with its one-line ``summary`` during completion.
    Commands are a many-contributors extension point: the drive dispatches,
    the front lists.
    """

    name: str
    summary: str

    async def run(self, ctx: Context, arguments: str) -> str | None: ...


class CommandsSpec:
    """Extension point: aggregate every contributed command."""

    @hookspec
    def commands(self) -> Iterable[Command]:
        # Return this plugin's commands. Synchronous; called once per session.
        ...


class CommandPlugin(Plugin):
    """Base for plugins that contribute commands through the extension point.

    ``setup`` registers the spec and this plugin's implementations, in that
    order: the core refuses an implementation whose spec was never declared
    (``ContractViolation``). Registering the same spec class from several
    plugins is safe (pluggy's ``add_hookspecs`` is re-entrant), so setup
    order stays irrelevant.
    """

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(CommandsSpec)
        ctx.register_hooks(self)
