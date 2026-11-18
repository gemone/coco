"""The tool contract: an extension point, not a capability.

Tools are many-contributors: any number of plugins contribute tools, and the
loop aggregates all of them. That is an extension point (pluggy hookspec), not
a capability (``select`` picks one of many) -- the distinction coco.api.hooks
documents. The hook is synchronous and returns tool objects whose ``run()`` is
async, which is compatible: pluggy gathers the objects, the loop awaits
``run()``.
"""

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from coco.api.context import Context
from coco.api.hooks import hookspec
from coco.api.plugin import Plugin


class Tool(Protocol):
    """One callable the model may invoke.

    ``parameters`` is the JSON Schema object describing ``run``'s arguments.
    A result goes back to the model as ``Message.tool``; a tool reports
    failure by raising, and the loop turns the exception into the result
    text.
    """

    name: str
    description: str
    parameters: Mapping[str, Any]
    read_only: bool

    async def run(self, arguments: Mapping[str, Any]) -> str: ...


class ToolsSpec:
    """Extension point: aggregate every contributed tool.

    ``background_jobs`` lets a tool plugin that manages background jobs report
    how many are still running. The loop sums every implementation's answer --
    an implementation that does not override the hook means zero -- and uses
    the total so a turn waiting on a background job is not treated as making
    no progress.
    """

    @hookspec
    def tools(self) -> Iterable[Tool]:
        # Return this plugin's tools. Synchronous; called once per turn.
        ...

    @hookspec
    def background_jobs(self) -> int:
        # Return this plugin's count of live background jobs. Synchronous.
        ...


class ToolPlugin(Plugin):
    """Base for plugins that contribute tools through the extension point.

    ``setup`` registers the spec and this plugin's implementations, in that
    order: the core refuses an implementation whose spec was never declared
    (``ContractViolation``). Registering the same spec class from several
    plugins is safe (pluggy's ``add_hookspecs`` is re-entrant), so setup
    order stays irrelevant.
    """

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(ToolsSpec)
        ctx.register_hooks(self)
