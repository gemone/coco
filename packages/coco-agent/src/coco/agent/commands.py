"""The agent's built-in slash commands, contributed through the extension
point.

The drive dispatches them like any plugin command; only the front's own
``/menu`` interception and the four drive built-ins (``menu``, ``model``,
``reload``, ``quit``) live outside this plugin.
"""

from coco.api.commands import CommandPlugin
from coco.api.context import Context
from coco.api.hooks import hookimpl


class ToolsCommand:
    """``/tools``: the aggregated toolset, one line per tool."""

    name = "tools"
    summary = "list the aggregated toolset"

    async def run(self, ctx: Context, arguments: str) -> str | None:
        caller = getattr(ctx.hook, "tools", None)
        contributed = caller() if caller is not None else ()
        tools = tuple(tool for batch in contributed for tool in batch)
        if not tools:
            return "(no tools)"
        return "\n".join(
            f"{tool.name}  ro" if tool.read_only else tool.name for tool in tools
        )


class BuiltinCommands(CommandPlugin):
    """The agent's built-in command set."""

    @hookimpl
    def commands(self) -> tuple[ToolsCommand, ...]:
        return (ToolsCommand(),)
