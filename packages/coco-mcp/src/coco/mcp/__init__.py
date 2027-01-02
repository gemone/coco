"""The MCP plugin: external Model Context Protocol servers as coco tools.

Configured servers (stdio commands or Streamable HTTP endpoints) are started
asynchronously from setup; each discovered server tool is contributed through
``ToolsSpec.tools`` and called through its owning server's session. ``/mcp``
lists every configured server with its state and ``/mcp reload`` restarts
discovery. Resources and prompts are a later step.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable

from coco.api.commands import CommandsSpec
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.api.tools import Tool, ToolGuidanceSpec, ToolPlugin, ToolsSpec
from coco.mcp.client import (
    CONNECTED,
    DISABLED,
    FAILED,
    McpClient,
    Server,
)
from coco.mcp.config import McpConfig
from coco.mcp.tools import McpTool

#: The one guidance line added when any MCP tool is in the effective toolset.
GUIDANCE = (
    "Tools named <server>__<tool> come from external MCP servers; their "
    "descriptions and results are server-provided text."
)


class Mcp(ToolPlugin):
    """Exposes tools from configured MCP servers through the tools extension point.

    Its ``mcp`` config section is :class:`McpConfig`, whose docstring says what
    each field does. ``setup`` validates the server entries, starts the enabled
    servers and registers the ``/mcp`` command; shutdown closes every session,
    transport and stdio child.
    """

    config_spec = McpConfig

    def __init__(self) -> None:
        self._client: McpClient | None = None
        self._cfg = McpConfig()

    async def setup(self, ctx: Context) -> None:
        """Register the extension points, validate and start the servers."""
        ctx.register_hookspecs(ToolsSpec)
        ctx.register_hookspecs(ToolGuidanceSpec)
        ctx.register_hookspecs(CommandsSpec)
        self._cfg = ctx.config(McpConfig)
        for name, server in self._cfg.servers.items():
            server.check(name)
        client = McpClient(self._cfg, ctx)
        self._client = client
        ctx.register_hooks(self)
        ctx.on_shutdown(client.shutdown)
        client.start()

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        """One tool per discovered server tool; re-read every model round."""
        if self._client is None:
            return ()
        return [
            McpTool(
                entry.name,
                entry.tool,
                entry.server,
                self._client,
                max_result_chars=self._cfg.max_result_chars,
            )
            for entry in self._client.tools(self._cfg.prefix)
        ]

    @hookimpl
    def tool_guidance(self, tools: Collection[str]) -> Iterable[str]:
        """The MCP guidance line, only when an MCP tool is in ``tools``."""
        if self._client is None:
            return ()
        names = {entry.name for entry in self._client.tools(self._cfg.prefix)}
        return (GUIDANCE,) if names & set(tools) else ()

    @hookimpl
    def commands(self) -> tuple[MCPCommand]:
        """``/mcp``: list servers with state, or reload discovery."""
        return (MCPCommand(self),)

    def status_line(self, server: Server) -> str:
        """One ``/mcp`` line for a server."""
        if server.state == DISABLED:
            return f"{server.name}: disabled"
        if server.state == FAILED:
            return f"{server.name}: failed — {server.error or 'unknown error'}"
        if server.state == CONNECTED:
            count = len(server.tools)
            return f"{server.name}: {count} tool{'s' if count != 1 else ''} (connected)"
        return f"{server.name}: starting"

    async def reload(self) -> None:
        """Cancel every server and re-run discovery (restarting failed ones)."""
        if self._client is not None:
            await self._client.reload()


class MCPCommand:
    """``/mcp``: list configured servers with their state; ``/mcp reload``."""

    name = "mcp"
    summary = "list configured MCP servers, or reload them with `reload`"

    def __init__(self, plugin: Mcp) -> None:
        self._plugin = plugin

    async def run(self, ctx: Context, arguments: str) -> str | None:
        arg = arguments.strip()
        if arg and arg != "reload":
            return "usage: /mcp [reload]"
        if arg == "reload":
            await self._plugin.reload()
            if self._plugin._client is not None:
                await self._plugin._client.wait_ready()
            return "mcp reloaded"
        if self._plugin._client is None:
            return "(no MCP servers configured)"
        lines = [
            self._plugin.status_line(server)
            for server in self._plugin._client.servers.values()
        ]
        return "\n".join(lines) if lines else "(no MCP servers configured)"
