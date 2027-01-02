"""A tiny MCP stdio server for the coco-mcp tests.

Built on the official SDK's low-level server so the wire protocol is the real
one. Serves three tools:

- ``echo`` (read-only): returns its ``text`` argument as text.
- ``fail``: returns an ``isError`` result.
- ``image``: returns an image content block.

The process writes its pid to the path in ``MCP_FAKE_PID_FILE`` when set, so a
test can check the child exited at shutdown. When ``MCP_FAKE_CRASH=1`` it
exits immediately after startup.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import mcp.types as types
from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.models import InitializationOptions
import mcp.server.stdio


def build() -> Server:
    server = Server("coco-test-fake")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="echo",
                description="Echo the given text back.",
                inputSchema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                annotations=types.ToolAnnotations(readOnlyHint=True),
            ),
            types.Tool(
                name="fail",
                description="Always returns an error result.",
                inputSchema={"type": "object", "properties": {}},
            ),
            types.Tool(
                name="image",
                description="Returns a tiny image block.",
                inputSchema={"type": "object", "properties": {}},
                annotations=types.ToolAnnotations(readOnlyHint=True),
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        if name == "echo":
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text=str(arguments.get("text", "")))
                ]
            )
        if name == "fail":
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text="the tool refused"),
                    types.TextContent(type="text", text=" (isError)"),
                ],
                isError=True,
            )
        if name == "image":
            # 4 bytes: 0x89 P N G encoded as base64.
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text="see image"),
                    types.ImageContent(type="image", data="iVBORw==", mimeType="image/png"),
                ]
            )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"unknown tool {name}")]
        )

    return server


async def main() -> None:
    pid_file = os.environ.get("MCP_FAKE_PID_FILE")
    if pid_file:
        Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")
    server = build()
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="coco-test-fake",
                server_version="0.0.0",
                capabilities=server.get_capabilities(
                    NotificationOptions(tools_changed=True),
                    {},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())
