"""The MCP tools: one ``Tool`` per discovered server tool.

Each tool forwards its arguments to the owning server's session and maps the
server's content blocks to text: ``TextContent`` joined, ``ImageContent`` as a
text placeholder naming the MIME type and base64 size (images are not
forwarded yet, #47), embedded resources and resource links as URI/text lines.
An ``isError`` result raises, so the loop records it as a tool error.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mcp.types as types

from coco.api.text import clip
from coco.mcp.client import McpClient, Server


class McpTool:
    """One discovered MCP tool exposed through coco's ``Tool`` protocol.

    ``parameters`` is the server's ``inputSchema`` verbatim; ``read_only`` is
    the server's ``annotations.readOnlyHint`` when present, ``False``
    otherwise. ``run`` forwards the arguments to the owning server and returns
    the mapped text, clipped to ``max_result_chars`` when non-zero.
    """

    def __init__(
        self,
        name: str,
        tool: types.Tool,
        server: Server,
        client: McpClient,
        *,
        max_result_chars: int,
    ) -> None:
        self.name = name
        self._tool = tool
        self._server = server
        self._client = client
        self._max_result_chars = max_result_chars
        self.description = tool.description or ""
        self.parameters: Mapping[str, Any] = tool.inputSchema
        annotations = tool.annotations
        self.read_only = bool(
            annotations is not None and annotations.readOnlyHint is True
        )

    async def run(self, arguments: Mapping[str, Any]) -> str:
        """Call the server tool with the model's arguments and map its result."""
        result = await self._client.call(
            self._server, self._tool.name, dict(arguments)
        )
        text = render_content(result.content)
        if result.isError:
            raise ValueError(text or "(mcp tool returned an error)")
        if not text and result.structuredContent is not None:
            text = _json(result.structuredContent)
        if self._max_result_chars:
            return clip(text, self._max_result_chars)
        return text


def render_content(blocks: list[types.ContentBlock]) -> str:
    """The text of a ``tools/call`` content list, one part per block.

    Text blocks keep their text; image blocks become the placeholder naming the
    MIME type and base64 size; embedded resources become a URI line plus their
    text (or a blob placeholder); resource links become a URI line naming the
    link; audio blocks become a placeholder too.
    """
    return "\n".join(part for part in map(_render_block, blocks) if part)


def _render_block(block: types.ContentBlock) -> str:
    if isinstance(block, types.TextContent):
        return block.text
    if isinstance(block, types.ImageContent):
        size = base64_size(block.data)
        return (
            f"[image {block.mimeType} {size} bytes — image results are not "
            f"forwarded yet (#47)]"
        )
    if isinstance(block, types.AudioContent):
        size = base64_size(block.data)
        return f"[audio {block.mimeType} {size} bytes — audio results are not forwarded yet]"
    if isinstance(block, types.EmbeddedResource):
        resource = block.resource
        uri = str(resource.uri)
        if isinstance(resource, types.TextResourceContents):
            return f"{uri}\n{resource.text}" if resource.text else uri
        return (
            f"{uri} [blob {resource.mimeType or 'application/octet-stream'} "
            f"{base64_size(resource.blob)} bytes]"
        )
    # The remaining union member is ``ResourceLink``.
    line = f"resource: {block.uri}"
    if block.name:
        line += f" ({block.name})"
    if block.description:
        line += f" — {block.description}"
    return line


def base64_size(data: str) -> int:
    """The decoded size in bytes of a base64 string, without decoding it."""
    cleaned = "".join(data.split())
    padding = cleaned.count("=", len(cleaned) - 2)
    return (len(cleaned) * 3) // 4 - padding


def _json(value: Mapping[str, Any]) -> str:
    import json

    return json.dumps(dict(value), ensure_ascii=False)
