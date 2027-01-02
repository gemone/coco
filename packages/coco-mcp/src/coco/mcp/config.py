"""The ``mcp`` config section: servers, naming and limits.

A server entry is either a stdio command (``command`` argv list, optional
``env``) or a Streamable HTTP endpoint (``url``, optional ``headers`` and
``secret``); both or neither is refused when the plugin sets up. ``enabled``
defaults to true; false keeps the entry listed without starting it.
"""

from __future__ import annotations

from typing import Annotated

import msgspec

from coco.api.config import Section
from coco.api.errors import ConfigError


class ServerConfig(Section, frozen=True):
    """One ``mcp.servers.<name>`` entry.

    ``command`` is the stdio argv list; ``url`` is a Streamable HTTP endpoint.
    Exactly one of the two must be set; setting both or neither is a
    configuration error at setup. ``env`` is passed to the stdio child process,
    ``headers`` is sent on every HTTP request, and ``secret`` names a
    credential (``ctx.secret``) sent as ``Authorization: Bearer <value>`` when
    ``headers`` has no authorization entry. ``enabled`` false keeps the entry
    listed without starting the server. ``timeout_seconds`` (greater than 0;
    default 30) bounds a single ``tools/call``.
    """

    command: list[str] | None = None
    env: dict[str, str] = msgspec.field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = msgspec.field(default_factory=dict)
    secret: str = ""
    enabled: bool = True
    timeout_seconds: Annotated[float, msgspec.Meta(gt=0)] = 30.0

    def check(self, name: str) -> None:
        """Refuse an entry carrying both transports or neither."""
        has_command = bool(self.command)
        has_url = bool(self.url)
        if has_command and has_url:
            raise ConfigError(f"mcp: server {name!r} sets both command and url")
        if not has_command and not has_url:
            raise ConfigError(f"mcp: server {name!r} sets neither command nor url")


class McpConfig(Section, frozen=True):
    """The ``mcp`` section: the external servers and how their tools appear.

    ``servers`` maps a server name to a :class:`ServerConfig`. ``prefix``
    (default true) exposes each tool as ``<server>__<tool>``; false uses the
    server's raw tool name. ``startup_timeout_seconds`` (greater than 0;
    default 20) bounds starting a server and listing its tools.
    ``max_result_chars`` (at least 0; default 20000; 0 keeps a result whole)
    caps one tool result.
    """

    servers: dict[str, ServerConfig] = msgspec.field(default_factory=dict)
    prefix: bool = True
    startup_timeout_seconds: Annotated[float, msgspec.Meta(gt=0)] = 20.0
    max_result_chars: Annotated[int, msgspec.Meta(ge=0)] = 20_000
