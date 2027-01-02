"""The MCP client: one live connection per configured server.

Each enabled server runs in its own task, under its own ``anyio`` cancel
scope. That task owns the transport context (``stdio_client`` or
``streamable_http_client``) and a ``ClientSession`` on top of it. A failed
start is reported once as an ``ERROR`` event (``category: "mcp"``) and the
server is marked unavailable; the other servers keep going. A server that
drops later is retried once on the next tool call.

A server's ``notifications/tools/list_changed`` sets a refresh event the
client's watcher task waits on, which re-runs ``tools/list`` against the live
session and replaces the server's tools.

Shutdown cancels the server tasks and waits for them to unwind; the
``stdio_client`` context manager closes stdin, waits briefly, then escalates
SIGTERM and SIGKILL on the child's process group, so no orphan is left behind.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import anyio
import anyio.lowlevel
import httpx
import mcp.types as types
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.session import MessageHandlerFnT
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.shared.exceptions import McpError

from coco.api.context import Context
from coco.api.models import Event, EventKind
from coco.mcp.config import McpConfig, ServerConfig

#: Server states, as ``/mcp`` names them.
DISABLED = "disabled"
STARTING = "starting"
CONNECTED = "connected"
FAILED = "failed"

#: Extra grace for awaiting a cancelled server task (the SDK's own stdio
#: termination timeout is 2s; an HTTP shutdown is near-instant).
_STOP_GRACE = 5.0

#: Read timeout on the HTTP client so a long-lived SSE stream is not dropped
#: while idle.
_SSE_READ_TIMEOUT = 300.0


def sanitize(name: str) -> str:
    """``name`` reduced to the model tool-name alphabet ``[A-Za-z0-9_-]``."""
    return "".join(
        ch if ch.isascii() and (ch.isalnum() or ch in "_-") else "_" for ch in name
    )


def describe(exc: BaseException) -> str:
    """A one-line description of a failure, flattening exception groups."""
    if isinstance(exc, ExceptionGroup):
        parts = [describe(inner) for inner in exc.exceptions]
        return "; ".join(part for part in parts if part) or "unknown error"
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


@dataclass
class Server:
    """One configured server and its live state."""

    name: str
    config: ServerConfig
    state: str = DISABLED
    tools: list[types.Tool] = field(default_factory=list)
    error: str = ""
    session: ClientSession | None = None
    #: Set once a start attempt settled (connected or failed).
    ready: anyio.Event = field(default_factory=anyio.Event)
    #: Set by the message handler on ``notifications/tools/list_changed``.
    refresh: anyio.Event = field(default_factory=anyio.Event)
    #: Set when the server's connection task has ended.
    done: anyio.Event = field(default_factory=anyio.Event)
    #: Set when the server should be (re)started inside the run group: the
    #: launcher task watches it.
    want: bool = False
    #: The cancel scope of the live connection task, when one is running.
    scope: anyio.CancelScope | None = None


@dataclass
class DiscoveredTool:
    """One server tool under its exposed name."""

    name: str
    server: Server
    tool: types.Tool


class McpClient:
    """Starts, tracks, reloads and shuts down every configured MCP server."""

    def __init__(self, cfg: McpConfig, ctx: Context) -> None:
        self._cfg = cfg
        self._ctx = ctx
        self._servers: dict[str, Server] = {
            name: Server(name=name, config=server)
            for name, server in cfg.servers.items()
        }
        #: Every live server task's cancel scope, so reload, reconnect and
        #: shutdown cancel exactly the tasks this client started.
        self._scopes: list[anyio.CancelScope] = []
        #: The long-lived launcher task's group, set once ``start`` runs inside
        #: it; server tasks are started in it (reload and reconnect included).
        self._tg: anyio.abc.TaskGroup | None = None
        self._closed = False
        #: Name/collision reports already emitted, so each is reported once.
        self._reported: set[str] = set()

    @property
    def servers(self) -> dict[str, Server]:
        """Configured servers by name, in configured order."""
        return self._servers

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Launch the run group and mark every enabled server for startup.

        ``ctx.task`` is setup-only, so one long-lived launcher task owns the
        task group every server connection task lives in; reload and reconnect
        ask it to start fresh tasks in the same group.
        """
        for server in self._servers.values():
            if server.config.enabled:
                server.want = True
            else:
                server.state = DISABLED
        self._ctx.task(self._run_group())

    async def _run_group(self) -> None:
        """Own the task group server connections run in; exits when cancelled."""
        async with anyio.create_task_group() as tg:
            self._tg = tg
            for server in self._servers.values():
                if server.want:
                    self._launch_in(tg, server)
            await anyio.sleep_forever()

    def _launch(self, server: Server) -> None:
        """Start one server's connection task in the run group."""
        tg = self._tg
        if tg is None:
            raise RuntimeError("mcp: server task group is not running")
        self._launch_in(tg, server)

    def _launch_in(self, tg: anyio.abc.TaskGroup, server: Server) -> None:
        """Start one server's connection task under its own cancel scope."""
        scope = anyio.CancelScope()
        self._scopes.append(scope)
        server.scope = scope
        server.ready = anyio.Event()
        server.refresh = anyio.Event()
        server.done = anyio.Event()
        server.error = ""
        server.tools = []
        server.session = None
        server.state = STARTING

        async def run() -> None:
            with scope:
                try:
                    await self._serve(server)
                except TimeoutError:
                    self._fail(server, "startup timed out")
                except Exception as exc:
                    self._fail(server, describe(exc))
                finally:
                    server.session = None
                    server.tools = []
                    server.scope = None
                    server.done.set()
                    server.ready.set()

        tg.start_soon(run)

    async def _serve(self, server: Server) -> None:
        """Connect, initialize, list tools, then keep serving refreshes."""
        async with (
            anyio.create_task_group() as tg,
            _transport(server, self._ctx) as (read_stream, write_stream),
            ClientSession(
                read_stream,
                write_stream,
                message_handler=_message_handler(server),
            ) as session,
        ):
            server.session = session
            with anyio.fail_after(self._cfg.startup_timeout_seconds):
                await session.initialize()
                tools = await self._list_tools(session)
            server.tools = tools
            if server.state == STARTING:
                server.state = CONNECTED
                server.error = ""
                server.ready.set()
            tg.start_soon(self._watch, server, session)
            await anyio.sleep_forever()

    async def _watch(self, server: Server, session: ClientSession) -> None:
        """Re-list tools whenever the server announces a list change."""
        while True:
            await server.refresh.wait()
            server.refresh = anyio.Event()
            try:
                tools = await self._list_tools(session)
            except Exception as exc:
                self._fail(server, f"refresh failed: {describe(exc)}")
                return
            if server.state == CONNECTED:
                server.tools = tools

    async def _list_tools(self, session: ClientSession) -> list[types.Tool]:
        """Every tool the server lists, following pagination cursors."""
        tools: list[types.Tool] = []
        cursor: str | None = None
        while True:
            result = await session.list_tools(cursor=cursor)
            tools.extend(result.tools)
            if not result.nextCursor:
                return tools
            cursor = result.nextCursor

    def _fail(self, server: Server, reason: str) -> None:
        """Mark ``server`` unavailable and report the reason once per reason."""
        report = server.state != FAILED or server.error != reason
        server.state = FAILED
        server.error = reason
        server.session = None
        server.tools = []
        server.ready.set()
        if report:
            self._ctx.try_emit(
                Event(
                    kind=EventKind.ERROR,
                    detail={
                        "category": "mcp",
                        "text": f"mcp server {server.name!r} unavailable: {reason}",
                    },
                )
            )

    async def wait_ready(self, timeout: float | None = None) -> None:
        """Wait until every enabled server connected or failed, up to a bound."""
        budget = self._cfg.startup_timeout_seconds if timeout is None else timeout
        with anyio.move_on_after(budget + 1.0):
            for server in list(self._servers.values()):
                if server.state != DISABLED:
                    await server.ready.wait()

    async def reload(self) -> None:
        """Cancel every server task and start the enabled servers again."""
        await self._stop_all()
        for server in self._servers.values():
            if server.config.enabled:
                server.want = True
        for server in self._servers.values():
            if server.want:
                self._launch(server)

    async def shutdown(self) -> None:
        """Stop every server, closing sessions, transports and child processes."""
        if self._closed:
            return
        self._closed = True
        await self._stop_all()

    async def _stop_all(self) -> None:
        """Cancel every server task and wait for its cleanup to finish."""
        scopes, self._scopes = self._scopes, []
        for scope in scopes:
            scope.cancel()
        with anyio.move_on_after(self._cfg.startup_timeout_seconds + _STOP_GRACE):
            for server in self._servers.values():
                if server.scope is not None and not server.done.is_set():
                    await server.done.wait()
        for server in self._servers.values():
            server.session = None
            server.tools = []
            server.scope = None
            server.state = DISABLED

    def _cancel_server(self, server: Server) -> None:
        """Cancel one server's live connection task, if any, and wait for it."""
        scope = server.scope
        if scope is not None:
            scope.cancel()
            if scope in self._scopes:
                self._scopes.remove(scope)

    # -- calls -------------------------------------------------------------

    async def call(
        self, server: Server, tool_name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """Call ``tool_name`` on ``server`` within its configured timeout.

        When the connection dropped, the server is retried once: its old task
        is cancelled, a fresh connection is started, and the call is attempted
        again. Raises ``ValueError`` naming the server when the call cannot be
        made or the server refuses it.
        """
        if self._closed:
            raise ValueError(f"mcp {server.name}: client is shut down")
        if server.state == FAILED:
            await self._reconnect(server)
        if not _connected(server):
            raise ValueError(
                f"mcp {server.name}: server is not connected"
                + (f" ({server.error})" if server.error else "")
            )
        try:
            return await self._call_once(server, tool_name, arguments)
        except _Dropped as first:
            self._fail(server, describe(first.cause))
            await self._reconnect(server)
            if not _connected(server):
                raise ValueError(
                    f"mcp {server.name}: {describe(first.cause)}; reconnect failed"
                    + (f": {server.error}" if server.error else "")
                ) from first.cause
            try:
                return await self._call_once(server, tool_name, arguments)
            except _Dropped as retry:
                self._fail(server, describe(retry.cause))
                raise ValueError(
                    f"mcp {server.name}: {describe(retry.cause)}"
                ) from retry.cause

    async def _reconnect(self, server: Server) -> None:
        """Stop the old task and start a fresh connection for ``server``."""
        self._cancel_server(server)
        with anyio.move_on_after(self._cfg.startup_timeout_seconds + _STOP_GRACE):
            if server.scope is not None and not server.done.is_set():
                await server.done.wait()
        if self._closed or self._tg is None:
            return
        self._launch(server)
        with anyio.move_on_after(self._cfg.startup_timeout_seconds + 1.0):
            await server.ready.wait()

    async def _call_once(
        self, server: Server, tool_name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        session = server.session
        assert session is not None
        try:
            with anyio.fail_after(server.config.timeout_seconds):
                return await session.call_tool(
                    tool_name,
                    arguments,
                    read_timeout_seconds=timedelta(
                        seconds=server.config.timeout_seconds
                    ),
                )
        except TimeoutError as exc:
            raise ValueError(
                f"mcp {server.name}: call to {tool_name!r} timed out after "
                f"{server.config.timeout_seconds:g}s"
            ) from exc
        except McpError as exc:
            if _is_connection_closed(exc):
                raise _Dropped(exc) from exc
            raise ValueError(f"mcp {server.name}: {exc}") from exc
        except Exception as exc:
            if _is_transport_error(exc):
                raise _Dropped(exc) from exc
            raise ValueError(f"mcp {server.name}: {describe(exc)}") from exc

    # -- discovery ---------------------------------------------------------

    def tools(self, prefix: bool) -> list[DiscoveredTool]:
        """Every tool of every connected server under its exposed name.

        Names follow the configured server order, then the server's listing
        order. A sanitized name colliding with an earlier one is reported once
        and the later tool skipped.
        """
        exposed: list[DiscoveredTool] = []
        owner: dict[str, str] = {}
        for server in self._servers.values():
            if server.state != CONNECTED:
                continue
            for tool in list(server.tools):
                raw = f"{server.name}__{tool.name}" if prefix else tool.name
                name = sanitize(raw)
                if not name:
                    self._report(
                        f"mcp: tool {raw!r} on server {server.name!r} has no usable name"
                    )
                    continue
                if name in owner:
                    self._report(
                        f"mcp: tool name collision {name!r}: "
                        f"{server.name}/{tool.name} skipped, kept for {owner[name]}"
                    )
                    continue
                owner[name] = server.name
                exposed.append(DiscoveredTool(name=name, server=server, tool=tool))
        return exposed

    def _report(self, message: str) -> None:
        """Report a name/collision problem once, not on every round."""
        if message in self._reported:
            return
        self._reported.add(message)
        self._ctx.try_emit(
            Event(kind=EventKind.ERROR, detail={"category": "mcp", "text": message})
        )


def _connected(server: Server) -> bool:
    """Whether ``server`` has a live connected session."""
    return server.state == CONNECTED and server.session is not None


class _Dropped(Exception):
    """Internal: the connection died under a call, so it can be retried."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


def _is_connection_closed(exc: McpError) -> bool:
    """Whether an ``McpError`` is the session reporting its transport closed."""
    error = getattr(exc, "error", None)
    return getattr(error, "code", None) == types.CONNECTION_CLOSED


def _is_transport_error(exc: BaseException) -> bool:
    """Whether ``exc`` means the transport died (not a server refusal)."""
    if isinstance(exc, ExceptionGroup):
        return any(_is_transport_error(inner) for inner in exc.exceptions)
    return isinstance(
        exc,
        (
            httpx.HTTPError,
            OSError,
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
        ),
    )


def _message_handler(server: Server) -> MessageHandlerFnT:
    """Trigger ``server.refresh`` when the server announces changed tools."""

    async def handle(message: Any) -> None:
        root = getattr(message, "root", None)
        if isinstance(root, types.ToolListChangedNotification):
            server.refresh.set()
        await anyio.lowlevel.checkpoint()

    return handle


@asynccontextmanager
async def _transport(server: Server, ctx: Context) -> AsyncGenerator[tuple[Any, Any]]:
    """The transport streams of one server: stdio child or Streamable HTTP."""
    config = server.config
    if config.command:
        params = StdioServerParameters(
            command=config.command[0],
            args=list(config.command[1:]),
            env=dict(config.env) if config.env else None,
        )
        async with stdio_client(params) as (read, write):
            yield read, write
        return
    url = config.url
    assert url is not None
    headers = dict(config.headers)
    if config.secret and not any(key.lower() == "authorization" for key in headers):
        secret = ctx.secret(config.secret)
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
    http_client = create_mcp_http_client(
        headers=headers or None,
        timeout=httpx.Timeout(
            config.timeout_seconds, read=max(config.timeout_seconds, _SSE_READ_TIMEOUT)
        ),
    )
    async with (
        http_client,
        streamable_http_client(url, http_client=http_client) as (read, write, _),
    ):
        yield read, write
