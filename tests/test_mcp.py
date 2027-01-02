"""The MCP client plugin: a stdio fake server, discovery, calls and cleanup.

The fake server is ``tests/fixtures/fake_mcp_server.py``, built on the SDK's
low-level server so the wire protocol is real. Every test starts from a clean
``mcp`` section; the stdio child can write its pid to a temp file so a test
proves shutdown terminated it.
"""

from __future__ import annotations

import inspect
import os
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
import mcp.types as types
import pytest
from mcp.server.lowlevel import Server as LowLevelServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from coco.api.config import AppConfig
from coco.api.errors import PluginSetupError
from coco.api.models import Event, EventKind, Session
from coco.api.provider import ModelSpec
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.mcp import Mcp
import coco.mcp.client as mcp_client

from conftest import assembly, discovered, plan_from

pytestmark = pytest.mark.anyio

SESSION = Session(id="session")
SPEC = ModelSpec(id="scripted")

FAKE_SERVER = Path(__file__).resolve().parent / "fixtures" / "fake_mcp_server.py"


def fake_server(**extra: object) -> dict[str, object]:
    """The stdio server section for the fake server."""
    entry: dict[str, object] = {
        "command": [sys.executable, str(FAKE_SERVER)],
        "enabled": True,
    }
    entry.update(extra)
    return entry


@asynccontextmanager
async def running(
    servers: dict[str, object], **section: object
) -> AsyncGenerator[tuple[RealContext, list[Event], EventBus]]:
    """The real plugin set up over one ``mcp`` section, with its events collected."""
    app = AppConfig(plugin_config={"mcp": {"servers": servers, **section}})
    plan = plan_from(discovered(mcp=Mcp), config=app)
    bus = EventBus()
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    async with assembly(plan, config=app, bus=bus) as (ctx, asm):
        bus.subscribe(collect, name="collector")
        await asm.setup_all()
        yield ctx, events, bus


async def until(
    predicate: Callable[[], Any | Awaitable[Any]], timeout: float = 10.0
) -> Any:
    """Poll ``predicate`` until it is truthy or ``timeout`` expires."""
    with anyio.fail_after(timeout):
        while True:
            value = predicate()
            if inspect.isawaitable(value):
                value = await value
            if value:
                return value
            await anyio.sleep(0.02)


def tools_of(ctx: RealContext) -> dict[str, Any]:
    """The contributed tools by name, re-read as the loop does each round."""
    return {
        tool.name: tool
        for batch in ctx.hook.tools(session=SESSION, spec=SPEC)
        for tool in batch
    }


async def mcp_command(ctx: RealContext, arguments: str) -> str | None:
    """Run the plugin's ``/mcp`` command."""
    commands = {c.name: c for batch in ctx.hook.commands() for c in batch}
    return await commands["mcp"].run(ctx, arguments)


POSIX_ONLY = pytest.mark.posix_only


def alive(pid: int) -> bool:
    """Whether a process with ``pid`` is still running (a zombie is not).

    Signal 0 probes existence on POSIX; on Linux a zombie still answers it, so
    ``/proc`` is consulted there to treat an unreaped exit as dead.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().split()[2] != "Z"
        except OSError:
            return False
    return True


async def test_stdio_tools_are_listed_prefixed_with_schema_and_read_only():
    """Tools appear as ``fs__<name>``, the server's description and schema
    verbatim, and read_only from the server's readOnlyHint -- absent means
    not read-only."""
    async with running({"fs": fake_server()}) as (ctx, _events, _bus):
        tools = await until(lambda: _all_tools(ctx))
        assert set(tools) == {"fs__echo", "fs__fail", "fs__image"}
        echo = tools["fs__echo"]
        assert echo.description == "Echo the given text back."
        assert echo.parameters == {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }
        assert echo.read_only is True
        assert tools["fs__fail"].read_only is False


def _all_tools(ctx: RealContext) -> dict[str, Any] | None:
    tools = tools_of(ctx)
    return tools if len(tools) == 3 else None


@POSIX_ONLY
async def test_a_text_call_returns_the_text_and_gaps_are_handled(tmp_path: Path):
    """A text call returns the joined text; an isError result raises so the
    loop records a tool error; an image block becomes a placeholder naming the
    MIME type and byte size (never forwarded yet); shutdown kills the child."""
    pid_file = tmp_path / "pid"
    async with running(
        {"fs": fake_server(env={"MCP_FAKE_PID_FILE": str(pid_file)})}
    ) as (ctx, _events, _bus):
        tools = await until(lambda: _all_tools(ctx))
        child = int(pid_file.read_text(encoding="utf-8"))
        assert await tools["fs__echo"].run({"text": "hello"}) == "hello"
        with pytest.raises(ValueError, match="the tool refused"):
            await tools["fs__fail"].run({})
        image = await tools["fs__image"].run({})
        assert "see image" in image
        assert "image/png" in image
        assert "4 bytes" in image
        assert "#47" in image
        assert alive(child), "the stdio child runs during the session"
    await until(lambda: not alive(child))


async def test_a_failed_server_is_reported_once_and_other_servers_work():
    """A server that cannot start reports one ERROR with category ``mcp`` and
    contributes nothing; a healthy server beside it still lists and answers."""
    async with running(
        {
            "bad": {"command": ["/nonexistent/mcp-server-binary"], "enabled": True},
            "fs": fake_server(),
        }
    ) as (ctx, events, bus):
        tools = await until(lambda: _all_tools(ctx))
        await bus.drain()
        errors = [e for e in events if e.kind == EventKind.ERROR]
        assert len(errors) == 1
        assert (errors[0].detail or {}).get("category") == "mcp"
        assert "bad" in str((errors[0].detail or {}).get("text", ""))
        assert set(tools) == {"fs__echo", "fs__fail", "fs__image"}
        assert await tools["fs__echo"].run({"text": "ok"}) == "ok"
        # Re-reading the toolset another round reports nothing new.
        await anyio.sleep(0.1)
        await bus.drain()
        assert len([e for e in events if e.kind == EventKind.ERROR]) == 1


async def test_enabled_false_starts_nothing():
    """``enabled: false`` keeps the entry listed without starting it, and
    ``/mcp`` shows it disabled beside a connected server."""
    async with running(
        {
            "off": {"command": ["/nonexistent/never-started"], "enabled": False},
            "fs": fake_server(),
        }
    ) as (ctx, _events, _bus):
        await until(lambda: _all_tools(ctx))
        line = await mcp_command(ctx, "")
        assert "off: disabled" in (line or "")
        assert "fs: 3 tools (connected)" in (line or "")


def leaves(exc: BaseException) -> list[BaseException]:
    """Every leaf exception, flattening nested exception groups."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for inner in exc.exceptions for leaf in leaves(inner)]
    return [exc]


async def test_both_or_neither_transport_is_a_config_error():
    """A server entry with both command and url, or neither, fails at setup
    with a ConfigError naming the server."""
    with pytest.raises(BaseExceptionGroup) as raised:
        async with running({"both": {"command": ["x"], "url": "http://x"}}):
            pass
    assert any(
        isinstance(exc, PluginSetupError) and "both command and url" in str(exc)
        for exc in leaves(raised.value)
    )
    with pytest.raises(BaseExceptionGroup) as raised2:
        async with running({"neither": {"enabled": True}}):
            pass
    assert any(
        isinstance(exc, PluginSetupError) and "neither command nor url" in str(exc)
        for exc in leaves(raised2.value)
    )


async def test_collision_keeps_first_and_reports_later_once():
    """With prefixing off, two servers exposing the same raw tool names keep
    the first server's tools and report each collision once; re-reading the
    toolset in a later round repeats nothing."""
    async with running(
        {"one": fake_server(), "two": fake_server()}, prefix=False
    ) as (ctx, events, bus):
        await until(lambda: _both_connected(ctx))

        def collisions() -> list[str]:
            """Every collision report seen so far, re-read as the loop does."""
            tools_of(ctx)
            return [
                str((e.detail or {}).get("text", ""))
                for e in events
                if e.kind == EventKind.ERROR
                and "collision" in str((e.detail or {}).get("text", ""))
            ]

        # An empty collision list is falsy, so poll until the reports appear.
        await until(lambda: len(collisions()) == 3)
        await bus.drain()
        reports = collisions()
        assert len(reports) == 3
        assert len(set(reports)) == 3
        assert all("two/" in text and "kept for one" in text for text in reports)
        tools = tools_of(ctx)
        assert set(tools) == {"echo", "fail", "image"}
        assert await tools["echo"].run({"text": "once"}) == "once"
        # Later rounds re-read the toolset but repeat no report.
        await until(lambda: len(collisions()) == 3)
        await bus.drain()
        assert len(collisions()) == 3


def _raw_tools(ctx: RealContext) -> dict[str, Any] | None:
    tools = tools_of(ctx)
    return tools if "echo" in tools else None


async def test_streamable_http_server_tools_are_listed_and_callable(monkeypatch):
    """A Streamable HTTP server configured by ``url`` connects, lists its
    tools and answers a call; the in-process ASGI app stands in for a socket.

    No stateful session is kept open across requests: the SDK's session
    manager is run stateless, so the HTTP test leaves nothing to close.
    """
    server = LowLevelServer("http-fake")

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
            )
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=str(arguments.get("text", "")))]
        )

    manager = StreamableHTTPSessionManager(app=server, stateless=True)

    async def asgi(scope, receive, send):
        await manager.handle_request(scope, receive, send)

    factory = mcp_client.create_mcp_http_client

    def client_with_asgi(*args, **kwargs):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=asgi),
            base_url="http://test",
            headers=kwargs.get("headers"),
        )

    monkeypatch.setattr(mcp_client, "create_mcp_http_client", client_with_asgi)

    async with manager.run(), running(
        {"remote": {"url": "http://test/mcp", "enabled": True}}
    ) as (ctx, _events, _bus):
        tools = await until(lambda: _remote_tools(ctx))
        assert set(tools) == {"remote__echo"}
        assert tools["remote__echo"].read_only is False
        assert await tools["remote__echo"].run({"text": "over http"}) == "over http"


def _remote_tools(ctx: RealContext) -> dict[str, Any] | None:
    tools = tools_of(ctx)
    return tools if "remote__echo" in tools else None


async def _both_connected(ctx: RealContext) -> bool:
    """Whether ``/mcp`` shows both collision servers connected."""
    line = await mcp_command(ctx, "") or ""
    return line.count("(connected)") == 2


@POSIX_ONLY
async def test_mcp_reload_restarts_servers_and_replaces_the_child(tmp_path: Path):
    """``/mcp reload`` cancels the running server tasks, starts fresh ones and
    leaves the previous stdio child gone."""
    pid_file = tmp_path / "pid"
    async with running(
        {"fs": fake_server(env={"MCP_FAKE_PID_FILE": str(pid_file)})}
    ) as (ctx, _events, _bus):
        await until(lambda: _all_tools(ctx))
        first = int(pid_file.read_text(encoding="utf-8"))
        reply = await mcp_command(ctx, "reload")
        assert reply == "mcp reloaded"
        await until(lambda: _all_tools(ctx))

        def new_pid() -> int | None:
            value = pid_file.read_text(encoding="utf-8").strip()
            return int(value) if value.isdigit() and int(value) != first else None

        second = await until(new_pid)
        assert second != first
        await until(lambda: not alive(first))
        assert await tools_of(ctx)["fs__echo"].run({"text": "again"}) == "again"


@POSIX_ONLY
async def test_a_call_after_the_server_drops_reconnects_once(tmp_path: Path):
    """Killing the stdio child leaves the connection dead; the next call
    reconnects once and succeeds, through a fresh child process."""
    pid_file = tmp_path / "pid"
    async with running(
        {"fs": fake_server(env={"MCP_FAKE_PID_FILE": str(pid_file)})}
    ) as (ctx, _events, _bus):
        tools = await until(lambda: _all_tools(ctx))
        old = tools["fs__echo"]
        first = int(pid_file.read_text(encoding="utf-8"))
        os.kill(first, 9)
        assert await old.run({"text": "survived"}) == "survived"

        def new_pid() -> int | None:
            value = pid_file.read_text(encoding="utf-8").strip()
            return int(value) if value.isdigit() and int(value) != first else None

        assert await until(new_pid) != first
        assert await tools_of(ctx)["fs__echo"].run({"text": "next"}) == "next"
