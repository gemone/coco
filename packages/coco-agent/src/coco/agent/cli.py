"""The agent facade: a chat command the core CLI discovers via entry points.

The core's ``coco`` command stays mechanism-only (ls / explain / doctor / run
/ secret); this distribution contributes ``chat`` through the
``coco.commands`` entry-point group -- the core neither knows nor imports it.
"""

import sys
from functools import partial

import anyio
import typer
from coco.agent.capabilities import Loop
from coco.api.errors import CocoError, ProviderError
from coco.api.models import Message, Session
from coco.cli import _fail
from coco.core.config import load
from coco.core.context import RealContext
from coco.runtime.app import run_session

PROFILE = typer.Option("agent", "--profile", "-p", help="Profile name; overrides config.")


def register(app: typer.Typer) -> None:
    """Attach ``chat`` to the core CLI (discovered via coco.commands)."""
    app.command(name="chat")(chat)


def chat(profile: str = PROFILE) -> None:
    """Read lines from stdin; each line is one turn against the selected model.

    Defaults to this distribution's own ``agent`` profile; the core's config
    default names an empty assembly and is not what a chat session means.
    ``/model <name>`` switches to one of the provider's named configurations.
    """
    try:
        anyio.run(partial(_run, profile), backend="trio")
    except CocoError as exc:
        _fail(exc)


async def _run(profile: str | None) -> None:
    config = load()

    async def drive(ctx: RealContext) -> None:
        loop = ctx.select(Loop)
        model: str | None = None  # the provider's configured default
        session = Session(id="cli")
        while True:
            line = await anyio.to_thread.run_sync(sys.stdin.readline)
            if not line:  # EOF
                break
            text = line.strip()
            if not text:
                continue
            if text == "quit":
                break
            if text.startswith("/model "):
                model = text.removeprefix("/model ").strip() or None
                typer.echo(f"model -> {model or '(provider default)'}")
                continue
            session.append(Message.human(text))
            try:
                await loop.run_turn(ctx, session, model=model)
            except ProviderError as exc:
                typer.echo(f"({exc})")
                continue
            typer.echo(session.messages[-1].content)

    await run_session(config, profile=profile, drive=drive)
