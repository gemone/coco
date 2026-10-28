"""The agent facade: a chat entry point over the core's hosting.

The core's ``coco`` command stays mechanism-only (ls / explain / doctor / run);
this distribution owns the application surface. Importing this module attaches
``chat`` to the shared typer app -- the command ships with the distribution,
and the core CLI neither knows nor cares.
"""

import sys
from functools import partial

import anyio
import typer
from coco.agent.capabilities import Loop
from coco.api.errors import CocoError, ProviderError
from coco.api.models import Message, Session
from coco.cli import _fail, app
from coco.core.config import load
from coco.core.context import RealContext
from coco.runtime.app import run_session

PROFILE = typer.Option("agent", "--profile", "-p", help="Profile name; overrides config.")


@app.command()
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
            reply = next((m for m in reversed(session.messages) if m.role == "assistant"), None)
            typer.echo(reply.content if reply is not None else "(no reply)")

    await run_session(config, profile=profile, drive=drive)


def main() -> None:
    app()
