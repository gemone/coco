"""The agent facade: a chat command the core CLI discovers via entry points.

The core's ``coco`` command stays mechanism-only (ls / explain / doctor / run
/ secret); this distribution contributes ``chat`` through the
``coco.commands`` entry-point group -- the core neither knows nor imports it.
"""

from functools import partial
from typing import cast

import anyio
import typer
from coco.agent.capabilities import Console, Loop
from coco.agent.tui import ChatUI
from coco.api.errors import CocoError, ProviderError
from coco.api.models import Message, Session
from coco.cli import _fail
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.discovery import Discovered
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
    The UI plugin does the rendering -- replies and tool flow arrive off the
    bus; the drive below only reads, dispatches and reports out-of-band lines.
    """
    try:
        anyio.run(partial(_run, profile), backend="trio")
    except CocoError as exc:
        _fail(exc)
    except BaseExceptionGroup as group:
        # The nursery wraps Ctrl-C; a pure KeyboardInterrupt group is the user
        # leaving, so exit 130 like a shell does, silently -- no traceback.
        interrupted, rest = group.split(KeyboardInterrupt)
        if interrupted is not None and rest is None:
            raise SystemExit(130) from None
        raise


async def _run(profile: str | None, model: str | None = None) -> None:
    """Run chat sessions back to back, restarting into the profile and model
    config the front asked for.

    The loop is the provider switch: one session per provider, and because
    ``run_session`` tears down cleanly, the next iteration re-solves with
    fresh config -- the front wrote a model entry or picked a provider and
    closed its bridge to ask for exactly this. The restart carries the model
    config too, so the add-model form's save comes back with that config
    selected. ``None`` (ctrl+d, /quit, EOF) ends it. ``ChatUI`` is captured
    through the drive because ``run_session`` instantiates its plugins
    itself; the chat front joins the plan under this caller's key and
    distribution name.
    """
    current = profile
    current_model = model
    front: list[ChatUI] = []  # one entry: the session's UI plugin, set by the drive
    key = f"chat:{ChatUI.__name__}"
    plugins = {key: Discovered(key=key, cls=ChatUI, dist="coco-agent")}
    while True:
        config = load()
        front.clear()
        await run_session(
            config,
            profile=current,
            extra=plugins,
            drive=partial(_drive, front, current_model),
        )
        ui = front[0] if front else None
        nxt_profile = ui.restart_profile if ui is not None else None
        nxt_model = ui.restart_model if ui is not None else None
        if nxt_profile is None:
            return
        current, current_model = nxt_profile, nxt_model


async def _drive(front: list[ChatUI], initial_model: str | None, ctx: RealContext) -> None:
    """Read a line, dispatch it, run the turn; print nothing the bus renders.

    ``front`` collects the session's UI plugin so the restart loop above can
    read the front's restart request once the session has unwound.
    ``initial_model`` is the config a restart selected, if any; the drive
    starts with no selection otherwise and runs no turn until ``/model``
    names one.
    """
    front.append(cast(ChatUI, ctx.select(Console)))
    loop = ctx.select(Loop)
    console = ctx.select(Console)
    caller = getattr(ctx.hook, "commands", None)
    commands = {c.name: c for batch in (caller() or ()) for c in batch} if caller else {}
    model = initial_model
    session = Session(id="cli")
    while True:
        line = await console.receive()
        if line is None:  # EOF
            break
        text = line.strip()
        if not text:
            continue
        if text == "quit":
            break
        if text.startswith("/"):
            name, _, args = text[1:].partition(" ")
            name, args = name.strip(), args.strip()
            if name == "quit":
                break
            if name == "model":
                if not args:
                    console.report("usage: /model <name> — the menu lists the configured names")
                    continue
                model = args
                console.set_model(model)
                continue
            if name == "menu":
                console.open_menu()
                continue
            command = commands.get(name)
            if command is not None:
                result = await command.run(ctx, args)
                if isinstance(result, str):
                    console.report(result)
                continue
            available = ", ".join(sorted({*commands, "menu", "model", "quit"}))
            console.report(f"unknown command /{name}; commands: {available}")
            continue
        if model is None:
            console.report(
                "no model selected — open the menu with /menu or run /model <name>"
            )
            continue
        session.append(Message.human(text))
        async with anyio.create_task_group() as tg:
            tg.start_soon(_watch_cancel, console, tg.cancel_scope)
            try:
                await loop.run_turn(ctx, session, model=model)
            except ProviderError as exc:
                console.report(f"({exc})")
            finally:
                tg.cancel_scope.cancel()


async def _watch_cancel(console: Console, scope: anyio.CancelScope) -> None:
    """The per-turn watcher: the console's wake is the drive's only way to stop
    a turn mid-flight; the loop's repair pass then balances the ledger."""
    await console.wait_cancel()
    scope.cancel()
