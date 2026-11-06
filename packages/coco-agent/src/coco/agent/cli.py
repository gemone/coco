"""The agent facade: a chat command the core CLI discovers via entry points.

The core's ``coco`` command stays mechanism-only (ls / explain / doctor / run
/ secret); this distribution contributes ``chat`` through the
``coco.commands`` entry-point group -- the core neither knows nor imports it.
"""

from functools import partial

import anyio
import typer
from coco.agent import catalogue, state
from coco.agent.capabilities import Console, Loop
from coco.agent.catalogue import CatalogueError, ModelChoice, SelectionError
from coco.agent.tui import ChatUI
from coco.api.config import AppConfig
from coco.api.errors import CapabilityNotFound, CocoError, ProviderError
from coco.api.models import Message, Session
from coco.api.provider import Model
from coco.cli import _fail
from coco.core import discovery, registry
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
    ``/model <provider>/<model>`` switches models in place -- the session, its
    transcript and the assembly carry over. The UI plugin does the rendering --
    replies and tool flow arrive off the bus; the drive below only reads,
    dispatches and reports out-of-band lines.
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


async def _run(profile: str | None) -> None:
    """Run one chat session against ``profile``.

    Config is loaded once and the session never restarts. Every installed
    ``Model`` adapter the profile does not already list joins the assembly as
    a driver-injected extra, so ``/model`` can reach any of them in place.
    ``ChatUI`` is injected the same way: ``run_session`` instantiates its
    plugins itself, and the chat front joins the plan under this caller's key
    and distribution name.
    """
    config = load()
    plugins = _provider_plugins(config, profile)
    key = f"chat:{ChatUI.__name__}"
    plugins[key] = Discovered(key=key, cls=ChatUI, dist="coco-agent")
    await run_session(config, profile=profile, extra=plugins, drive=_drive)


def _provider_plugins(config: AppConfig, profile: str | None) -> dict[str, Discovered]:
    """The installed model adapters ``profile`` does not already list.

    A provider is a wire interface selected per turn, so every installed
    adapter must be assembled before any is chosen. A provider the profile
    lists is skipped: joining the same key twice fails the plan's
    duplicate-name check.
    """
    listed = set(registry.plugin_names(profile or config.core.profile))
    return {
        key: found
        for key, found in discovery.plugins().items()
        if key not in listed and any(cap is Model for cap, _ in found.cls.provides)
    }


async def _drive(ctx: RealContext) -> None:
    """Read a line, dispatch it, run the turn; print nothing the bus renders.

    The session persists across model switches: ``/model`` resolves a new
    ``provider/model`` against the freshly reloaded configuration and the next
    turn calls that adapter with its spec. The front learns the active
    selection through ``Console.set_model``; remembering it is ``state``'s job.
    """
    console = ctx.select(Console)
    loop = ctx.select(Loop)
    caller = getattr(ctx.hook, "commands", None)
    commands = {c.name: c for batch in (caller() or ()) for c in batch} if caller else {}

    selection: str | None = state.read_selection()
    choice: ModelChoice | None = None
    if selection is not None:
        try:
            choice = catalogue.resolve(load().plugin_config, selection)
        except SelectionError:
            selection = None
            _remember(console, None)
        except CatalogueError:
            # The front reports the unreadable catalogue at setup. Keep the
            # remembered selection so /reload can pick it up after a fix.
            pass
        else:
            console.set_model(selection)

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
                    console.report("usage: /model <provider>/<model>")
                    continue
                try:
                    ctx.reload()
                    chosen = catalogue.resolve(load().plugin_config, args)
                except SelectionError as exc:
                    console.report(f"({exc})")
                    continue
                except (CocoError, CatalogueError) as exc:
                    console.report(f"({exc})")
                    continue
                selection, choice = args, chosen
                _remember(console, args)
                console.refresh_models()
                console.set_model(args)
                continue
            if name == "menu":
                console.open_menu()
                continue
            if name == "reload":
                try:
                    ctx.reload()
                    refreshed = (
                        None
                        if selection is None
                        else catalogue.resolve(load().plugin_config, selection)
                    )
                except SelectionError:
                    console.report(
                        f"model {selection!r} is no longer configured; "
                        "open /menu or run /model provider/model"
                    )
                    selection, choice = None, None
                    _remember(console, None)
                    console.refresh_models()
                    console.set_model(None)
                    continue
                except CocoError as exc:
                    console.report(f"({exc})")
                    console.refresh_models()
                    continue
                except CatalogueError as exc:
                    console.report(f"cannot read the model catalogue: {exc}")
                    console.refresh_models()
                    continue
                if refreshed is None:
                    console.report("reloaded; no model selected")
                    console.refresh_models()
                    continue
                choice = refreshed
                console.refresh_models()
                console.set_model(selection)
                console.report(f"reloaded; model {selection} is configured")
                continue
            command = commands.get(name)
            if command is not None:
                result = await command.run(ctx, args)
                if isinstance(result, str):
                    console.report(result)
                continue
            available = ", ".join(sorted({*commands, "menu", "model", "quit", "reload"}))
            console.report(f"unknown command /{name}; commands: {available}")
            continue
        if choice is None:
            if selection is None:
                console.report(
                    "no model selected — open the menu with /menu or run /model"
                    " <provider>/<model>"
                )
            else:
                console.report(
                    f"model {selection!r} cannot be resolved; fix the provider"
                    " configuration and run /reload"
                )
            continue
        try:
            adapter = ctx.select(Model, choice.type)
        except CapabilityNotFound:
            console.report(f"provider type {choice.type!r} is not installed")
            continue
        session.append(Message.human(text))
        async with anyio.create_task_group() as tg:
            tg.start_soon(_watch_cancel, console, tg.cancel_scope)
            try:
                await loop.run_turn(ctx, session, model=adapter, spec=choice.spec)
            except ProviderError as exc:
                console.report(f"({exc})")
            finally:
                tg.cancel_scope.cancel()


def _remember(console: Console, selection: str | None) -> None:
    """Persist the active selection; a file that cannot be written is a report,
    never a failed switch."""
    try:
        state.write_selection(selection)
    except (CocoError, OSError) as exc:
        console.report(f"cannot remember selection: {exc}")


async def _watch_cancel(console: Console, scope: anyio.CancelScope) -> None:
    """The per-turn watcher: the console's wake is the drive's only way to stop
    a turn mid-flight; the loop's repair pass then balances the ledger."""
    await console.wait_cancel()
    scope.cancel()
