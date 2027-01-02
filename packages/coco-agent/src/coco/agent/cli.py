"""The agent facade: the ``agent`` and ``chat`` entries the core CLI discovers.

The core's ``coco`` command stays mechanism-only (ls / explain / doctor / run
/ secret); this distribution registers both entries through one
``coco.commands`` entry point -- the core neither knows nor imports it.
``agent`` opens the terminal front; ``chat`` runs the print front.
"""

import contextlib
import inspect
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, Protocol, cast

import anyio
import msgspec
import typer
from coco.agent import attachments, catalogue, state
from coco.agent.capabilities import DriverChannel, Loop, ResourceFront
from coco.agent.catalogue import CatalogueError, ModelChoice, SelectionError
from coco.agent.chatui import NEEDS_TERMINAL, AgentUI, ChatUI, ExecFront, LineUI, session_list
from coco.agent.front import FrontHost
from coco.api import ReviewGuard, Sessions
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.errors import (
    AUTH,
    BILLING,
    RATE_LIMITED,
    CapabilityNotFound,
    CocoError,
    ProviderError,
)
from coco.api.hooks import TRIGGER_MANUAL
from coco.api.models import Message, Session, estimate_prompt_tokens
from coco.api.provider import Model
from coco.cli import QUOTA_EXIT, _fail
from coco.core import discovery, registry
from coco.core.config import load, plugin_tables
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.paths import config_file
from coco.core.yaml import read_yaml, write_yaml
from coco.runtime.app import run_session

PROFILE = typer.Option("agent", "--profile", "-p", help="Profile name; overrides config.")

#: ``--new``: a fresh session, even when saved sessions exist.
NEW = typer.Option(False, "--new", help="Start a new session instead of resuming the latest.")

#: ``--resume <prefix>``: one saved session by id prefix.
RESUME = typer.Option(None, "--resume", help="Resume a saved session by id prefix.")

#: ``--model <provider>/<model>``: the run's selection, not remembered.
MODEL = typer.Option(None, "--model", help="provider/model for this run only; not remembered.")

#: ``--theme <name>``: the terminal theme for this run only, not remembered.
THEME = typer.Option(
    None,
    "--theme",
    help="terminal theme (dark, light, system, or a custom theme name) for this run only; not remembered.",
)

#: ``--ephemeral``: a conversation that reads and writes no session.
EPHEMERAL = typer.Option(
    False, "--ephemeral", help="Keep the conversation in memory: resume nothing, persist nothing."
)

#: ``--final-only``: stdout carries only the authoritative per-turn reply.
FINAL_ONLY = typer.Option(
    False,
    "--final-only",
    help="stdout carries only the authoritative per-turn reply; status and tools stay on stderr.",
)

#: ``--json``: ``coco exec`` emits NDJSON event envelopes on stdout.
JSON_OUT = typer.Option(
    False,
    "--json",
    help="emit one JSON event envelope per line on stdout (required by `coco exec`).",
)

#: ``--max-events``: cap the emitted event envelopes; the final result line is not counted.
MAX_EVENTS = typer.Option(
    None,
    "--max-events",
    min=1,
    help="stop emitting event envelopes after N lines; the final exec.result still follows.",
)


def register(app: typer.Typer) -> None:
    """Attach ``agent``, ``chat`` and ``exec`` to the core CLI (discovered via coco.commands)."""
    app.command(name="agent")(agent)
    app.command(name="chat")(chat)
    app.command(name="exec")(exec_command)


def agent(
    profile: str = PROFILE,
    new: bool = NEW,
    resume: str | None = RESUME,
    model: str | None = MODEL,
    theme: str | None = THEME,
) -> None:
    """Open the interactive terminal front; it requires a tty.

    Every installed model adapter joins the assembly, so ``/model`` can switch
    in place. ``--model <provider>/<model>`` or the ``COCO_MODEL`` environment
    variable picks the model for this run only; ``--model`` wins. A fresh
    session starts by default; ``--resume <prefix>`` picks a stored one,
    ``--new`` is the same fresh start stated explicitly, and ``/sessions``
    lists or switches. ``--theme <name>`` picks the terminal theme for this run
    only; without it the remembered theme (default ``system``) applies, and
    ``/theme <name>`` switches and remembers. Off a tty this entry fails and
    points at ``coco chat``.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        # Checked before assembly so the refusal is the CLI's own message, not
        # a plugin-setup wrapper.
        _fail(CocoError(NEEDS_TERMINAL))
    if theme is not None:
        problem = _theme_problem(theme)
        if problem is not None:
            _fail(CocoError(problem))
    _launch(
        profile, new=new, resume=resume, model=model, theme=theme, resume_latest=False, ui=AgentUI
    )


def _theme_problem(name: str) -> str | None:
    """Why a ``--theme`` name cannot be used, or ``None`` when it resolves."""
    from coco.agent.tui_theme import (
        ThemeError,
        available_names,
        load_custom_themes,
        resolve_theme,
    )

    custom, _problems = load_custom_themes()
    if name not in available_names(custom):
        return f"unknown theme {name!r}; available: {', '.join(available_names(custom))}"
    try:
        resolve_theme(name, custom=custom)
    except ThemeError as exc:
        return str(exc)
    return None


def chat(
    profile: str = PROFILE,
    new: bool = NEW,
    resume: str | None = RESUME,
    model: str | None = MODEL,
    ephemeral: bool = EPHEMERAL,
    final_only: bool = FINAL_ONLY,
) -> None:
    """Read lines from stdin and print each turn's reply on stdout; never the TUI.

    One stdin line is one turn. Only the assistant's reply text goes to stdout;
    model notices, session reports, tool lines and errors go to stderr, so
    ``coco chat > out`` is pipe-clean. By default the conversation continues:
    the latest stored session resumes, every turn lands, and ``--new`` /
    ``--resume <prefix>`` choose another. ``--ephemeral`` keeps the conversation
    in memory and touches no session file; it cannot be combined with
    ``--resume``. ``--model <provider>/<model>`` selects the model for this run
    only and leaves the remembered selection alone. The ``COCO_MODEL``
    environment variable does the same when the flag is absent, so parallel
    runs can pick different models. ``--final-only`` holds stdout to the
    authoritative per-turn reply -- machine consumption; stderr keeps status,
    reasoning and tools.
    """
    if ephemeral and resume is not None:
        _fail(CocoError("--ephemeral cannot be combined with --resume"))
    _launch(
        profile,
        new=new,
        resume=resume,
        model=model,
        ephemeral=ephemeral,
        final_only=final_only,
        ui=LineUI,
    )


def exec_command(
    prompt: str | None = typer.Argument(
        None, help="One-shot prompt; when omitted, the whole stdin is read as one prompt."
    ),
    json_output: bool = JSON_OUT,
    profile: str = PROFILE,
    new: bool = NEW,
    resume: str | None = RESUME,
    model: str | None = MODEL,
    ephemeral: bool = EPHEMERAL,
    max_events: int | None = MAX_EVENTS,
    final_only: bool = FINAL_ONLY,
) -> None:
    """Run one prompt as one turn and exit, emitting NDJSON events on stdout.

    One prompt -> one turn -> exit; there is no chat loop and no slash command
    dispatch. The prompt is the positional argument, or the whole of stdin when
    the argument is omitted (read once, not line by line). ``--json`` is
    required: every stdout line is one JSON object -- an event envelope
    ``{"v": 1, "seq", "ts", "type", "kind", "data"}`` or a startup
    ``exec.notice`` -- and the last line is ``exec.result``. Diagnostics go to
    stderr. Exit codes: 0 completed, 2 setup/configuration failure, 75
    quota/rate limit, 1 other provider failure, 130 interrupt.
    """
    if not json_output:
        _fail(CocoError("exec requires --json (the NDJSON event stream)"))
    if ephemeral and resume is not None:
        _fail(CocoError("--ephemeral cannot be combined with --resume"))
    if prompt is None:
        prompt = sys.stdin.read()
    _launch(
        profile,
        new=new,
        resume=resume,
        model=model,
        ephemeral=ephemeral,
        final_only=final_only,
        prompt=prompt,
        max_events=max_events,
        ui=ExecFront,
    )


class _ProfileRestart(CocoError):
    """The drive asking for a restart under another profile.

    A profile is an assembly: switching it re-solves the plugin graph, which
    the runtime does only at startup. The drive persists the choice and raises
    this through teardown; the launcher re-execs the same command line with
    the new profile, resuming the session it was in.
    """

    def __init__(self, profile: str, session: str | None) -> None:
        super().__init__(f"restarting with profile {profile!r}")
        self.profile = profile
        self.session = session


def _remember_profile(name: str) -> None:
    """Persist the profile in ``core.profile``, preserving the rest of the
    file: the configuration is re-read whole and re-written whole."""
    path = config_file()
    table = read_yaml(path) if path.exists() else {}
    core = table.get("core")
    core = dict(core) if isinstance(core, Mapping) else {}
    core["profile"] = name
    table["core"] = core
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, table)


def _restart_argv(profile: str, session: str | None) -> list[str]:
    """The same command line with the profile override replaced.

    An explicit ``--profile``/``-p`` (and the old ``--resume``) is dropped:
    the new profile is the one just chosen, and the current session is the one
    to resume. ``--new`` goes too -- resuming names the session instead.
    """
    argv = [sys.argv[0]]
    arguments = sys.argv[1:]
    ephemeral = False
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in ("-p", "--profile", "--resume"):
            index += 2
            continue
        if argument.startswith(("--profile=", "-p=", "--resume=")):
            index += 1
            continue
        if argument == "--new":
            index += 1
            continue
        if argument == "--ephemeral":
            # An ephemeral run has nothing on disk to resume; --ephemeral and
            # --resume are mutually exclusive.
            ephemeral = True
        argv.append(argument)
        index += 1
    argv.extend(("-p", profile))
    if session is not None and not ephemeral:
        argv.extend(("--resume", session))
    return argv


def _restart(profile: str, session: str | None) -> None:
    """Replace this process with the restarted command line, or run it as a
    child when the platform cannot exec it in place.

    ``os.execvp`` is the POSIX path. On Windows a launcher shim (``.cmd`` or a
    console-script wrapper) can make it raise ``OSError``; there the command
    runs through ``subprocess.run`` and its exit status becomes ours. If even
    that cannot start, the failure is reported like any other startup error.
    """
    argv = _restart_argv(profile, session)
    try:
        os.execvp(argv[0], argv)
    except OSError:
        try:
            done = subprocess.run(argv)
        except OSError as exc:
            _fail(CocoError(f"cannot restart with profile {profile!r}: {exc}"))
        raise SystemExit(done.returncode) from None


def _launch(
    profile: str | None,
    *,
    new: bool,
    resume: str | None,
    ui: type[FrontHost],
    model: str | None = None,
    theme: str | None = None,
    ephemeral: bool = False,
    final_only: bool = False,
    resume_latest: bool = True,
    prompt: str | None = None,
    max_events: int | None = None,
) -> None:
    """Run one session with ``ui`` as the injected front.

    ``CocoError`` is the session reporting its own failure. The nursery wraps
    Ctrl-C; a pure ``KeyboardInterrupt`` group is the user leaving, so exit 130
    like a shell does, silently -- no traceback.
    """
    try:
        anyio.run(
            partial(
                _run,
                profile,
                new=new,
                resume=resume,
                ui=ui,
                model=model,
                theme=theme,
                ephemeral=ephemeral,
                final_only=final_only,
                resume_latest=resume_latest,
                prompt=prompt,
                max_events=max_events,
            ),
            backend="trio",
        )
    except _ProfileRestart as switch:
        _restart(switch.profile, switch.session)
    except CocoError as exc:
        _fail(exc)
    except BaseExceptionGroup as group:
        interrupted, rest = group.split(KeyboardInterrupt)
        if interrupted is not None and rest is None:
            raise SystemExit(130) from None
        # ``coco exec`` raises ``SystemExit(code)`` from the drive after its
        # result line; the task group wraps it, so unwrap the leaf here.
        exited, rest = group.split(SystemExit)
        if exited is not None and rest is None:
            raise _system_exit(exited) from None
        raise


def _system_exit(group: BaseExceptionGroup) -> SystemExit:
    """The first ``SystemExit`` leaf of a (possibly nested) exception group."""
    leaf: BaseException = group
    while isinstance(leaf, BaseExceptionGroup):
        leaf = leaf.exceptions[0]
    return leaf if isinstance(leaf, SystemExit) else SystemExit(1)


async def _run(
    profile: str | None,
    *,
    new: bool = False,
    resume: str | None = None,
    ui: type[FrontHost] = ChatUI,
    model: str | None = None,
    theme: str | None = None,
    ephemeral: bool = False,
    final_only: bool = False,
    resume_latest: bool = True,
    prompt: str | None = None,
    max_events: int | None = None,
) -> None:
    """Run one session against ``profile`` with the injected ``ui`` front.

    Config is loaded once and the assembly is solved once; the session never
    restarts on a model switch. A profile switch is the exception that proves
    it: it re-solves the plugin graph, so the drive persists the choice and
    the launcher re-execs the process with that profile. Every installed
    ``Model`` adapter the profile does not already list joins the assembly as
    a driver-injected extra, so ``/model`` can reach any of them in place.
    ``ui`` is injected the same way too: ``run_session`` instantiates its plugins
    itself, and the front joins the plan under this caller's key and
    distribution name. ``new`` and ``resume`` ride the drive as keyword
    arguments: the CLI flag is the session choice, the drive is where it acts.
    ``model`` is resolved here, before assembly, so a bad selection fails the
    command instead of starting a session that cannot run; the resolved choice
    rides the drive and is never written to the remembered state. A ``model``
    argument (``--model``) wins over the ``COCO_MODEL`` environment variable,
    which lets parallel runs pick different models without writing state.
    """
    config = load()
    model = model or os.environ.get("COCO_MODEL") or None
    choice_override: ModelChoice | None = None
    if model:
        profile_name = profile or config.core.profile
        files = registry.profile_files(config)
        carried = registry.profile(profile_name, files).carried
        try:
            choice_override = catalogue.resolve(
                plugin_tables(config, carried, profile_name), model
            )
        except (SelectionError, CatalogueError) as exc:
            raise CocoError(str(exc)) from exc
    plugins = _provider_plugins(config, profile)
    key = f"ui:{ui.__name__}"
    factory: Callable[[], FrontHost] | None = None
    if theme is not None:
        factory = _ui_factory(ui, theme)
    elif issubclass(ui, ExecFront) and (max_events is not None or final_only):
        factory = partial(ExecFront, max_events=max_events, final_only=final_only)
    plugins[key] = Discovered(
        key=key,
        cls=ui,
        dist="coco-agent",
        factory=factory,
    )
    await run_session(
        config,
        profile=profile,
        extra=plugins,
        drive=partial(
            _drive,
            new=new,
            resume=resume,
            choice_override=choice_override,
            ephemeral=ephemeral,
            final_only=final_only,
            resume_latest=resume_latest,
            prompt=prompt,
        ),
        switch_profiles=False,
    )


def _ui_factory(ui: type[FrontHost], theme: str) -> Callable[[], FrontHost]:
    """Build the front plugin with a one-run terminal theme."""

    def build() -> FrontHost:
        return cast(Any, ui)(theme=theme)

    return build


def _provider_plugins(
    config: AppConfig,
    profile: str | None,
    *,
    profile_files: Mapping[str, Any] | None = None,
    sources: Mapping[str, Discovered] | None = None,
) -> dict[str, Discovered]:
    """The installed model adapters ``profile`` does not already list.

    A provider is a wire interface selected per turn, so every installed
    adapter must be assembled before any is chosen. A provider the profile
    lists is skipped: joining the same key twice fails the plan's
    duplicate-name check. ``profile_files`` and ``sources`` come from an
    external host's ``AssemblyRequest``; without them the profile map built
    from ``config`` (including ``core.profile_paths``) and entry-point
    discovery apply.
    """
    profile_name = profile or config.core.profile
    files = registry.profile_files(config) if profile_files is None else profile_files
    listed = set(registry.plugin_names(profile_name, files))
    found = discovery.plugins() if sources is None else sources
    return {
        key: source
        for key, source in found.items()
        if key not in listed and any(cap is Model for cap, _ in source.cls.provides)
    }


def _bind_session_scope(session: Session, ctx: RealContext) -> None:
    """Attach the assembly's root/project to a session that has no scope yet."""
    if not session.cwd:
        session.cwd = str(ctx.root)
    if not session.project:
        project = getattr(ctx, "project", None)
        if project is not None:
            session.project = project.key


def _context_config(ctx: RealContext) -> AppConfig:
    """The configuration for this assembly's project root, not the process cwd."""
    project = getattr(ctx, "project", None)
    if project is None:
        return load()
    root = getattr(ctx, "root", None)
    return load() if root is None else load(root)


def _announce_history(console: DriverChannel, session: Session) -> None:
    loader = getattr(console, "load_history", None)
    if callable(loader):
        loader(session.messages)


def _open_session(
    store: Sessions | None,
    console: DriverChannel,
    *,
    new: bool,
    resume: str | None,
    resume_latest: bool = True,
) -> Session:
    """The session the drive starts on, and the store's say in it."""
    session: Session | None = None
    resumed = False
    if store is not None and not new:
        if resume is None:
            session = store.latest() if resume_latest else None
            resumed = session is not None
        elif resume:
            try:
                session = store.load(resume)
            except ValueError as exc:
                console.report(str(exc))
            else:
                resumed = True
        else:
            console.report(session_list(store.list_sessions()))
    if session is None:
        session = Session(id="cli")
    if store is not None:
        store.begin(session)
        if resumed:
            _announce_history(console, session)
            if notice := _resume_notice(store, session):
                console.report(notice)
    return session


def _fresh_session(
    store: Sessions | None,
    console: DriverChannel,
    *,
    model: str = "",
) -> Session:
    """A new conversation, mid-drive: a fresh session and cleared transcript."""
    session = Session(id="cli", model=model)
    if store is not None:
        store.begin(session)
    _announce_history(console, session)
    console.report(f"new session {session.id}" if store is not None else "new session")
    return session


def _resume_notice(store: Sessions, session: Session) -> str:
    """The resumed line: id plus the listing's title, so the user knows which
    conversation came back; the title is the store's, not a re-derivation."""
    title = next((info.title for info in store.list_sessions() if info.id == session.id), "")
    return f"resumed {session.id} — {title}" if title else f"resumed {session.id}"


def _command_table(ctx: Context) -> dict[str, Any]:
    """The plugin-contributed commands, keyed by name, read from the hook now."""
    caller = getattr(ctx.hook, "commands", None)
    return {c.name: c for batch in (caller() or ()) for c in batch} if caller else {}


def _resolve_services(
    ctx: Context, *, ephemeral: bool, strict_loop: bool = False
) -> tuple[DriverChannel, Loop | None, Sessions | None, ReviewGuard | None, dict[str, Any]]:
    """The per-profile services the drive uses, resolved from the context now.

    An in-place profile switch may replace or remove any plugin behind them;
    resolving afresh after a switch keeps the drive off disposed instances.
    ``strict_loop`` keeps the startup contract: a profile with no agent loop
    fails assembly of the drive with ``CapabilityNotFound``.
    """
    channel = ctx.try_select(DriverChannel)
    console = channel if channel is not None else cast(DriverChannel, ctx.select(ResourceFront))
    loop = ctx.select(Loop) if strict_loop else ctx.try_select(Loop)
    store = None if ephemeral else ctx.try_select(Sessions)
    guard = ctx.try_select(ReviewGuard)
    return console, loop, store, guard, _command_table(ctx)


def _context_reminder(
    console: DriverChannel, choice: ModelChoice | None, session: Session, reminded: bool
) -> bool:
    """The context-window reminder: one report per crossing of 70%.

    The estimate is the conversation's prompt tokens
    (:func:`coco.api.models.estimate_prompt_tokens` -- anchored to the latest
    provider-reported usage reported since the last fold, calibrated from
    content otherwise) against the current choice's ``meta.context_window``
    -- the same free-form metadata the model catalogue never sends to an API,
    and the same token estimate the loop's automatic fold trigger uses. No
    window configured means silent; back below the line re-arms the report, so
    a fold (``/compact``) makes the next crossing speak again. Returns whether
    the crossing has been reported, the state the drive carries between
    checks.
    """
    window = choice.meta.get("context_window") if choice is not None else None
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        return reminded
    estimate = estimate_prompt_tokens(
        session.messages, anchor_from=session.usage_anchor_from
    )
    if estimate <= 0.7 * window:
        return False  # back below the line: the next crossing reports again
    if reminded:
        return True  # this crossing already reported
    console.report(f"context ~{estimate * 100 // window}% of window — consider /compact")
    return True


async def _drive(
    ctx: RealContext,
    *,
    new: bool = False,
    resume: str | None = None,
    choice_override: ModelChoice | None = None,
    ephemeral: bool = False,
    final_only: bool = False,
    resume_latest: bool = True,
    prompt: str | None = None,
) -> None:
    """Read a line, dispatch it, run the turn; print nothing the bus renders.

    The session persists across model switches: ``/model`` resolves a new
    ``provider/model`` against the freshly reloaded configuration and the next
    turn calls that adapter with its spec. The front learns the active
    selection through ``DriverChannel.set_model``; remembering it is ``state``'s job.
    When the ``sessions`` plugin is in the assembly, the drive also selects the
    ``Sessions`` store: the session begins on it, ``/sessions`` lists, opens
    the projected sessions overlay (or the numbered list in line mode) or
    switches in place, ``/new`` begins a fresh conversation --
    a new id on the store and a cleared transcript, the old one already on
    disk -- ``/compact`` folds the conversation
    through the ``session_context`` hook -- one await under the same cancel
    watcher as a turn, its failure reported instead of mistaken for a decline
    -- and every turn -- interrupted ones included, the persist sits in the
    turn's ``finally`` -- lands on disk as it finishes. The drive also probes
    the ``ReviewGuard`` capability and tells the front whether review is in
    effect: a front with a status row shows it, a channel without one ignores
    it. After each turn, and once at startup, the drive estimates the
    conversation against the selection's ``context_window`` metadata and
    reports once per crossing, so long chats know when to run ``/compact``.
    An assembly without the plugin runs the same loop with a fresh session and
    nothing persisted.

    A hosted runtime can switch profiles in place while the drive is
    suspended on ``receive``; every line re-resolves the per-profile services
    so a removed or replaced plugin (loop, sessions store, review guard,
    commands) is never used after its disposal.
    """
    console, initial_loop, store, guard, commands = _resolve_services(
        ctx, ephemeral=ephemeral, strict_loop=True
    )
    loop: Loop | None = initial_loop
    console.set_review(guard is not None and guard.enabled)
    if final_only and isinstance(console, (LineUI, ExecFront)):
        # ``--final-only``: stdout holds the authoritative per-turn reply
        # alone. The assembly constructs the plugin bare, so the drive carries
        # the CLI flag the last step.
        console.final_only = True

    session = _open_session(
        store, console, new=new, resume=resume, resume_latest=resume_latest
    )
    _bind_session_scope(session, ctx)
    await ctx.set_resource_session(session.id)
    if isinstance(console, ExecFront):
        await _exec_run(
            console,
            ctx,
            loop=loop,
            store=store,
            session=session,
            choice_override=choice_override,
            prompt=prompt,
        )
        return
    selection: str | None = None
    choice: ModelChoice | None = None
    #: Whether the run's selection came from ``--model``. That flag never owns
    #: the remembered state; a later in-session ``/model`` takes ownership.
    overridden = choice_override is not None
    if choice_override is not None:
        # ``--model``: this run's selection, never written to the state file.
        selection = choice_override.selection
        choice = choice_override
    elif session.model:
        # A conversation's own model wins over the global remembered default.
        try:
            choice = catalogue.resolve(ctx.plugin_tables(), session.model)
        except SelectionError:
            console.report(
                f"session model {session.model!r} cannot be resolved; run /model <provider>/<model>"
            )
            session.model = ""
        except CatalogueError:
            # The front reports the unreadable catalogue at setup; keep the
            # session's selection so /reload can pick it up after a fix.
            pass
        else:
            selection = session.model
    if selection is None and not overridden:
        remembered = state.read_selection()
        if remembered is not None:
            try:
                choice = catalogue.resolve(ctx.plugin_tables(), remembered)
            except SelectionError:
                if not session.model:
                    _remember(console, None)
            except CatalogueError:
                pass
            else:
                selection = remembered
    if selection is not None:
        session.model = selection
        console.set_model(selection)
    await _seed_usage(loop, session, choice)
    reminded = _context_reminder(console, choice, session, False)

    async def refresh() -> None:
        """Re-resolve the per-profile services after a possible switch."""
        nonlocal console, loop, store, guard, commands
        fresh_console, fresh_loop, fresh_store, fresh_guard, fresh_commands = (
            _resolve_services(ctx, ephemeral=ephemeral)
        )
        if fresh_console is not console:
            console = fresh_console
            if final_only and isinstance(console, LineUI):
                console.final_only = True
        loop = fresh_loop
        commands = fresh_commands
        if fresh_guard is not guard:
            guard = fresh_guard
            console.set_review(guard is not None and guard.enabled)
        if fresh_store is not store:
            store = fresh_store
            if store is not None:
                try:
                    store.begin(session)
                except (CocoError, OSError) as exc:
                    console.report(f"cannot open the sessions store: {exc}")
                else:
                    _bind_session_scope(session, ctx)
                    await ctx.set_resource_session(session.id)
        await _seed_usage(loop, session, choice)

    while True:
        line = await console.receive()
        if line is None:  # EOF
            break
        # A hosted runtime may switch profiles while the drive waits on the
        # front; re-resolve its services so a removed or replaced plugin is
        # never called after disposal.
        await refresh()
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
            if name == "new":
                # The store reserved the old conversation and every turn
                # landed as it finished; swapping the session is the whole
                # switch. The reminder state restarts with the transcript.
                session = _fresh_session(store, console, model=selection or "")
                _bind_session_scope(session, ctx)
                await ctx.set_resource_session(session.id)
                await _seed_usage(loop, session, choice)
                reminded = False
                continue
            if name == "model":
                if not args:
                    console.report("usage: /model <provider>/<model>")
                    continue
                try:
                    ctx.reload()
                    chosen = catalogue.resolve(ctx.plugin_tables(), args)
                except SelectionError as exc:
                    console.report(f"({exc})")
                    continue
                except (CocoError, CatalogueError) as exc:
                    console.report(f"({exc})")
                    continue
                selection, choice = args, chosen
                _remember(console, args)
                overridden = False
                session.model = args
                if store is not None:
                    try:
                        store.turn_done(session)
                    except (CocoError, OSError) as exc:
                        console.report(f"cannot save the session: {exc}")
                console.refresh_models()
                console.set_model(args)
                _set_usage_context(loop, session.id, choice)
                continue
            if name == "profile":
                files = registry.profile_files(_context_config(ctx))
                if not args:
                    found = ", ".join(sorted(files)) or "(none)"
                    console.report(f"profiles: {found}")
                    continue
                try:
                    registry.profile(args, files)
                except CocoError as exc:
                    console.report(f"({exc})")
                    continue
                if ctx.can_switch_profile():
                    try:
                        await ctx.switch_profile(args)
                    except (CocoError, OSError) as exc:
                        console.report(f"({exc})")
                        continue
                    try:
                        _remember_profile(args)
                    except (CocoError, OSError) as exc:
                        console.report(f"(cannot save profile: {exc})")
                        continue
                    await refresh()
                    console.report(f"switched to profile {args!r}")
                    continue
                try:
                    _remember_profile(args)
                except (CocoError, OSError) as exc:
                    console.report(f"(cannot save profile: {exc})")
                    continue
                # The assembly is solved once; a profile switch is a restart.
                raise _ProfileRestart(args, session.id)
            if name == "changes":
                # The TUI intercepts ``/changes`` itself; line mode has no
                # window to stack diffs in.
                console.report("(the change window needs the TUI: use `coco agent`)")
                continue
            if name == "sessions":
                if store is None:
                    console.report(
                        "session persistence is off in this run (--ephemeral)"
                        if ephemeral
                        else "sessions plugin is not in this profile"
                    )
                    continue
                if not args:
                    console.report(session_list(store.list_sessions()))
                    continue
                if args == "new":
                    # Same fresh conversation as /new.
                    session = _fresh_session(store, console, model=selection or "")
                    _bind_session_scope(session, ctx)
                    await ctx.set_resource_session(session.id)
                    await _seed_usage(loop, session, choice)
                    reminded = False
                    continue
                try:
                    session = store.load(args)
                except ValueError as exc:
                    console.report(str(exc))
                    continue
                _bind_session_scope(session, ctx)
                await ctx.set_resource_session(session.id)
                if session.model:
                    try:
                        switched = catalogue.resolve(
                            ctx.plugin_tables(), session.model
                        )
                    except SelectionError:
                        console.report(
                            f"session model {session.model!r} cannot be resolved; run /model <provider>/<model>"
                        )
                        session.model = ""
                    except CatalogueError:
                        # The model may be fine once the catalogue parses again:
                        # keep it selected for /reload, but never run the next
                        # turn on the previous conversation's choice.
                        switched = None
                        selection, choice = session.model, None
                        console.set_model(selection)
                    else:
                        selection, choice = session.model, switched
                        console.set_model(selection)
                if not session.model:
                    session.model = selection or ""
                await _seed_usage(loop, session, choice)
                _announce_history(console, session)
                # A different conversation has a different size: the crossing
                # state belongs to the transcript it was computed from.
                reminded = False
                console.report(f"switched to {session.id}")
                continue
            if name == "compact":
                if store is None:
                    console.report(
                        "session persistence is off in this run (--ephemeral)"
                        if ephemeral
                        else "sessions plugin is not in this profile"
                    )
                    continue
                if choice is None:
                    if selection is None:
                        console.report(
                            "no model selected — run /model <provider>/<model>"
                        )
                    else:
                        console.report(
                            f"model {selection!r} cannot be resolved; fix the provider configuration and run /reload"
                        )
                    continue
                caller = getattr(ctx.hook, "session_context", None)
                if caller is None:
                    console.report("no compaction plugin in this profile")
                    continue
                try:
                    adapter = ctx.select(Model, choice.type)
                except CapabilityNotFound:
                    console.report(f"provider type {choice.type!r} is not installed")
                    continue
                # The fold is one await under the same cover as a turn: the
                # watcher cancels the scope on the console's wake, the task
                # group absorbs its own cancellation on the way out, and the
                # drive goes on. A failure raises through -- failure and
                # decline are different outcomes.
                folded: list[Message] | None = None
                fold_failed: ProviderError | None = None
                fold_cancelled = False
                # One coroutine per implementation, in pluggy's delivery
                # order; the while pops off what it awaits, so the finally
                # below can close whatever break, a failure or a cancel
                # leaves behind -- a coroutine nobody awaits warns on
                # collection.
                answers = list(
                    caller(
                        messages=session.messages,
                        model=adapter,
                        spec=choice.spec,
                        trigger=TRIGGER_MANUAL,
                        budget=None,
                        anchor_from=session.usage_anchor_from,
                    )
                )
                async with anyio.create_task_group() as tg:
                    tg.start_soon(_watch_cancel, console, tg.cancel_scope)
                    try:
                        while answers:
                            answer = answers.pop(0)
                            try:
                                folded = await answer
                            except anyio.get_cancelled_exc_class():
                                fold_cancelled = True
                                raise
                            if folded is not None:
                                break
                    except ProviderError as exc:
                        fold_failed = exc
                    finally:
                        tg.cancel_scope.cancel()
                        for leftover in answers:
                            leftover.close()
                if fold_failed is not None:
                    console.report(f"({fold_failed})")
                    continue
                if fold_cancelled:
                    console.report("(fold cancelled)")
                    continue
                if folded is None:
                    console.report("nothing folded")
                    continue
                before = len(session.messages)
                session.apply_fold(folded)
                try:
                    store.turn_done(session, compact=True)
                except (CocoError, OSError) as exc:
                    # A fold that cannot land is a report, never a dead drive:
                    # the in-memory session stays folded either way.
                    console.report(f"cannot save the session: {exc}")
                    continue
                _announce_history(console, session)
                console.report(f"folded {before} -> {len(folded)} messages")
                # The fold moved the conversation: the reminder re-arms here,
                # before the next turn, from the folded list itself.
                reminded = _context_reminder(console, choice, session, reminded)
                continue
            if name == "reload":
                try:
                    ctx.reload()
                    refreshed = (
                        None if selection is None else catalogue.resolve(ctx.plugin_tables(), selection)
                    )
                except SelectionError:
                    console.report(
                        f"model {selection!r} is no longer configured; "
                        "run /model <provider>/<model>"
                    )
                    selection, choice = None, None
                    if session.model:
                        session.model = ""
                        if store is not None:
                            try:
                                store.turn_done(session)
                            except (CocoError, OSError) as exc:
                                console.report(f"cannot save the session: {exc}")
                    if not overridden:
                        # Only a selection the run owns is cleared from state;
                        # ``--model`` never wrote one.
                        _remember(console, None)
                    console.refresh_models()
                    console.set_model(None)
                    _set_usage_context(loop, session.id, None)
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
                    _set_usage_context(loop, session.id, None)
                    continue
                choice = refreshed
                console.refresh_models()
                console.set_model(selection)
                _set_usage_context(loop, session.id, choice)
                console.report(f"reloaded; model {selection} is configured")
                continue
            command = commands.get(name)
            if command is not None:
                result = await command.run(ctx, args)
                if isinstance(result, str):
                    console.report(result)
                continue
            available = ", ".join(
                sorted(
                    {*commands, "model", "new", "quit", "reload", "sessions", "compact"}
                )
            )
            console.report(f"unknown command /{name}; commands: {available}")
            continue
        if loop is None:
            console.report("no agent loop in this profile")
            continue
        if choice is None:
            if selection is None:
                console.report(
                    "no model selected — run /model <provider>/<model>"
                )
            else:
                console.report(
                    f"model {selection!r} cannot be resolved; fix the provider configuration and run /reload"
                )
            continue
        try:
            adapter = ctx.select(Model, choice.type)
        except CapabilityNotFound:
            console.report(f"provider type {choice.type!r} is not installed")
            continue
        try:
            text, images = attachments.parse(text)
        except attachments.AttachmentError as exc:
            console.report(f"({exc})")
            continue
        if images:
            capabilities = choice.meta.get("capabilities")
            if isinstance(capabilities, list) and "vision" not in capabilities:
                console.report(
                    f"(model {choice.selection} does not declare vision support; "
                    "sending image anyway)"
                )
        session.append(
            msgspec.structs.replace(Message.human(text, images=images), timestamp=time.time())
        )
        async with anyio.create_task_group() as tg:
            tg.start_soon(_watch_cancel, console, tg.cancel_scope)
            try:
                await _run_loop_turn(loop, ctx, session, adapter, choice)
            except ProviderError as exc:
                console.report(f"({exc})")
                # Line mode surfaces quota, billing and auth failures to the
                # process exit: a script reads the failure there, and an
                # invalid key heals by nothing the drive can do. A terminal
                # front outlives the failed turn -- the conversation, the
                # transcript and the session stay open, so a topped-up quota
                # or a fixed key can retry without losing the run.
                if exc.reason in (RATE_LIMITED, BILLING, AUTH) and not getattr(
                    console, "interactive", False
                ):
                    raise
            finally:
                tg.cancel_scope.cancel()
                if store is not None:
                    try:
                        store.turn_done(session)
                    except (CocoError, OSError) as exc:
                        # A finished turn that cannot land is a report, never a
                        # dead drive -- the same rule ``_remember`` applies.
                        console.report(f"cannot save the session: {exc}")
        reminded = _context_reminder(console, choice, session, reminded)


def _exec_exit(console: ExecFront) -> tuple[int, dict[str, str] | None]:
    """The one-shot exit code and error object from the turn's outcome.

    A closed turn without an ``error`` is 0. A ``rate_limited`` failure is the
    quota exit (``QUOTA_EXIT``); any other provider failure is 1; a turn that
    never closed is the generic provider failure. The error object names the
    ``TURN_FINISHED`` category and the turn's full ``ERROR`` text."""
    if console.turn_finished and console.error is None:
        return 0, None
    category = console.error or "provider"
    code = QUOTA_EXIT if category == RATE_LIMITED else 1
    return code, {"category": category, "text": console.error_text or category}


async def _exec_run(
    console: ExecFront,
    ctx: RealContext,
    *,
    loop: Loop | None,
    store: Sessions | None,
    session: Session,
    choice_override: ModelChoice | None,
    prompt: str | None,
) -> None:
    """One prompt -> one turn -> exit, for the ``coco exec`` front.

    Mirrors the chat drive's startup selection (``--model`` override, the
    session's own model, then the remembered default), appends the prompt as
    the only human message, runs one loop turn, and writes the final
    ``exec.result`` after ``TURN_FINISHED`` reaches the front. A missing loop,
    selection or provider, or an unreadable attachment, raises ``CocoError``
    (the CLI's exit 2 path). A provider failure never raises here: its
    category rides ``exec.result`` and the computed exit code becomes
    ``SystemExit`` once the line is flushed. Without a session store
    (``--ephemeral``) the session id is the drive's placeholder."""
    selection: str | None = None
    choice: ModelChoice | None = None
    if choice_override is not None:
        selection = choice_override.selection
        choice = choice_override
    elif session.model:
        try:
            choice = catalogue.resolve(ctx.plugin_tables(), session.model)
        except (SelectionError, CatalogueError):
            pass
        else:
            selection = session.model
    if selection is None and choice_override is None:
        remembered = state.read_selection()
        if remembered is not None:
            try:
                choice = catalogue.resolve(ctx.plugin_tables(), remembered)
            except (SelectionError, CatalogueError):
                pass
            else:
                selection = remembered
    if selection is not None:
        session.model = selection
        console.set_model(selection)
    await _seed_usage(loop, session, choice)

    if loop is None:
        raise CocoError("no agent loop in this profile")
    if choice is None:
        raise CocoError("no model selected — pass --model <provider>/<model>")
    try:
        adapter = ctx.select(Model, choice.type)
    except CapabilityNotFound as exc:
        raise CocoError(f"provider type {choice.type!r} is not installed") from exc
    try:
        text, images = attachments.parse(prompt or "")
    except attachments.AttachmentError as exc:
        raise CocoError(str(exc)) from exc
    if images:
        capabilities = choice.meta.get("capabilities")
        if isinstance(capabilities, list) and "vision" not in capabilities:
            console.report(
                f"(model {choice.selection} does not declare vision support; "
                "sending image anyway)"
            )
    session.append(
        msgspec.structs.replace(Message.human(text, images=images), timestamp=time.time())
    )
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(_watch_cancel, console, tg.cancel_scope)
            try:
                await _run_loop_turn(loop, ctx, session, adapter, choice)
            finally:
                tg.cancel_scope.cancel()
    except ProviderError:
        # The loop already emitted ERROR and TURN_FINISHED with the failure's
        # category; the outcome is read from the front below.
        pass
    except BaseExceptionGroup as group:
        # The turn's task group wraps the provider failure; a quota refusal
        # reaches the drive as a nested group whose leaf is the ProviderError.
        # Anything else -- cancellation on Ctrl-C included -- keeps unwinding.
        _, rest = group.split(ProviderError)
        if rest is not None:
            raise
    finally:
        if store is not None:
            try:
                store.turn_done(session)
            except (CocoError, OSError) as exc:
                console.report(f"cannot save the session: {exc}")

    with anyio.move_on_after(5):
        await console.finished.wait()
    exit_code, failure = _exec_exit(console)
    console.emit_result(
        ok=exit_code == 0,
        exit_code=exit_code,
        session=session.id,
        reply=console.reply if exit_code == 0 else None,
        error=failure,
    )
    if exit_code != 0:
        raise SystemExit(exit_code)


def _choice_context_window(choice: ModelChoice | None) -> int:
    """The configured context window for a selection, 0 when undeclared."""
    if choice is None:
        return 0
    raw = choice.meta.get("context_window")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return 0


async def _seed_usage(
    loop: Loop | None, session: Session, choice: ModelChoice | None
) -> None:
    """Seed the loop's usage projection from the activated session's transcript.

    Run before ``_set_usage_context`` so the seeded peak meets the configured
    window and the first ``SessionUsage`` snapshot carries true headroom.
    """
    if loop is None:
        return
    seeder = getattr(loop, "seed_usage", None)
    if callable(seeder):
        with contextlib.suppress(Exception):
            result: Any = seeder(session)
            if inspect.isawaitable(result):
                await result
    _set_usage_context(loop, session.id, choice)


def _set_usage_context(
    loop: Loop | None, session_id: str, choice: ModelChoice | None
) -> None:
    """Tell the loop's usage projection the active model's context window."""
    if loop is None:
        return
    setter = getattr(loop, "set_usage_context", None)
    if callable(setter):
        with contextlib.suppress(Exception):
            setter(session_id, _choice_context_window(choice))


async def _run_loop_turn(
    loop: Loop,
    ctx: RealContext,
    session: Session,
    adapter: Model,
    choice: ModelChoice,
) -> None:
    """Run one turn, passing the context window when the loop understands it."""
    window = _choice_context_window(choice)
    run_turn = loop.run_turn
    try:
        parameters = inspect.signature(run_turn).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "context_window" in parameters:
        await cast(Any, run_turn)(
            ctx,
            session,
            model=adapter,
            spec=choice.spec,
            context_window=window,
        )
    else:
        await run_turn(ctx, session, model=adapter, spec=choice.spec)


def _remember(console: DriverChannel, selection: str | None) -> None:
    """Persist the active selection; a file that cannot be written is a report,
    never a failed switch."""
    try:
        state.write_selection(selection)
    except (CocoError, OSError) as exc:
        console.report(f"cannot remember selection: {exc}")


async def _watch_cancel(console: DriverChannel, scope: anyio.CancelScope) -> None:
    """The per-turn watcher: the console's wake is the drive's only way to stop
    a turn mid-flight; the loop's repair pass then balances the ledger."""
    await console.wait_cancel()
    scope.cancel()
