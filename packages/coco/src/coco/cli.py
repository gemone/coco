"""Command line entry point.

`ls`, `explain`, `doctor` and `run` are core commands: they inspect what
discovery found and what resolution would produce, or host the loop, without
driving any application flow. Application commands (a chat loop, say) arrive
from distributions via the `coco.commands` entry-point group and are attached
at startup -- the core neither knows nor imports them.
"""

import sys
import warnings
from functools import partial
from importlib.metadata import entry_points
from typing import NoReturn

import anyio
import typer
from coco.api.errors import RATE_LIMITED, ConfigError, CocoError, DiscoveryError, ProviderError
from coco.core import discovery, registry
from coco.core.config import load
from coco.core.plan import plan_for
from coco.core.resolve import names

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="A coding agent named coco: assemble a profile and drive it.",
    context_settings={"help_option_names": ["-h", "--help"]},
)

#: trafilatura's downloads module imports urllib3's socks contrib at import
#: time, and urllib3 warns when PySocks is missing. Every installed plugin
#: distribution's module loads at discovery regardless of the selected
#: profile, so a workspace with coco-tools installed would print the
#: warning on every command; coco never configures a SOCKS proxy, so the
#: warning is noise on this surface. coco-tools ships trafilatura, so the
#: warning accompanies the workspace's own install.
warnings.filterwarnings("ignore", message="SOCKS support in urllib3.*")

PROFILE = typer.Option(None, "--profile", "-p", help="Profile name; overrides config.")

#: Entry points in this group name ``register(app)`` functions: application
#: distributions attach their commands to the shared typer app through them.
COMMAND_GROUP = "coco.commands"


#: Exit code for provider quota refusals. Drivers can tell a spent quota
#: apart from any other failure without parsing stderr (tool output and
#: answers share that stream, so text matching is unreliable).
QUOTA_EXIT = 75


def _fail(exc: CocoError) -> NoReturn:
    """Report a startup failure and exit. Always raises -- declaring that is what
    lets callers omit a dead `return` after it."""
    if isinstance(exc, ProviderError) and exc.reason == RATE_LIMITED:
        typer.secho(f"coco: provider quota exceeded: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=QUOTA_EXIT)
    typer.secho(f"coco: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=2)


def _attach_commands(app: typer.Typer) -> None:
    """Attach application commands discovered via entry points.

    Discovered only at a real ``coco`` invocation: the core commands and the
    test suite do not depend on any installed command distribution. A broken
    command package fails the invocation loudly, like a broken plugin.
    """
    for ep in sorted(entry_points(group=COMMAND_GROUP), key=lambda ep: ep.name):
        try:
            register = ep.load()
        except Exception as exc:
            raise DiscoveryError(f"command package {ep.name!r} failed to load: {exc!r}") from exc
        register(app)


@app.command()
def ls() -> None:
    """List discovered plugins. Empty is a valid answer."""
    try:
        discovered = discovery.plugins()
    except CocoError as exc:
        _fail(exc)
    if not discovered:
        typer.echo("no plugins discovered")
        return
    width = max(len(k) for k in discovered)
    for key in sorted(discovered):
        item = discovered[key]
        typer.echo(f"{key:<{width}}  {item.dist} {item.version}")


@app.command()
def explain(profile: str | None = PROFILE) -> None:
    """Print the resolved plan without setting anything up."""
    try:
        plan = plan_for(load(), profile=profile)
    except CocoError as exc:
        _fail(exc)  # raises; nothing after this runs
    typer.secho(f"profile: {plan.profile}", bold=True)
    typer.echo(f"order: {len(plan.order)} plugin(s)")
    for i, entry in enumerate(plan.order):
        caps = names(f"{c.__name__}:{n}" for c, n in entry.cls.provides)
        typer.echo(f"  {i}. {entry.key}  [{caps}]  ({entry.dist} {entry.version})")
    typer.echo("selected:")
    if not plan.selected:
        typer.echo("  (none)")
    for cap, impl in plan.selected.items():
        typer.echo(f"  {cap.__name__} -> {impl}")


@app.command()
def doctor() -> None:
    """Solve every profile without running any of them. Sweeps all, so no --profile."""
    try:
        discovered = discovery.plugins()
        config = load()  # parsed once; the profiles differ, the layers do not
        # One directory scan for the whole sweep, not one per profile.
        profiles = registry.profile_files()
    except CocoError as exc:
        _fail(exc)
    failed = 0
    for name in sorted(profiles):
        try:
            plan = plan_for(config, profile=name, discovered=discovered, profiles=profiles)
        except CocoError as exc:
            failed += 1
            typer.secho(f"{name}: FAIL — {exc}", fg=typer.colors.RED)
            continue
        typer.secho(f"{name}: ok ({len(plan.order)} plugin(s))", fg=typer.colors.GREEN)
    if failed:
        raise typer.Exit(code=1)


@app.command()
def run(profile: str | None = PROFILE) -> None:
    """Assemble a profile, host the event loop, then shut down."""
    from coco.runtime.app import run_session

    try:
        config = load()
        anyio.run(partial(run_session, config, profile=profile), backend="trio")
    except CocoError as exc:
        _fail(exc)


secret_app = typer.Typer(help="Manage credentials.yaml entries.")
app.add_typer(secret_app, name="secret")


@secret_app.command("set")
def secret_set(
    name: str = typer.Argument(..., help="The credential name, e.g. openai_api_key."),
    stdin: bool = typer.Option(False, "--stdin", help="Read the value from stdin, not a prompt."),
) -> None:
    """Store a value encrypted in credentials.yaml. Other entries are kept."""
    import getpass

    from coco.core.credentials import store

    value = sys.stdin.read().rstrip("\r\n") if stdin else getpass.getpass(f"value for {name}: ")
    if not value:
        _fail(ConfigError("no value given"))
    store(name, value)
    typer.echo(f"{name} stored (encrypted)")


@secret_app.command("list")
def secret_list() -> None:
    """List credential names and whether each value is encrypted."""
    from coco.core.crypto import is_encrypted
    from coco.core.credentials import load as load_credentials

    table = load_credentials()
    if not table:
        typer.echo("(no credentials)")
        return
    for name in sorted(table):
        state = "enc" if is_encrypted(str(table[name])) else "plaintext"
        typer.echo(f"{name:<28} {state}")


def main() -> None:
    try:
        _attach_commands(app)
    except CocoError as exc:
        _fail(exc)
    app()
