"""Command line entry point.

`ls`, `explain` and `doctor` are core-only: they inspect what discovery found and
what resolution would produce, without running anything. `run` is the one command
that needs the runtime, because it assembles plugins and drives them.

The split matters for diagnosis: when `run` misbehaves, `explain` answers the
question "is the assembly what I think it is" without executing a single line of
plugin code.
"""

from functools import partial
from typing import NoReturn

import anyio
import typer
from coco.api.errors import CocoError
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

PROFILE = typer.Option(None, "--profile", "-p", help="Profile name; overrides config.")


def _fail(exc: CocoError) -> NoReturn:
    """Report a startup failure and exit. Always raises -- declaring that is what
    lets callers omit a dead `return` after it."""
    typer.secho(f"coco: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=2)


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


def main() -> None:
    app()
