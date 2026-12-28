"""Command line entry point.

`ls`, `explain`, `doctor` and `run` are core commands: they inspect what
discovery found and what resolution would produce, or host the loop, without
driving any application flow. Application commands (a chat loop, say) arrive
from distributions via the `coco.commands` entry-point group and are attached
at startup -- the core neither knows nor imports them.
"""

import inspect
import json
import sys
import textwrap
import warnings
from collections.abc import Mapping
from functools import partial
from importlib.metadata import PackageNotFoundError, entry_points, version
from typing import NoReturn

import anyio
import msgspec
import typer
from coco.api.config import AppConfig, CoreConfig
from coco.api.errors import RATE_LIMITED, ConfigError, CocoError, DiscoveryError, ProviderError
from coco.core import discovery, registry, sections
from coco.core.config import load, plugin_tables
from coco.core.credentials import load as load_credentials
from coco.core.plan import plan_for
from coco.core.paths import data_home, state_home
from coco.core.provider_config import CatalogueError, providers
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
def explain(
    profile: str | None = PROFILE,
    plugin: str | None = typer.Argument(
        None, help="Print this plugin's configuration definition instead of the plan."
    ),
) -> None:
    """Print the resolved plan without setting anything up."""
    if plugin is not None:
        _explain_plugin(plugin)
        return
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


def _explain_plugin(key: str) -> None:
    """``coco explain <key>``: one plugin's declared definition -- or the core's
    own, for ``core`` -- with the values the operator's files set on top of the
    defaults, each labeled with the layer that set it. The chain is the current
    profile's, rebuilt through the same merge the plan computes, so SET names
    the winner a run would take. The definition prints first: an operator
    diagnosing a bad section wants the shape and the current values, then the
    error from the one conversion path, styled like every other startup
    failure."""
    try:
        found = discovery.plugins()
        config = load()
    except CocoError as exc:
        _fail(exc)

    if key == "core":
        _explain_core(config)
        return

    if key not in found:
        available = ", ".join(sorted(found)) or "(none)"
        _fail(ConfigError(f"plugin {key!r} was not discovered; available: {available}"))

    entry = found[key]
    spec = getattr(entry.cls, "config_spec", None)
    # The current profile's chain, rebuilt so SET can say which layer set each
    # value. A current profile that cannot resolve contributes no carried
    # sections -- the definition surface keeps answering; the plan commands
    # are the ones that refuse the name.
    name = config.core.profile
    try:
        carried = registry.profile(name, registry.profile_files(config)).carried
    except CocoError:
        carried = {}
    overrides = config.profiles.get(name, {})
    raw = plugin_tables(config, carried, name).get(key, {})
    if spec is None:
        typer.echo(
            f"plugin {key!r} declares no configuration; its [{key}] section passes through verbatim"
        )
        return

    if not (isinstance(spec, type) and issubclass(spec, msgspec.Struct)):
        # A broken declaration is a plugin bug: the one conversion path names
        # the plugin and always raises for a non-struct spec, so the trailing
        # exit is unreachable -- it keeps the function total for pyright.
        try:
            sections.configs((entry,), {key: raw})
        except CocoError as exc:
            _fail(exc)
        raise typer.Exit(code=2)

    section = _table(raw)
    labels = _set_labels(
        section,
        _table(carried.get(key, {})),
        _table(config.plugin_config.get(key, {})),
        _table(overrides.get(key, {})),
        name,
    )
    _print_definition(key, spec, f"{key}  ({entry.dist} {entry.version})", section, labels)
    try:
        sections.configs((entry,), {key: raw})
    except CocoError as exc:
        _fail(exc)


def _explain_core(config: AppConfig) -> None:
    """``coco explain core``: the core's own definition. ``load`` consumes the
    merged raw table into the ``CoreConfig`` instance, so SET lists the fields
    whose value differs from the struct's defaults."""
    defaults = CoreConfig()
    fields = [doc.name for doc in sections.definition(CoreConfig)]
    section = {
        name: getattr(config.core, name)
        for name in fields
        if getattr(config.core, name) != getattr(defaults, name)
    }
    _print_definition("core", CoreConfig, _core_header(), section)


def _core_header() -> str:
    """The core's header line: the coco distribution itself."""
    try:
        release = version("coco")
    except PackageNotFoundError:
        release = "?"
    return f"core  (coco {release})"


def _print_definition(
    key: str,
    spec: type[msgspec.Struct],
    header: str,
    section: Mapping[str, object],
    labels: Mapping[str, str] | None = None,
) -> None:
    """The definition: header line, section name, the struct's docstring
    re-indented to two spaces, the FIELDS table, then SET for the keys
    ``section`` actually carries, in the struct's field order, each with its
    source label when one is given."""
    docs = sections.definition(spec)
    typer.echo(header)
    typer.echo(f"section: {key}")
    text = textwrap.indent(inspect.cleandoc(spec.__doc__ or "").strip(), "  ")
    if text:
        typer.echo()
        typer.echo(text)
    typer.echo()
    typer.echo("FIELDS:")
    name_w = max(len(doc.name) for doc in docs) + 2
    type_w = max(len(doc.type) for doc in docs) + 2
    default_w = max(len(f"default {doc.default}") for doc in docs) + 2
    for doc in docs:
        row = (
            f"  {doc.name:<{name_w}}"
            f"{doc.type:<{type_w}}"
            f"{'default ' + doc.default:<{default_w}}"
            f"{doc.constraints}"
        )
        typer.echo(row.rstrip())
    typer.echo()
    typer.echo("SET:")
    rows = [(doc.name, section[doc.name]) for doc in docs if doc.name in section]
    if not rows:
        typer.echo("  (none -- defaults apply)")
        return
    for name, value in rows:
        line = f"  {name}: {_value_text(value)}"
        if labels is not None and name in labels:
            line = f"{line}  {labels[name]}"
        typer.echo(line)


def _value_text(value: object) -> str:
    """A SET value: strings verbatim, everything else JSON -- struct instances
    included, via the same builtins pass the encoders take."""
    if isinstance(value, str):
        return value
    return json.dumps(msgspec.to_builtins(value))


def _table(raw: object) -> Mapping[str, object]:
    """The section as a mapping for SET: a scalar section (``x: yes``) has no
    keys to list, and the one conversion path still reports it after the
    definition prints."""
    return raw if isinstance(raw, dict) else {}


def _set_labels(
    section: Mapping[str, object],
    carried: Mapping[str, object],
    global_table: Mapping[str, object],
    overrides: Mapping[str, object],
    profile: str,
) -> dict[str, str]:
    """A label per SET key naming the layer that set it: the ``profiles.<name>``
    override wins, then the global table, then the profile file's carried
    sections -- the deepest layer that mentions the key, the same per-key
    winner the one-level merge takes. ``carried``, ``global_table`` and
    ``overrides`` are the one plugin's section as each layer holds it. Every
    key in the merged section comes from one of the three, so a merged key
    never misses its label; a key set nowhere is not in the section and stays
    off SET with the defaults."""
    labels: dict[str, str] = {}
    for field in section:
        if field in overrides:
            labels[field] = f"(profiles:{profile})"
        elif field in global_table:
            labels[field] = "(config)"
        elif field in carried:
            labels[field] = f"(profile:{profile})"
    return labels


@app.command()
def doctor() -> None:
    """Solve every profile without running any of them, then probe the global
    surfaces a run needs: the state and data homes and the secrets the
    providers name. Sweeps all, so no --profile. Never touches the network."""
    try:
        discovered = discovery.plugins()
        config = load()  # parsed once; the profiles differ, the layers do not
        # One directory scan for the whole sweep, not one per profile.
        profiles = registry.profile_files(config)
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
    # The sweep validates configuration; the homes are the physical side. Both
    # resolve through the same levers a run takes, and the one mkdir probe is
    # what a run's first write would do.
    for label, home in (
        ("state", state_home(config.core.paths)),
        ("data", data_home(config.core.paths)),
    ):
        try:
            home.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            failed += 1
            typer.secho(f"{label} home {home}: FAIL — {exc}", fg=typer.colors.RED)
        else:
            typer.secho(f"{label} home {home}: ok", dim=True)
    # Secrets are advice, not a verdict: an absent credential warns and the
    # exit stays clean -- the provider may never be called, or the key may be
    # set later. An unreadable provider table or credentials file is a real
    # configuration error, so it fails like one.
    try:
        configured = providers(config.plugin_config)
    except CatalogueError as exc:
        failed += 1
        typer.secho(f"providers: FAIL — {exc}", fg=typer.colors.RED)
        configured = ()
    try:
        credentials = load_credentials()
    except CocoError as exc:
        failed += 1
        typer.secho(f"credentials: FAIL — {exc}", fg=typer.colors.RED)
        credentials = {}
    for provider in configured:
        if provider.secret and provider.secret not in credentials:
            typer.secho(
                f"secret {provider.secret!r} is not set (coco secret set {provider.secret})",
                fg=typer.colors.YELLOW,
            )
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
