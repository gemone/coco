"""Shared test scaffolding.

The runtime tests all need the same three things — a task group, a RealContext
built against a plan, and an Assembler — and then the same teardown (cancel the
scope so plugin background tasks do not keep the group alive). That shape is a
fixture, not seventeen copies: a change to RealContext's signature should be one
edit, not seventeen.
"""

from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Protocol

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.models import Message
from coco.api.plugin import Plugin
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.resolve import Plan, solve
from coco.core.yaml import write_yaml
from coco.runtime.assembly import Assembler


@pytest.fixture
def anyio_backend():
    return "trio"


#: Tests that need POSIX filesystem or process semantics. ``pytest.mark.posix_only``
#: is auto-skipped on non-POSIX hosts by the collection hook below.
POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="requires POSIX semantics")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip tests marked ``posix_only`` on hosts without POSIX semantics."""
    if os.name == "posix":
        return
    skip = pytest.mark.skip(reason="requires POSIX semantics")
    for item in items:
        if "posix_only" in item.keywords:
            item.add_marker(skip)


def symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    """Create a symlink, or skip when the platform cannot."""
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unusable here: {exc}")


def set_home(monkeypatch: pytest.MonkeyPatch, home: Path | str) -> None:
    """Point the user's home at ``home`` on both POSIX and Windows.

    POSIX tools read ``HOME`` while ``os.path.expanduser`` on Windows reads
    ``USERPROFILE``; setting both keeps a test's ``~`` independent of host.
    """
    value = os.fspath(home)
    monkeypatch.setenv("HOME", value)
    monkeypatch.setenv("USERPROFILE", value)


def entry(key: str, cls: type, dist: str = "?", version: str = "?") -> Discovered:
    """A discovered plugin. Both test modules build plans and listings out of these."""
    return Discovered(key=key, cls=cls, dist=dist, version=version)


def discovered(**plugins: type) -> dict[str, Discovered]:
    """A discovery result from keyword pairs: ``discovered(p=Transport)``."""
    return {key: entry(key, cls) for key, cls in plugins.items()}


#: The profile synthetic plans ride. A context re-reads its plan's profile file
#: on reload, so the name has to be one that exists: the bundled empty profile,
#: whose file carries no sections.
TEST_PROFILE = "default"


def plan_from(
    found: Mapping[str, Discovered],
    *,
    select: Mapping[str, str] | None = None,
    profile: str = TEST_PROFILE,
    config: AppConfig | None = None,
) -> Plan:
    """A plan over a discovery result the caller built; its keys are the listing.
    Solved against ``config``, or against a bare one carrying only ``select``."""
    return solve(list(found), found, config or AppConfig(select=dict(select or {})), profile)


def plan_of(
    *classes: type,
    select: Mapping[str, str] | None = None,
    profile: str = TEST_PROFILE,
    config: AppConfig | None = None,
) -> Plan:
    """A plan for these plugin classes, keyed by class name."""
    found = discovered(**{c.__name__: c for c in classes})
    return plan_from(found, select=select, profile=profile, config=config)


def real_ctx(*classes: type, config: AppConfig | None = None) -> RealContext:
    """A RealContext over the plan for these plugin classes, solved against
    ``config`` as well: the plan's tables are the ones the context hands out."""
    return RealContext(plan=plan_of(*classes, config=config), config=config or AppConfig())


async def set_up(plugin: Plugin, key: str, *, config: AppConfig | None = None) -> None:
    """Set ``plugin`` up under its entry-point key in a bare RealContext -- no
    task group, no bus -- so a test can use what setup gives a plugin (its
    configuration, its storage grant) without assembling a whole plan. The
    key is the one the plan under test will list the plugin by: the storage
    grant builds on it."""
    found = {key: entry(key, type(plugin))}
    plan = solve(list(found), found, config or AppConfig(), TEST_PROFILE)
    ctx = RealContext(plan=plan, config=config or AppConfig())
    with ctx.installing(key):
        await plugin.setup(ctx)


@pytest.fixture
def coco_home(tmp_path, monkeypatch):
    """A relocated user config root: config.yaml, profiles/, credentials.yaml and
    keymap.yaml land here, and the state file follows (an explicit config home
    keeps it beside the configuration), never in the developer's real home."""
    home = tmp_path / "coco"
    home.mkdir()
    monkeypatch.setenv("COCO_CONFIG_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def auto_learning_off(monkeypatch):
    """The bundled agent and code profiles carry ``auto-learning``; keep the
    suite from reading the developer's real transcripts or writing
    ``.agents/coco`` into the working tree. The plugin's own module deletes
    this lever before it assembles anything."""
    monkeypatch.setenv("COCO_AUTO_LEARNING", "0")


@pytest.fixture(autouse=True)
def lf_write_text_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep fixture-written text at LF on Windows.

    Tests seed files with ``Path.write_text("a\\n")`` and check the bytes the
    tools read back. Windows would translate LF to CRLF unless ``newline`` is
    explicit, so default an omitted ``newline`` to ``"\\n"`` there; an explicit
    ``newline`` is left untouched. POSIX hosts keep the stock behavior.
    """
    if os.name != "nt":
        return
    original = Path.write_text

    def write_text(
        self: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        return original(
            self,
            data,
            encoding=encoding,
            errors=errors,
            newline="\n" if newline is None else newline,
        )

    monkeypatch.setattr(Path, "write_text", write_text)


@pytest.fixture(autouse=True)
def windows_bash_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the bash-oriented contract tests under Git Bash on Windows.

    The product defaults to PowerShell on Windows; the command policy, rule
    splitter and tool tests here spell bash. Add Git's bin directories to
    ``PATH`` and pin ``COCO_SHELL=bash`` so those tests exercise the same
    shell they describe. PowerShell-specific tests set the environment back.
    """
    if os.name != "nt":
        return
    for directory in (r"C:\Program Files\Git\bin", r"C:\Program Files\Git\usr\bin"):
        if Path(directory).is_dir():
            monkeypatch.setenv("PATH", directory + os.pathsep + os.environ.get("PATH", ""))
    if Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
        monkeypatch.setenv("COCO_SHELL", "bash")


#: The capability protocols the tests use. They live here, not in ``coco.api``,
#: because the core ships no capability of its own: any Protocol class a layer
#: defines is a capability, and ``provides``/``requires`` are what register it.
class ChatTransport(Protocol):
    async def chat(self, messages): ...


class Loop(Protocol):
    async def run(self, ctx, session) -> None: ...


class Transport(Plugin):
    """Declares ``ChatTransport`` as "t" and nothing more -- the static resolver
    reads only the declaration. The runtime tests subclass it to add a traced
    setup and teardown, so the declaration itself exists exactly once."""

    provides = ((ChatTransport, "t"),)


class NeedsTransport(Plugin):
    provides = ((Loop, "l"),)
    requires = (ChatTransport,)


@asynccontextmanager
async def assembly(plan, *, bus=None, config=None):
    """A live task group, context and assembler, yielded as ``(ctx, asm)``;
    cancelled on the way out.

    The cancel is the point: several plugins here register background tasks that
    never finish, and without it the task group would hang on exit. Assertions
    belong inside the block, where the fixtures are still alive.

    Pass ``bus`` to run one alongside; a test that subscribes needs it, and this
    is the only place the wiring lives. Pass ``config`` for the snapshot the
    context keeps beside the plan -- the same one the plan was solved with,
    through ``plan_of(..., config=...)``: a plugin reads its section off the
    plan's tables, so a config the plan never saw hands it nothing.
    """
    async with anyio.create_task_group() as tg:
        ctx = RealContext(plan=plan, config=config or AppConfig(), bus=bus, task_group=tg)
        asm = Assembler(ctx, plan)
        try:
            if bus is None:
                yield ctx, asm
            else:
                async with bus:
                    yield ctx, asm
        finally:
            tg.cancel_scope.cancel()


def write_credentials(coco_home, **pairs: str) -> None:
    """Write credentials.yaml with the given name/value pairs."""
    write_yaml(coco_home / "credentials.yaml", pairs)


class RecordingFront:
    """A ChatApp stand-in the two render tests share: ``call_from_thread``
    records the (method name, args) pairs ``ChatUI._to_app`` crosses onto the
    app thread, and every front method it can name is a no-op. The recording
    lives at the thread seam, so the log is the crossing order."""

    def __init__(self, **init: object) -> None:
        self.init = init
        self.log: list[tuple[str, tuple[object, ...]]] = []

    def call_from_thread(self, fn: Callable[..., Any], *args: object) -> None:
        self.log.append((getattr(fn, "__name__", "?"), args))
        fn(*args)

    def turn_started(self) -> None: ...

    def tool_started(self, tool: str) -> None: ...

    def tool_finished(self) -> None: ...

    def turn_finished(self) -> None: ...

    def show_user(self, text: str) -> None: ...

    def show_assistant(self, text: str) -> None: ...

    def show_tool(self, detail: Mapping[str, str], view: object = None) -> None:
        """The view rides the crossing beside its event: ``call_from_thread``
        records the ``(detail, view)`` pair the front resolved."""

    def show_notice(self, text: str) -> None: ...

    def show_review(self, text: str) -> None: ...

    def show_model(self, selection: str | None) -> None: ...

    def set_review(self, enabled: bool) -> None: ...

    def show_reasoning(self, text: str) -> None: ...

    def show_delta(self, text: str) -> None: ...

    def finish_assistant(self, reply: str) -> None: ...

    def show_usage(self, detail: Mapping[str, str]) -> None: ...

    def set_model_labels(self, labels: object) -> None: ...

    def show_panel(self, name: str, view: object) -> None: ...

    def close_panel(self) -> None: ...

    def exit(self) -> None: ...
