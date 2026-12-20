"""``coco gui``: open the Flet session workbench over a runtime host."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Any, NoReturn

import typer
from coco.flet import config as gui_config
from coco.flet import i18n as gui_i18n
from coco.flet import keys as gui_keys

PROFILE = typer.Option("agent", "--profile", "-p", help="Profile name; overrides config.")
NEW = typer.Option(False, "--new", help="Start a new session instead of resuming the latest.")
RESUME = typer.Option(None, "--resume", help="Resume a saved session by id prefix.")
MODEL = typer.Option(None, "--model", help="provider/model to select at startup.")
EPHEMERAL = typer.Option(
    False, "--ephemeral", help="Keep the conversation in memory; do not read or write sessions."
)
RUNTIME = typer.Option(
    None,
    "--runtime",
    help="Runtime host mode: local (default) or process; overrides gui.yaml.",
)

NEEDS_DESKTOP = (
    "the Flet desktop runtime is not installed; install the `desktop` extra "
    "(for example `uv sync --extra desktop` or `pip install 'coco-flet[desktop]'`)"
)


def register(app: typer.Typer) -> None:
    app.command(name="gui")(gui)


def _fail(message: str) -> NoReturn:
    typer.echo(f"coco: {message}", err=True)
    raise typer.Exit(1)


def _has_desktop() -> bool:
    return importlib.util.find_spec("flet_desktop") is not None


def _fcitx_process_running() -> bool:
    """Whether an fcitx/fcitx5 process is alive on this Linux host."""
    proc = Path("/proc")
    if not proc.is_dir():
        return False
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        name = comm.strip().lower()
        if name in ("fcitx", "fcitx5") or name.startswith("fcitx5"):
            return True
    return False


def _fcitx_available() -> bool:
    """Probe for a usable fcitx input method on this machine."""
    if sys.platform != "linux":
        return False
    if not (shutil.which("fcitx5") or shutil.which("fcitx")):
        return False
    return _fcitx_process_running()


def _session_bus_socket() -> Path | None:
    """Path to the user's DBus session socket when one exists."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:
        return None
    bus = Path(runtime) / "bus"
    try:
        return bus if bus.is_socket() else None
    except OSError:
        return None


def _ensure_session_bus() -> bool:
    """Repair a missing or disabled session bus address for the fcitx module.

    The GTK fcitx immodule talks to fcitx5 over the session bus.  Launchers
    that export a sentinel such as ``disabled:`` would otherwise leave GTK
    unable to load any input method even though the fcitx process is running.
    """
    address = os.environ.get("DBUS_SESSION_BUS_ADDRESS", "").strip()
    if address and address != "disabled:":
        return False
    bus = _session_bus_socket()
    if bus is None:
        return False
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus.as_posix()}"
    return True


def configure_input_method() -> bool:
    """Default the GUI launch environment to fcitx when it is available.

    Existing GTK/Qt/XMODIFIERS settings are respected; only unset variables
    are filled in, so an explicit ibus or other input-method choice wins.
    """
    if not _fcitx_available():
        return False
    changed = _ensure_session_bus()
    for name, value in (
        ("GTK_IM_MODULE", "fcitx"),
        ("QT_IM_MODULE", "fcitx"),
        ("XMODIFIERS", "@im=fcitx"),
        ("SDL_IM_MODULE", "fcitx"),
    ):
        if not os.environ.get(name):
            os.environ[name] = value
            changed = True
    return changed


def gui(
    profile: str = PROFILE,
    new: bool = NEW,
    resume: str | None = RESUME,
    model: str | None = MODEL,
    runtime: str | None = RUNTIME,
    ephemeral: bool = EPHEMERAL,
) -> None:
    """Open the Flet session workbench for a local or process runtime host."""
    try:
        import flet as ft
    except ImportError:
        _fail("Flet is not installed; install `coco-flet` with its desktop extra")
    if not _has_desktop():
        _fail(NEEDS_DESKTOP)
    # Import the Flet-backed modules only after the dependency guard above:
    # registering ``coco gui`` on the core CLI must not import flet.
    from coco.flet.controller import FrontController, LaunchOptions
    from coco.flet.projects import ProjectRegistry

    settings, problems = gui_config.load()
    gui_i18n.set_language(settings.language)
    chords, key_problems = gui_keys.load()
    mode = runtime if runtime is not None else settings.runtime
    if mode not in gui_config.RUNTIMES:
        _fail(f"--runtime must be one of {', '.join(gui_config.RUNTIMES)}")

    registry = ProjectRegistry.load(initial_root=Path.cwd(), profile=profile)
    initial = registry.first()
    launch = LaunchOptions(
        project=initial.to_ref(profile=profile),
        profile=profile,
        new=new,
        resume=resume,
        model=model,
        runtime=mode,
        resume_latest=False,
        ephemeral=ephemeral,
    )
    controller = FrontController(
        config=settings,
        chords=chords,
        registry=registry,
        launch=launch,
    )
    apps: list[Any] = []

    async def flet_main(page: Any) -> None:
        from coco.flet.app import FletApp

        app = FletApp(
            page,
            controller,
            config=settings,
            chords=chords,
            notices=(*problems, *key_problems),
        )
        apps.append(app)
        await app.mount()
        await app.boot()

    configure_input_method()
    try:
        ft.run(flet_main)
    finally:
        # Window close normally closes the controller; this is the safety net
        # for a page that ends without dispatching the close event (including
        # daemon child teardown in process mode).
        if not controller.closed:
            with contextlib.suppress(Exception):
                asyncio.run(controller.close())

    app = apps[0] if apps else None
    if app is not None and app.boot_error:
        _fail(app.boot_error)
    if controller.error and not controller.runtime_order:
        _fail(controller.error)


__all__ = [
    "NEEDS_DESKTOP",
    "RUNTIME",
    "configure_input_method",
    "gui",
    "register",
]
