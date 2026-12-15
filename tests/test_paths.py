"""Where coco keeps its files, on every platform it claims to support.

The point of this file is that the platform behaviour is *tested*, not asserted in
prose. ``core.paths`` delegates to ``platformdirs``, which binds to the running
platform at import; the module looks its resolver up by name precisely so these
tests can stand in another platform and check the result.

All three platforms run the real ``platformdirs`` implementation. Windows needs
one stub -- its folder lookup goes through ctypes -- but the class itself
instantiates fine here, so its actual rules (where the config root lands; the
author name nests unless suppressed) are exercised rather than copied by hand.
"""

from pathlib import Path

import platformdirs.windows
import pytest
from coco.api.config import PathsConfig
from coco.core import paths
from conftest import set_home
from platformdirs.macos import MacOS
from platformdirs.unix import Unix

WIN_BASE = r"C:\Users\someone"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No COCO_* or XDG_* leaking in from the developer's shell.

    Autouse on purpose: every test in this file resolves a path, and a test that
    silently inherited a stray ``COCO_CONFIG_HOME`` would pass while checking
    nothing. The one that forgets to opt in is the one that would be wrong.
    """
    for var in (
        "COCO_CONFIG_HOME",
        "COCO_STATE_HOME",
        "COCO_DATA_HOME",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
        "XDG_DATA_HOME",
    ):
        monkeypatch.delenv(var, raising=False)


def use_platform(monkeypatch, cls) -> None:
    """Resolve paths as if running on ``cls``. ``paths`` looks the name up per
    call, so swapping the name is the whole mechanism."""
    monkeypatch.setattr(paths, "PlatformDirs", cls)


@pytest.fixture
def windows(monkeypatch):
    """The real Windows resolver, with its folder lookup stubbed.

    ``get_win_folder`` is the only part that needs Win32; everything coco cares
    about -- where the config root lands, that the author name nests unless
    suppressed -- is real library behaviour.
    """
    monkeypatch.setattr(platformdirs.windows, "get_win_folder", lambda _name: WIN_BASE)

    def install() -> type:
        use_platform(monkeypatch, platformdirs.windows.Windows)
        return platformdirs.windows.Windows

    return install


# --- the flag coco passes, checked by its effect ----------------------------


def test_the_author_name_is_suppressed_on_windows(windows):
    """``appauthor=False`` is load-bearing on Windows only, and nothing on Linux
    would notice if it were dropped: the default nests the name twice.

    Checked through ``paths``, not by inspecting the constructor call, so this
    fails if either coco stops passing the flag or the library changes what the
    flag does.
    """
    Windows = windows()

    assert str(Windows(appname=paths.APP_NAME).user_config_dir).replace("\\", "/") == "C:/Users/someone/coco/coco"
    assert str(paths.config_home()).replace("\\", "/") == "C:/Users/someone/coco"


# --- unix -------------------------------------------------------------------


def test_unix_honours_the_xdg_variables(monkeypatch):
    """The behaviour this module is named for: a Unix user who set
    ``XDG_CONFIG_HOME`` gets that directory, not ``~/.config``."""
    use_platform(monkeypatch, Unix)
    monkeypatch.setenv("XDG_CONFIG_HOME", "/x/config")

    assert paths.config_home() == Path("/x/config/coco")


# --- macOS ------------------------------------------------------------------


def test_macos_resolves_config_to_application_support(monkeypatch):
    """A tested fact, not a remark: on macOS the config root is Application
    Support, not ``~/.config`` -- following the platform convention is why coco
    does not spell ``~/.config`` by hand."""
    use_platform(monkeypatch, MacOS)
    set_home(monkeypatch, "/Users/someone")

    assert paths.config_home() == Path("/Users/someone/Library/Application Support/coco")


# --- windows ----------------------------------------------------------------


def test_windows_derived_files_come_from_the_platform_root(windows):
    """Nothing assumes a Unix-shaped layout: whatever root the platform hands
    back, the derived files hang off it."""
    windows()

    root = paths.config_home()
    assert root == Path(f"{WIN_BASE}/coco")

    assert paths.config_file() == root / "config.yaml"
    assert paths.profiles_dir() == root / "profiles"
    assert paths.credentials_file() == root / "credentials.yaml"
    assert paths.state_file() == paths.state_home() / "state.yaml"


# --- precedence between the two override layers -----------------------------


def test_the_coco_overrides_win_over_the_xdg_ones(monkeypatch):
    """``COCO_*`` is the innermost lever: it beats the platform default, so a
    container can pin the tree even when XDG is set."""
    use_platform(monkeypatch, Unix)
    monkeypatch.setenv("XDG_CONFIG_HOME", "/x/config")
    monkeypatch.setenv("COCO_CONFIG_HOME", "/tmp/relocated")

    assert paths.config_home() == Path("/tmp/relocated")
    assert paths.profiles_dir() == Path("/tmp/relocated/profiles")


def test_the_project_config_ignores_both_override_layers(monkeypatch):
    """Project config travels with the repository, so neither override may move
    it -- otherwise one checkout would resolve differently on two machines.

    The setters are the point even though ``project_config_file`` reads no
    environment: this is a decoupling guard. Route it through ``config_home()``
    later -- a plausible-looking simplification -- and this fails.
    """
    monkeypatch.setenv("COCO_CONFIG_HOME", "/tmp/relocated")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/x/config")

    assert paths.project_config_file() == Path(f".{paths.APP_NAME}") / "config.yaml"
    assert not paths.project_config_file().is_absolute()


def test_the_state_home_honours_its_override(monkeypatch):
    """COCO_STATE_HOME wins over everything: the front's memory lands there."""
    monkeypatch.setenv("COCO_STATE_HOME", "/somewhere/state")
    monkeypatch.setenv("COCO_CONFIG_HOME", "/somewhere/config")

    assert paths.state_home() == Path("/somewhere/state")
    assert paths.state_file() == Path("/somewhere/state/state.yaml")


def test_the_state_home_sits_beside_an_explicit_config_home(monkeypatch):
    """A relocated configuration keeps its state beside it, so a hermetic run
    never reaches the real user's state root."""
    monkeypatch.delenv("COCO_STATE_HOME", raising=False)
    monkeypatch.setenv("COCO_CONFIG_HOME", "/somewhere/config")

    assert paths.state_home() == Path("/somewhere/config")
    assert paths.state_file() == Path("/somewhere/config/state.yaml")


# --- the declared homes: environment, then config, then the default ------------


def test_the_state_home_ranks_environment_config_then_default(monkeypatch):
    """Three tiers, first match wins: ``COCO_STATE_HOME``, the config's
    ``core.paths.state``, the default. The no-arg call skips the config tier,
    which is what the core's own files read before any configuration exists."""
    use_platform(monkeypatch, Unix)
    monkeypatch.setenv("XDG_STATE_HOME", "/x/state")
    declared = PathsConfig(state="/configured/state")

    assert paths.state_home() == Path("/x/state/coco"), "no config handed in"
    assert paths.state_home(PathsConfig()) == Path("/x/state/coco"), "empty means default"
    assert paths.state_home(declared) == Path("/configured/state")

    monkeypatch.setenv("COCO_STATE_HOME", "/env/state")
    assert paths.state_home(declared) == Path("/env/state"), "the environment wins over the config"


def test_the_data_home_ranks_environment_config_then_default(monkeypatch):
    use_platform(monkeypatch, Unix)
    monkeypatch.setenv("XDG_DATA_HOME", "/x/data")
    declared = PathsConfig(data="/configured/data")

    assert paths.data_home() == Path("/x/data/coco")
    assert paths.data_home(PathsConfig()) == Path("/x/data/coco")
    assert paths.data_home(declared) == Path("/configured/data")

    monkeypatch.setenv("COCO_DATA_HOME", "/env/data")
    assert paths.data_home(declared) == Path("/env/data")


def test_the_declared_homes_default_to_the_platform_directories(monkeypatch):
    """Nothing set anywhere: platformdirs names both homes, and a declared but
    empty section changes nothing about that."""
    use_platform(monkeypatch, Unix)
    set_home(monkeypatch, "/home/someone")

    assert paths.state_home(PathsConfig()) == Path("/home/someone/.local/state/coco")
    assert paths.data_home(PathsConfig()) == Path("/home/someone/.local/share/coco")


def test_a_tilde_in_a_declared_home_expands(monkeypatch):
    """A configured home is written the way a user writes it in a config file:
    ``~/...`` resolves against the home directory."""
    use_platform(monkeypatch, Unix)
    set_home(monkeypatch, "/home/someone")

    assert paths.state_home(PathsConfig(state="~/mystate")) == Path("/home/someone/mystate")
    assert paths.data_home(PathsConfig(data="~/mydata")) == Path("/home/someone/mydata")


def test_a_declared_state_home_outranks_the_config_home_colocation(monkeypatch):
    """The colocation is a default, not a lever of its own: a config that
    names a state home is the more specific ask, and is honored even under a
    relocated ``COCO_CONFIG_HOME``. The dedicated variable still wins."""
    monkeypatch.setenv("COCO_CONFIG_HOME", "/somewhere/config")

    assert paths.state_home() == Path("/somewhere/config"), "no declaration: colocated"
    assert paths.state_home(PathsConfig(state="/declared")) == Path("/declared")

    monkeypatch.setenv("COCO_STATE_HOME", "/env/state")
    assert paths.state_home(PathsConfig(state="/declared")) == Path("/env/state")


def test_the_data_home_never_colocates_with_the_config_home(monkeypatch):
    """Only state follows the configuration: the data home has no colocation,
    the same rule coco-sessions reads on its own."""
    use_platform(monkeypatch, Unix)
    monkeypatch.setenv("XDG_DATA_HOME", "/x/data")
    monkeypatch.setenv("COCO_CONFIG_HOME", "/somewhere/config")

    assert paths.data_home() == Path("/x/data/coco")
