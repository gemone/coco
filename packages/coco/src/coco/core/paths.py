"""Where coco keeps its files.

This module is the only place in coco that knows a directory name. Everything
else asks for what it wants — the config file, the profiles directory, the
credentials file — and gets a ``Path`` back.

Resolution goes through ``platformdirs``: XDG on Unix (so ``XDG_CONFIG_HOME`` and
friends are honoured, as the spec requires), the platform directories on macOS
and Windows. Spelling ``~/.config/coco`` out by hand would be wrong on two of the
three and would ignore a user's XDG settings on the third.

The user-side locations take an environment override, so a test or a container
can relocate them without touching ``$HOME``:

    COCO_CONFIG_HOME   config.yaml, profiles/, credentials.yaml, keymap.yaml, status.yaml
    COCO_STATE_HOME    state.yaml -- kept beside an explicit COCO_CONFIG_HOME

The project config does *not*: it is relative to the working tree and travels
with the repository, so relocating the user's directories must not move it.

Nothing is cached here on purpose: every call re-reads the environment, so a
value set after import is honoured, and a cached default would go stale the
moment something set one.
"""

import os
from pathlib import Path

from platformdirs import PlatformDirs

#: The application name, and the reason `appauthor=False` is passed below: on
#: Windows the default would nest the name twice (``coco\\coco``).
APP_NAME = "coco"


def _dirs() -> PlatformDirs:
    """The platform directory resolver.

    A function rather than a module-level instance on purpose. ``PlatformDirs``
    is aliased to the running platform's class at import, so an instance built at
    import time freezes the platform for the life of the process -- which makes
    the per-platform behaviour untestable, and the per-platform behaviour is the
    whole reason this module exists.
    """
    return PlatformDirs(appname=APP_NAME, appauthor=False)


def _home(env: str, fallback: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser() if value else fallback


def config_home() -> Path:
    """The user's configuration root: ``~/.config/coco`` on Unix."""
    return _home("COCO_CONFIG_HOME", Path(_dirs().user_config_dir))


def state_home() -> Path:
    """The user's state root: ``~/.local/state/coco`` on Unix.

    The front's memory -- the remembered selection and the prompt history --
    is state, not configuration, so it lives in the state root. An explicit
    ``COCO_CONFIG_HOME`` keeps it beside the configuration instead: relocating
    the configuration relocates the memory with it, which is what keeps a
    hermetic run from reaching the real user's state. ``COCO_STATE_HOME``
    overrides both readings.
    """
    override = os.environ.get("COCO_STATE_HOME")
    if override:
        return Path(override).expanduser()
    explicit = os.environ.get("COCO_CONFIG_HOME")
    if explicit:
        return Path(explicit).expanduser()
    return Path(_dirs().user_state_dir)


# --- the files themselves ----------------------------------------------------


def config_file() -> Path:
    return config_home() / "config.yaml"


def profiles_dir() -> Path:
    return config_home() / "profiles"


def credentials_file() -> Path:
    """Secrets live beside the config and are expected to be mode 0600."""
    return config_home() / "credentials.yaml"


def state_file() -> Path:
    """The chat front's remembered state, kept in the state home."""
    return state_home() / "state.yaml"


def history_file() -> Path:
    """The front's per-session prompt history, keyed by session id."""
    return state_home() / "history.yaml"


def keymap_file() -> Path:
    """The terminal front's key overrides, kept apart from configuration."""
    return config_home() / "keymap.yaml"


def status_file() -> Path:
    """The terminal front's status-bar layout, kept apart from configuration."""
    return config_home() / "status.yaml"


def keyfile() -> Path:
    """The machine-local key that decrypts ``enc:`` credential values."""
    return config_home() / ".keyfile"


def project_config_file() -> Path:
    """Project config is relative to the working tree, not to the user's home:
    it travels with the repository."""
    return Path(f".{APP_NAME}") / "config.yaml"
