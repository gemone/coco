"""The GUI's own settings: ``gui.yaml`` overlaid by runtime state preferences.

Shared settings (``status.yaml``, the shared root of ``keymap.yaml``) live in
the agent front kernel; this module only carries what is specific to the
desktop surface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from coco.agent.uiconfig import (
    read_gui_file,
    read_gui_preferences,
    write_gui_preferences,
)
from coco.flet.i18n import DEFAULT_LANGUAGE, LANGUAGE_SETTINGS

THEMES = ("system", "light", "dark")
#: The AB shell's reference surface is dark; explicit "system" follows the
#: platform brightness when requested.
DEFAULT_THEME = "dark"
INSPECTOR_MODES = ("on-change", "manual")
RUNTIMES = ("local", "process")


@dataclass(frozen=True, slots=True)
class GuiConfig:
    """The effective desktop configuration."""

    width: int = 1280
    height: int = 820
    min_width: int = 960
    min_height: int = 640
    theme: str = DEFAULT_THEME
    inspector_open: str = "on-change"
    transcript_max_width: int = 760
    code_theme: str = "auto"
    runtime: str = "local"
    lsp: bool = True
    language: str = DEFAULT_LANGUAGE


def _int(value: object, default: int, name: str, problems: list[str], *, minimum: int = 1) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= minimum:
        return value
    problems.append(f"gui: {name} must be an integer >= {minimum}")
    return default


def _mapping(value: object, name: str, problems: list[str]) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        problems.append(f"gui: {name} must be a table")
        return {}
    return value


def _unknown_keys(
    raw: Mapping[str, Any],
    known: set[str],
    prefix: str,
    problems: list[str],
) -> None:
    problems.extend(
        f"gui: unknown key {prefix}{key}" for key in sorted(set(raw) - known)
    )


def load(path: Path | None = None) -> tuple[GuiConfig, tuple[str, ...]]:
    """Load ``gui.yaml`` then overlay the runtime state preferences.

    Invalid values and unknown keys are reported and ignored; the defaults stay
    in effect. The state section can carry the theme chosen in the menu and the
    last window geometry.
    """
    raw, problems = read_gui_file(path)
    found = list(problems)
    config = GuiConfig()
    if not isinstance(raw, Mapping):
        if raw:
            found.append("gui: the file must be a table")
        raw = {}
    _unknown_keys(
        raw,
        {
            "window",
            "theme",
            "inspector",
            "transcript",
            "code",
            "runtime",
            "lsp",
            "language",
        },
        "",
        found,
    )

    window = _mapping(raw.get("window"), "window", found)
    _unknown_keys(window, {"width", "height", "min_width", "min_height"}, "window.", found)
    width = _int(window.get("width", config.width), config.width, "window.width", found)
    height = _int(window.get("height", config.height), config.height, "window.height", found)
    min_width = _int(window.get("min_width", config.min_width), config.min_width, "window.min_width", found)
    min_height = _int(window.get("min_height", config.min_height), config.min_height, "window.min_height", found)

    theme = raw.get("theme", config.theme)
    if theme not in THEMES:
        found.append(f"gui: theme must be one of {', '.join(THEMES)}")
        theme = config.theme

    inspector = _mapping(raw.get("inspector"), "inspector", found)
    _unknown_keys(inspector, {"open"}, "inspector.", found)
    inspector_open = inspector.get("open", config.inspector_open)
    if inspector_open not in INSPECTOR_MODES:
        found.append(f"gui: inspector.open must be one of {', '.join(INSPECTOR_MODES)}")
        inspector_open = config.inspector_open

    transcript = _mapping(raw.get("transcript"), "transcript", found)
    _unknown_keys(transcript, {"max_width"}, "transcript.", found)
    transcript_width = _int(
        transcript.get("max_width", config.transcript_max_width),
        config.transcript_max_width,
        "transcript.max_width",
        found,
        minimum=320,
    )

    code = _mapping(raw.get("code"), "code", found)
    _unknown_keys(code, {"theme"}, "code.", found)
    code_theme = code.get("theme", config.code_theme)
    if not isinstance(code_theme, str) or not code_theme.strip():
        found.append("gui: code.theme must be a non-empty string")
        code_theme = config.code_theme

    runtime = raw.get("runtime", config.runtime)
    if runtime not in RUNTIMES:
        found.append(f"gui: runtime must be one of {', '.join(RUNTIMES)}")
        runtime = config.runtime

    lsp = raw.get("lsp", config.lsp)
    if not isinstance(lsp, bool):
        found.append("gui: lsp must be true or false")
        lsp = config.lsp

    language = raw.get("language", config.language)
    if language not in LANGUAGE_SETTINGS:
        found.append(f"gui: language must be one of {', '.join(LANGUAGE_SETTINGS)}")
        language = config.language

    config = GuiConfig(
        width=width,
        height=height,
        min_width=min_width,
        min_height=min_height,
        theme=theme,
        inspector_open=inspector_open,
        transcript_max_width=transcript_width,
        code_theme=code_theme,
        runtime=runtime,
        lsp=lsp,
        language=language,
    )

    prefs = read_gui_preferences()
    state_theme = prefs.get("theme")
    if isinstance(state_theme, str) and state_theme in THEMES:
        config = replace(config, theme=state_theme)
    state_language = prefs.get("language")
    if isinstance(state_language, str) and state_language in LANGUAGE_SETTINGS:
        config = replace(config, language=state_language)
    state_window = prefs.get("window")
    if isinstance(state_window, Mapping):
        changes: dict[str, int] = {}
        for key, low in (("width", config.min_width), ("height", config.min_height)):
            value = state_window.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= low:
                changes[key] = value
        if changes:
            config = replace(config, **changes)
    return config, tuple(found)


def remember_theme(theme: str) -> None:
    """Persist the chosen theme in the state file's ``gui`` section."""
    if theme not in THEMES:
        return
    prefs = read_gui_preferences()
    prefs["theme"] = theme
    write_gui_preferences(prefs)


def remember_language(locale: str) -> None:
    """Persist the chosen UI language in the state file's ``gui`` section."""
    if locale not in LANGUAGE_SETTINGS:
        return
    prefs = read_gui_preferences()
    prefs["language"] = locale
    write_gui_preferences(prefs)


def remember_window(width: int, height: int) -> None:
    """Persist the window geometry after a resize."""
    prefs = read_gui_preferences()
    prefs["window"] = {"width": width, "height": height}
    write_gui_preferences(prefs)

def load_workspace_layout(project_key: str) -> dict[str, Any] | None:
    """The saved workspace layout for one project, or None."""
    if not project_key:
        return None
    prefs = read_gui_preferences()
    layouts = prefs.get("workspace_layouts")
    if not isinstance(layouts, Mapping):
        return None
    item = layouts.get(project_key)
    return dict(item) if isinstance(item, Mapping) else None


def remember_workspace_layout(project_key: str, layout: Mapping[str, Any]) -> None:
    """Persist one project's workspace tree, panel docking and sizes."""
    if not project_key:
        return
    prefs = read_gui_preferences()
    raw = prefs.get("workspace_layouts")
    layouts = dict(raw) if isinstance(raw, Mapping) else {}
    layouts[project_key] = dict(layout)
    if len(layouts) > 12:
        layouts = dict(list(layouts.items())[-12:])
    prefs["workspace_layouts"] = layouts
    write_gui_preferences(prefs)


def load_notes() -> dict[str, list[dict[str, Any]]]:
    """Cross-file notes persisted in the state file's ``gui.notes`` section."""
    prefs = read_gui_preferences()
    raw = prefs.get("notes")
    if not isinstance(raw, Mapping):
        return {}
    result: dict[str, list[dict[str, Any]]] = {}
    for path, items in raw.items():
        if not isinstance(path, str) or not isinstance(items, Sequence):
            continue
        rows = [dict(item) for item in items if isinstance(item, Mapping)]
        if rows:
            result[path] = rows
    return result


def remember_notes(
    notes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """Persist cross-file notes without touching other GUI preferences."""
    prefs = read_gui_preferences()
    saved = {
        path: [dict(item) for item in items]
        for path, items in notes.items()
        if items
    }
    if saved:
        prefs["notes"] = saved
    else:
        prefs.pop("notes", None)
    write_gui_preferences(prefs)
