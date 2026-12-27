"""The terminal front's resolved theme: semantic tones, app palette and syntax.

A theme is a small immutable value. The terminal front resolves one name from
``dark`` / ``light`` / ``system`` or a custom YAML file under
``<config home>/themes/*.yaml``, and every renderer reads its styles from it.
``system`` follows Textual's starting theme (``TEXTUAL_THEME``) or the
terminal's ``COLORFGBG`` background report, defaulting to dark.

A custom theme file carries the six semantic tones and a syntax theme::

    tones:
      neutral: ""
      accent: cyan
      success: green
      warning: yellow
      error: red
      muted: dim
    syntax: mono_dark

Tone values are Rich style strings; the syntax value names a Pygments style
(or Rich's ``ansi_dark`` / ``ansi_light``). The Textual app palette is derived
from the tones and the syntax light/dark base. An invalid file is reported
once and ignored.

With ``NO_COLOR`` or a console without colour the resolved theme is plain: the
semantic words and labels stay, while colour styles are dropped.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from coco.api.errors import CocoError
from coco.core.paths import config_home
from coco.core.yaml import read_yaml
from rich.default_styles import DEFAULT_STYLES
from rich.errors import StyleSyntaxError
from rich.markdown import Markdown
from rich.syntax import ANSISyntaxTheme, RICH_SYNTAX_THEMES, SyntaxTheme
from rich.style import Style
from rich.theme import Theme as RichTheme
from textual.color import Color, ColorParseError

#: The semantic tones every theme maps.
TONES: tuple[str, ...] = ("neutral", "accent", "success", "warning", "error", "muted")

#: The built-in preference names; custom files are added to these.
BUILTIN_NAMES: tuple[str, ...] = ("dark", "light", "system")

#: The name used when no theme is remembered: follow the terminal background.
DEFAULT_NAME = "system"

#: The tones that must carry a foreground colour in a custom file.
_COLOURED_TONES = ("accent", "success", "warning", "error")

#: A plain syntax theme: no token colours at all.
PLAIN_SYNTAX = ANSISyntaxTheme({})

#: The Textual theme names used in plain (no colour) mode.
PLAIN_TEXTUAL = {True: "ansi-dark", False: "ansi-light"}

#: Rich's Markdown default styles turned off for plain mode.
_PLAIN_MARKDOWN_THEME = RichTheme(
    {key: "none" for key in DEFAULT_STYLES if key.startswith("markdown.")}
)


class ThemeError(ValueError):
    """An unknown theme name or an invalid custom theme file."""


@dataclass(frozen=True, slots=True)
class Theme:
    """One resolved terminal theme."""

    name: str
    tones: Mapping[str, str]
    surface: str
    panel: str
    primary: str
    accent: str
    text_muted: str
    syntax: str
    dark: bool = True
    plain: bool = False

    def tone(self, tone: str, fallback: str = "") -> str:
        """The Rich style for one semantic tone; unknown tones keep the fallback."""
        return self.tones.get(tone, fallback)

    def with_attrs(self, tone: str, *attributes: str) -> str:
        """A tone style with extra attributes such as ``italic``."""
        if self.plain:
            return ""
        parts = [self.tone(tone), *attributes]
        return " ".join(part for part in parts if part)

    @property
    def emphasis(self) -> str:
        """The style for headings and titles (an attribute, never a colour)."""
        return "" if self.plain else "bold"


_DARK_TONES: Mapping[str, str] = MappingProxyType(
    {
        "neutral": "",
        "accent": "cyan",
        "success": "green",
        "warning": "yellow",
        "error": "red",
        "muted": "dim",
    }
)
_LIGHT_TONES: Mapping[str, str] = MappingProxyType(
    {
        "neutral": "",
        "accent": "#2F6FDE",
        "success": "#1F8A5B",
        "warning": "#9A6A00",
        "error": "#C43D48",
        "muted": "#4C5666",
    }
)
_PLAIN_TONES: Mapping[str, str] = MappingProxyType(
    {
        "neutral": "",
        "accent": "",
        "success": "",
        "warning": "",
        "error": "",
        "muted": "",
    }
)

DARK = Theme(
    name="dark",
    tones=_DARK_TONES,
    surface="#1E1E1E",
    panel="#242F38",
    primary="#0178D4",
    accent="#FEA62B",
    text_muted="auto 60%",
    syntax="ansi_dark",
    dark=True,
)
LIGHT = Theme(
    name="light",
    tones=_LIGHT_TONES,
    surface="#F4F6FA",
    panel="#E3E8EF",
    primary="#1F5FBF",
    accent="#2F6FDE",
    text_muted="auto 60%",
    syntax="ansi_light",
    dark=False,
)
BUILTIN_THEMES: Mapping[str, Theme] = MappingProxyType({"dark": DARK, "light": LIGHT})

#: The renderer default when no theme is supplied: the historical dark palette.
DEFAULT_THEME = DARK

#: The plain (no colour) variant of the historical dark default.
PLAIN_DARK = replace(
    DARK,
    tones=_PLAIN_TONES,
    surface="ansi_default",
    panel="ansi_default",
    primary="ansi_default",
    accent="ansi_default",
    text_muted="ansi_default",
    plain=True,
)


def colours_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether colour output is wanted: false under ``NO_COLOR`` or a dumb terminal."""
    environ = os.environ if env is None else env
    if environ.get("NO_COLOR", ""):
        return False
    return environ.get("TERM", "").lower() not in ("dumb", "unknown")


def default_theme() -> Theme:
    """The renderer foreground theme: plain when colour output is switched off."""
    return DEFAULT_THEME if colours_enabled() else PLAIN_DARK


def available_names(custom: Mapping[str, Theme] | None = None) -> tuple[str, ...]:
    """Every selectable theme name: the built-ins, then custom files."""
    extra = sorted(name for name in (custom or {}) if name not in BUILTIN_NAMES)
    return ("dark", "light", "system", *extra)


def detect_dark(env: Mapping[str, str] | None = None) -> bool:
    """Whether the terminal reports a dark background.

    Textual's own light/dark signal is its starting theme: ``TEXTUAL_THEME``
    naming a built-in light or dark theme. Failing that, ``COLORFGBG`` (the
    terminal's ``foreground;background`` report, ANSI indices) is read; the
    default is dark.
    """
    environ = os.environ if env is None else env
    from textual.theme import BUILTIN_THEMES as TEXTUAL_THEMES

    named = environ.get("TEXTUAL_THEME")
    if named and named in TEXTUAL_THEMES:
        return bool(TEXTUAL_THEMES[named].dark)
    fgbg = environ.get("COLORFGBG", "")
    if fgbg:
        parts = fgbg.split(";")
        background = parts[-1].strip()
        if background.isdigit():
            index = int(background)
            if 0 <= index <= 15:
                return not (index == 7 or 9 <= index <= 15)
    return True


def resolve_theme(
    name: str,
    *,
    custom: Mapping[str, Theme] | None = None,
    detected: str | None = None,
    plain: bool = False,
) -> Theme:
    """Resolve a theme preference name into a concrete theme.

    ``system`` maps to ``light`` or ``dark``: ``detected`` overrides the
    environment probe when supplied. ``plain`` strips colour styles while
    keeping attributes and the semantic words.
    """
    themes = custom or {}
    if name in BUILTIN_THEMES:
        base = BUILTIN_THEMES[name]
    elif name == "system":
        mode = detected if detected in ("dark", "light") else ("dark" if detect_dark() else "light")
        base = BUILTIN_THEMES[mode]
    elif name in themes:
        base = themes[name]
    else:
        raise ThemeError(
            f"unknown theme {name!r}; available: {', '.join(available_names(themes))}"
        )
    if plain:
        return replace(base, **_plain_fields())
    return base


def _plain_fields() -> dict[str, Any]:
    return {
        "tones": _PLAIN_TONES,
        "surface": "ansi_default",
        "panel": "ansi_default",
        "primary": "ansi_default",
        "accent": "ansi_default",
        "text_muted": "ansi_default",
        "plain": True,
    }


def syntax_for(theme: Theme) -> str | SyntaxTheme:
    """The syntax theme handed to Rich ``Syntax`` and Markdown code blocks."""
    return PLAIN_SYNTAX if theme.plain else theme.syntax


def markdown_renderable(markup: str, theme: Theme) -> Markdown:
    """A Rich Markdown renderable using the theme's syntax style.

    In plain mode Rich's default Markdown styles are switched off for this
    render so inline code and headings emit no colour.
    """
    code_theme = cast(Any, syntax_for(theme))
    if theme.plain:
        return _PlainMarkdown(markup, code_theme=code_theme)
    return Markdown(markup, code_theme=code_theme)


class _PlainMarkdown(Markdown):
    def __rich_console__(self, console: Any, options: Any) -> Any:
        with console.use_theme(_PLAIN_MARKDOWN_THEME):
            yield from super().__rich_console__(console, options)


def load_custom_themes(
    directory: Path | None = None,
) -> tuple[dict[str, Theme], tuple[str, ...]]:
    """Load custom theme files named ``*.yaml``; bad files are reported once.

    The default directory is ``<config home>/themes``. A missing directory is
    no themes; each invalid file costs one problem line and is ignored.
    """
    root = directory if directory is not None else config_home() / "themes"
    themes: dict[str, Theme] = {}
    problems: list[str] = []
    if not root.is_dir():
        return themes, ()
    for path in sorted(root.glob("*.yaml")):
        name = path.stem
        try:
            raw = read_yaml(path, what="theme")
            themes[name] = _custom_theme(name, raw)
        except (CocoError, OSError) as exc:
            problems.append(f"cannot read theme {name!r}: {exc}")
        except ThemeError as exc:
            problems.append(f"theme {name!r}: {exc}")
    return themes, tuple(problems)


def _custom_theme(name: str, raw: Any) -> Theme:
    if name in BUILTIN_NAMES:
        raise ThemeError(f"{name!r} is a built-in theme name")
    if not isinstance(raw, Mapping):
        raise ThemeError("the file must be a table with tones and syntax")
    unknown = sorted(set(raw) - {"tones", "syntax", "surface"})
    if unknown:
        raise ThemeError(f"unknown key {unknown[0]!r}")
    raw_tones = raw.get("tones")
    if not isinstance(raw_tones, Mapping):
        raise ThemeError("tones must be a table of semantic tone -> Rich style")
    missing = [tone for tone in TONES if tone not in raw_tones]
    if missing:
        raise ThemeError(f"tones is missing {missing[0]!r}")
    extra = sorted(str(key) for key in raw_tones if str(key) not in TONES)
    if extra:
        raise ThemeError(f"unknown tone {extra[0]!r}")
    tones: dict[str, str] = {}
    for tone in TONES:
        value = raw_tones[tone]
        if not isinstance(value, str):
            raise ThemeError(f"tones.{tone} must be a Rich style string")
        if tone != "neutral" and not value.strip():
            raise ThemeError(f"tones.{tone} must not be empty")
        try:
            parsed = Style.parse(value)
        except StyleSyntaxError as exc:
            raise ThemeError(f"tones.{tone} is not a Rich style: {exc}") from None
        if tone in _COLOURED_TONES and parsed.color is None:
            raise ThemeError(f"tones.{tone} must name a colour")
        tones[tone] = value
    syntax = raw.get("syntax")
    if not isinstance(syntax, str) or not syntax.strip():
        raise ThemeError("syntax must be a Pygments style name")
    syntax = syntax.strip()
    dark = _syntax_dark(syntax)
    base = DARK if dark else LIGHT
    accent = _style_hex(tones["accent"]) or base.accent
    muted = _style_hex(tones["muted"]) or base.text_muted
    surface = raw.get("surface", base.surface)
    if not isinstance(surface, str) or not surface.strip():
        raise ThemeError("surface must be a colour")
    try:
        Color.parse(surface)
    except ColorParseError:
        raise ThemeError(f"surface {surface!r} is not a colour") from None
    return Theme(
        name=name,
        tones=MappingProxyType(tones),
        surface=surface,
        panel=_shade(surface),
        primary=accent,
        accent=accent,
        text_muted=muted,
        syntax=syntax,
        dark=dark,
    )


def _shade(surface: str) -> str:
    """A panel shade of the surface: one step towards the text colour."""
    try:
        colour = Color.parse(surface)
    except ColorParseError:
        return surface
    target = Color.parse("#000000" if colour.brightness > 0.5 else "#FFFFFF")
    return colour.blend(target, 0.06).hex


def _syntax_dark(name: str) -> bool:
    """Validate a syntax theme name and answer whether its background is dark."""
    if name in RICH_SYNTAX_THEMES:
        return name == "ansi_dark"
    try:
        from pygments.styles import get_style_by_name
        from pygments.util import ClassNotFound
    except ImportError as exc:  # pragma: no cover - Rich ships with Pygments
        raise ThemeError(f"syntax {name!r} cannot be validated: {exc}") from None
    try:
        style = get_style_by_name(name)
    except ClassNotFound:
        raise ThemeError(f"unknown syntax theme {name!r}") from None
    return _is_dark_hex(style.background_color)


def _is_dark_hex(value: str) -> bool:
    digits = value.lstrip("#")
    if len(digits) == 3:
        digits = "".join(char * 2 for char in digits)
    if len(digits) < 6:
        return True
    try:
        red, green, blue = (int(digits[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return True
    return 0.299 * red + 0.587 * green + 0.114 * blue < 128


def _style_hex(value: str) -> str | None:
    """The foreground colour of a Rich style as a hex string, when it has one."""
    try:
        style = Style.parse(value)
    except StyleSyntaxError:
        return None
    if style.color is None:
        return None
    try:
        triplet = style.color.get_truecolor()
    except Exception:
        return None
    return f"#{triplet.red:02X}{triplet.green:02X}{triplet.blue:02X}"


__all__ = [
    "BUILTIN_NAMES",
    "BUILTIN_THEMES",
    "DARK",
    "DEFAULT_NAME",
    "DEFAULT_THEME",
    "LIGHT",
    "PLAIN_DARK",
    "PLAIN_SYNTAX",
    "TONES",
    "Theme",
    "ThemeError",
    "available_names",
    "colours_enabled",
    "default_theme",
    "detect_dark",
    "load_custom_themes",
    "markdown_renderable",
    "resolve_theme",
    "syntax_for",
]
