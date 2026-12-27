"""Terminal theme resolution, switching, persistence, custom files and NO_COLOR."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console
from textual.widgets import Static
from typer.testing import CliRunner

from coco.agent import state
from coco.agent.bridge import Bridge
from coco.agent.tui import ChatApp
from coco.agent.tui_render import plain_text, render_body, render_status, tone_style
from coco.agent.presentation import ProjectedView
from coco.agent.tui_theme import (
    DARK,
    LIGHT,
    ThemeError,
    colours_enabled,
    detect_dark,
    load_custom_themes,
    resolve_theme,
)
from coco.core.paths import state_file
from coco.core.yaml import read_yaml, write_yaml

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


runner = CliRunner()


def _custom(home: Path, name: str, body: dict) -> None:
    directory = home / "themes"
    directory.mkdir(parents=True, exist_ok=True)
    write_yaml(directory / f"{name}.yaml", body)


def _tones(**overrides: str) -> dict[str, str]:
    tones = {
        "neutral": "",
        "accent": "#1188AA",
        "success": "green",
        "warning": "yellow",
        "error": "red",
        "muted": "dim",
    }
    tones.update(overrides)
    return tones


def test_resolve_builtins_system_and_custom(coco_home):
    assert resolve_theme("dark") == DARK
    assert resolve_theme("light") == LIGHT
    assert resolve_theme("dark").tone("accent") != resolve_theme("light").tone("accent")
    assert resolve_theme("system", detected="light") == LIGHT
    assert resolve_theme("system", detected="dark") == DARK
    assert detect_dark({"TEXTUAL_THEME": "textual-light"}) is False
    assert detect_dark({"COLORFGBG": "0;15"}) is False
    assert detect_dark({}) is True

    _custom(coco_home, "ocean", {"tones": _tones(), "syntax": "github-dark", "surface": "#101820"})
    themes, problems = load_custom_themes()
    assert problems == () and list(themes) == ["ocean"]
    ocean = resolve_theme("ocean", custom=themes)
    assert ocean.tone("accent") == "#1188AA"
    assert ocean.syntax == "github-dark"
    assert ocean.surface == "#101820"
    with pytest.raises(ThemeError):
        resolve_theme("nope", custom=themes)


def test_system_resolution_follows_the_environment(monkeypatch):
    monkeypatch.delenv("TEXTUAL_THEME", raising=False)
    monkeypatch.delenv("COLORFGBG", raising=False)
    assert resolve_theme("system") == DARK
    monkeypatch.setenv("COLORFGBG", "0;15")
    assert resolve_theme("system") == LIGHT
    monkeypatch.delenv("COLORFGBG", raising=False)
    monkeypatch.setenv("TEXTUAL_THEME", "textual-light")
    assert resolve_theme("system") == LIGHT
    monkeypatch.setenv("TEXTUAL_THEME", "textual-dark")
    assert resolve_theme("system") == DARK


def test_invalid_custom_files_are_reported_once_and_ignored(coco_home):
    directory = coco_home / "themes"
    directory.mkdir()
    (directory / "broken.yaml").write_text("tones: [not a mapping\n", encoding="utf-8")
    _custom(coco_home, "incomplete", {"tones": {"accent": "cyan"}, "syntax": "ansi_dark"})
    _custom(coco_home, "badsyntax", {"tones": _tones(), "syntax": "no-such-style"})
    _custom(coco_home, "good", {"tones": _tones(), "syntax": "ansi_dark"})

    themes, problems = load_custom_themes()
    assert list(themes) == ["good"]
    assert len(problems) == 3
    assert any("incomplete" in problem for problem in problems)
    assert any("badsyntax" in problem for problem in problems)


def test_renderer_reads_tones_and_syntax_from_the_theme(coco_home):
    assert tone_style("accent", theme=LIGHT) == LIGHT.tone("accent")
    assert tone_style("accent", theme=DARK) == "cyan"
    _custom(coco_home, "ocean", {"tones": _tones(accent="#1188AA"), "syntax": "github-dark"})
    themes, _ = load_custom_themes()
    ocean = resolve_theme("ocean", custom=themes)

    def segment_colour(theme):
        buffer = io.StringIO()
        console = Console(file=buffer, width=60, color_system="truecolor", force_terminal=True)
        console.print(render_body("+a\n-b", "diff", theme=theme)[0])
        console.print(render_body("x = 1", "code", syntax="python", theme=theme)[0])
        return buffer.getvalue()

    assert segment_colour(LIGHT) != segment_colour(DARK)
    assert segment_colour(ocean) != segment_colour(DARK)
    status = ProjectedView(
        kind="p/Status", view="status", surface="status", component="status",
        namespace="", name="n", title="", data={"label": "state", "value": "ok", "tone": "accent"},
    )
    plain = render_status(status, theme=ocean)
    assert plain.style == "#1188AA"


def test_no_color_emits_no_colour_and_keeps_semantic_words(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert colours_enabled() is False
    plain = resolve_theme("light", plain=True)
    assert plain.plain and plain.tone("error") == "" and plain.tone("accent") == ""

    buffer = io.StringIO()
    console = Console(file=buffer, width=60, color_system="truecolor", force_terminal=True)
    console.print(render_body("error failed", "plain", theme=plain)[0])
    console.print(render_body("x = 1", "code", syntax="python", theme=plain)[0])
    output = buffer.getvalue()
    assert "error failed" in output and "x = 1" in output
    assert "\x1b[" not in output


def test_state_theme_persists_beside_model_and_legacy_gui(coco_home):
    state.write_selection("local/fast")
    raw = read_yaml(state_file(), what="state")
    raw["gui"] = {"theme": "light"}
    write_yaml(state_file(), raw)
    state.write_theme("ocean")
    assert state.read_theme() == "ocean"
    assert state.read_selection() == "local/fast"
    after = read_yaml(state_file(), what="state")
    assert after["gui"] == {"theme": "light"}
    state.write_theme(None)
    assert state.read_theme() is None
    assert state.read_selection() == "local/fast"


async def test_theme_command_switches_persists_and_rejects_unknown(coco_home):
    app = ChatApp(Bridge(), theme="dark")
    assert app.theme_name == "dark"
    async with app.run_test() as pilot:
        await pilot.pause()
        app.show_user("hello")
        await pilot.pause()
        assert app.active_theme is DARK
        assert app._transcript_blocks[0].renderable.style == "cyan"
        app._theme_command("light")
        await pilot.pause()
        assert app.theme_name == "light"
        assert state.read_theme() == "light"
        assert app.theme == "coco-light"
        assert app._transcript_blocks[0].renderable.style == LIGHT.tone("accent")
        assert app.query_one("#root").styles.background.rgb == (244, 246, 250)
        assert app.query_one("#status").styles.color is not None
        transcript = app.query_one("#transcript", Static)
        assert "hello" in plain_text(transcript.content)
        app._theme_command("bogus")
        await pilot.pause()
        assert app.theme_name == "light"
        assert state.read_theme() == "light"
        assert "unknown theme 'bogus'" in plain_text(app.query_one("#transcript", Static).content)
        app._theme_command("")
        await pilot.pause()
        assert "theme: light" in plain_text(app.query_one("#transcript", Static).content)


async def test_invalid_custom_theme_is_shown_once_and_front_starts(coco_home):
    directory = coco_home / "themes"
    directory.mkdir()
    (directory / "broken.yaml").write_text("tones: 3\n", encoding="utf-8")
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        await pilot.pause()
        text = plain_text(app.query_one("#transcript", Static).content)
        assert "broken" in text
        assert app.theme_name == "system"


def test_agent_theme_flag_is_one_run_and_validated(coco_home, monkeypatch):
    import typer

    import coco.agent.cli as cli
    from coco.agent.cli import register

    seen: dict = {}

    def fake_launch(profile, **kwargs):
        seen.update(profile=profile, **kwargs)

    monkeypatch.setattr(cli, "_launch", fake_launch)
    monkeypatch.setattr(
        cli,
        "sys",
        type("S", (), {"stdin": type("T", (), {"isatty": staticmethod(lambda: True)})(), "stdout": type("T", (), {"isatty": staticmethod(lambda: True)})()})(),
    )
    chat_app = typer.Typer()
    register(chat_app)

    result = runner.invoke(chat_app, ["agent", "--theme", "light"])
    assert result.exit_code == 0, result.output
    assert seen["theme"] == "light"
    assert state.read_theme() is None

    bad = runner.invoke(chat_app, ["agent", "--theme", "nope"])
    assert bad.exit_code == 2
    assert "unknown theme" in bad.stderr

