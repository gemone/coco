"""Shared UI configuration and GUI-specific settings."""

from __future__ import annotations

from coco.agent import keymap, uiconfig
from coco.agent.front_kernel import KernelView
from coco.agent.presentation import ProjectedView
from coco.core.paths import gui_file, keymap_file
from coco.core.yaml import write_yaml
from coco.flet import config as gui_config
from coco.flet import keys as gui_keys
from coco.flet.status import ordered_status_views, status_line


def pairs(bindings) -> set[tuple[str, str]]:
    return {(binding.key, binding.action) for binding in bindings}


def test_keymap_root_is_shared_and_fronts_layer_over_it(coco_home):
    write_yaml(
        keymap_file(),
        {
            "prompt_newline": ["shift+enter"],
            "approve": ["f2"],
            "fronts": {
                "tui": {"prompt_newline": ["ctrl+j", "alt+enter"]},
                "gui": {"approve": ["f3"], "open_changes": ["f4"]},
            },
        },
    )

    tui, tui_problems = keymap.read(front="tui")
    gui, gui_problems = keymap.read_actions(front="gui")
    assert tui_problems == () and gui_problems == ()
    tui_pairs = pairs(tui)
    assert ("ctrl+j", "prompt_newline") in tui_pairs
    assert ("shift+enter", "prompt_newline") not in tui_pairs
    assert ("f2", "approve") in tui_pairs
    assert gui["approve"] == ("f3",)
    assert gui["open_changes"] == ("f4",)
    assert gui["prompt_newline"] == ("shift+enter",)


def test_keymap_fronts_malformed_is_reported(coco_home):
    write_yaml(keymap_file(), {"fronts": ["bad"]})
    actions, problems = keymap.read_actions(front="tui")
    assert actions == {}
    assert any("fronts must be a table" in problem for problem in problems)


def test_gui_keys_loads_shared_and_front_overrides(coco_home):
    write_yaml(keymap_file(), {"approve": "f2", "fronts": {"gui": {"toggle_detail": "f3"}}})
    chords, problems = gui_keys.load()
    assert problems == ()
    assert chords["approve"] == ("f2",)
    assert chords["toggle_detail"] == ("f3",)
    assert gui_keys.action_for(chords, "f3") == "toggle_detail"


def test_gui_keys_ships_workbench_defaults(coco_home):
    chords, problems = gui_keys.load()
    assert problems == ()
    assert chords["command_palette"] == ("ctrl+k",)
    assert chords["new_session"] == ("ctrl+n",)
    assert chords["new_project"] == ("ctrl+shift+n",)
    assert chords["toggle_inspector"] == ("ctrl+g",)
    assert chords["focus_center"] == ("ctrl+1",)
    assert chords["toggle_sidebar"] == ("ctrl+b",)
    assert gui_keys.default_action("k", ctrl=True) == "command_palette"


def test_gui_keys_reports_unmappable_chords_and_keeps_default(coco_home):
    write_yaml(keymap_file(), {"fronts": {"gui": {"toggle_detail": ["meta+k"]}}})
    chords, problems = gui_keys.load()
    assert chords["toggle_detail"] == gui_keys.GUI_DEFAULTS["toggle_detail"]
    assert any("toggle_detail" in problem and "GUI-compatible" in problem for problem in problems)


def test_gui_config_defaults_and_file_values(coco_home):
    settings, problems = gui_config.load()
    assert problems == ()
    assert settings.width == 1280 and settings.height == 820
    assert settings.theme == "dark"
    assert settings.runtime == "local"

    write_yaml(
        gui_file(),
        {
            "window": {"width": 1400, "height": 900, "min_width": 1000, "min_height": 700},
            "theme": "dark",
            "inspector": {"open": "manual"},
            "transcript": {"max_width": 900},
            "code": {"theme": "dracula"},
            "runtime": "process",
        },
    )
    settings, problems = gui_config.load()
    assert problems == ()
    assert (settings.width, settings.height, settings.min_width, settings.min_height) == (1400, 900, 1000, 700)
    assert settings.theme == "dark"
    assert settings.inspector_open == "manual"
    assert settings.transcript_max_width == 900
    assert settings.code_theme == "dracula"
    assert settings.runtime == "process"


def test_gui_config_reports_bad_entries_and_falls_back(coco_home):
    write_yaml(
        gui_file(),
        {
            "window": {"width": "wide"},
            "theme": "neon",
            "inspector": {"open": "always"},
            "runtime": "remote",
        },
    )
    settings, problems = gui_config.load()
    assert settings.width == 1280
    assert settings.theme == "dark"
    assert settings.inspector_open == "on-change"
    assert settings.runtime == "local"
    assert len(problems) == 4


def test_gui_config_reports_unknown_keys_and_keeps_defaults(coco_home):
    write_yaml(gui_file(), {"theme": "dark", "window": {"width": 1400, "depht": 12}})
    settings, problems = gui_config.load()
    assert settings.width == 1400
    assert any("window.depht" in problem for problem in problems)


def test_state_preferences_override_gui_yaml(coco_home):
    write_yaml(gui_file(), {"theme": "light", "window": {"width": 1300, "height": 850}})
    gui_config.remember_theme("dark")
    gui_config.remember_window(1500, 950)
    settings, problems = gui_config.load()
    assert problems == ()
    assert settings.theme == "dark"
    assert (settings.width, settings.height) == (1500, 950)


def test_state_gui_preferences_preserve_chat_model(coco_home):
    from coco.agent import state

    state.write_selection("p/m")
    gui_config.remember_theme("light")
    assert state.read_selection() == "p/m"
    assert state.read_gui()["theme"] == "light"


def _status_view(label: str, value: str, *, order: int = 0) -> KernelView:
    view = ProjectedView(
        kind="p/Kind",
        view=label,
        surface="status",
        component="status",
        namespace="",
        name=label,
        title=label,
        data={
            "label": label,
            "value": value,
            "tone": "neutral",
            "slot": "segment",
            "order": order,
        },
    )
    return KernelView(runtime="r1", view=view)


def test_status_line_orders_projected_views_and_narrow_hides_extras():
    views = [
        _status_view("state", "running", order=3),
        _status_view("model", "p / m", order=1),
        _status_view("ctx", "1.5k", order=2),
        _status_view("extra", "on", order=9),
    ]
    line = status_line(views, ("model",), ("ctx", "state"))
    assert "model p / m" in line and "ctx 1.5k" in line and "state running" in line
    assert "extra on" in line
    ordered = ordered_status_views(views, ("model",), ("ctx", "state"))
    assert [item.view.data["label"] for item in ordered] == [
        "model",
        "ctx",
        "state",
        "extra",
    ]
    narrow = status_line(views, ("model",), ("ctx", "state"), narrow=True)
    assert "model p / m" in narrow and "state running" in narrow
    assert "ctx" not in narrow and "extra" not in narrow


def test_status_layout_wrapper_matches_shared_loader(coco_home):
    write_yaml(coco_home / "status.yaml", {"left": ["model"], "right": ["ctx"]})
    left, right, problems = uiconfig.status_layout()
    assert problems == ()
    assert left == ("model",) and right == ("ctx",)


def test_gui_config_language_validation_and_state_override(coco_home):
    from coco.agent import state

    settings, problems = gui_config.load()
    assert problems == ()
    assert settings.language == "zh"

    write_yaml(gui_file(), {"language": "en"})
    settings, problems = gui_config.load()
    assert problems == ()
    assert settings.language == "en"

    write_yaml(gui_file(), {"language": "auto"})
    settings, problems = gui_config.load()
    assert problems == ()
    assert settings.language == "auto"

    write_yaml(gui_file(), {"language": "fr"})
    settings, problems = gui_config.load()
    assert settings.language == "zh"
    assert any("language" in problem for problem in problems)

    write_yaml(gui_file(), {"language": "en", "theme": "light"})
    gui_config.remember_language("zh")
    gui_config.remember_theme("dark")
    settings, problems = gui_config.load()
    assert problems == ()
    assert settings.language == "zh"
    assert settings.theme == "dark"
    assert state.read_gui()["language"] == "zh"


def test_resolve_language_auto_reads_environment(monkeypatch):
    from coco.flet import i18n

    for name in ("COCO_LANG", "LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(name, raising=False)

    assert i18n.resolve_language("zh") == "zh"
    assert i18n.resolve_language("en") == "en"
    assert i18n.resolve_language("bogus") == "zh"
    assert i18n.resolve_language("auto") == "zh"

    monkeypatch.setenv("LANG", "zh_CN.UTF-8")
    assert i18n.resolve_language("auto") == "zh"

    monkeypatch.setenv("LANG", "fr_FR.UTF-8")
    assert i18n.resolve_language("auto") == "en"

    monkeypatch.setenv("LC_MESSAGES", "zh_TW.UTF-8")
    assert i18n.resolve_language("auto") == "zh"

    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    assert i18n.resolve_language("auto") == "en"

    monkeypatch.setenv("COCO_LANG", "zh_CN.UTF-8")
    assert i18n.resolve_language("auto") == "zh"
    monkeypatch.setenv("COCO_LANG", "en_US.UTF-8")
    assert i18n.resolve_language("auto") == "en"


def test_translation_lookup_and_formatting():
    from coco.flet import i18n

    try:
        i18n.set_language("zh")
        assert i18n.current_language() == "zh"
        assert i18n.t("收件箱") == "收件箱"
        i18n.set_language("en")
        assert i18n.current_language() == "en"
        assert i18n.t("收件箱") == "Inbox"
        assert (
            i18n.t("已填入输入框 · {title}", title="demo")
            == "Inserted into composer · demo"
        )
        assert i18n.t("missing {value}", value=3) == "missing 3"
    finally:
        i18n.set_language("zh")


def test_flet_front_plugin_inherits_resource_front_only():
    from coco.agent.capabilities import ResourceFront
    from coco.agent.front import FrontHost
    from coco.flet.front import FletUI

    assert FletUI.provides == ((ResourceFront, "ui"),)
    assert FletUI.provides == FrontHost.provides
    assert FletUI.setup is FrontHost.setup
    assert not hasattr(FletUI, "_always_session")
    assert not hasattr(FletUI, "_ask_ui")
