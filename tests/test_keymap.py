"""The terminal front's keymap: defaults and ``keymap.yaml`` overrides.

The file lives in the config home; an absent file is the defaults, and a bad
entry is a reported problem that costs its line, not the front.
"""

from coco.agent import keymap
from coco.core.paths import keymap_file
from coco.core.yaml import write_yaml
from textual.binding import Binding


def pairs(bindings) -> set[tuple[str, str]]:
    return {(binding.key, binding.action) for binding in bindings}


def test_the_defaults_cover_the_fronts_chords():
    """Every action has a default, and the newline action carries the three
    terminal-dependent chords."""
    defaults = pairs(keymap.default_bindings())

    assert {
        ("enter", "submit_prompt"),
        ("shift+enter", "prompt_newline"),
        ("ctrl+j", "prompt_newline"),
        ("alt+enter", "prompt_newline"),
        ("ctrl+c", "cancel_turn"),
        ("alt+v", "paste_image"),
        ("ctrl+t", "toggle_detail"),
        ("ctrl+g", "open_changes"),
    } <= defaults


def test_quit_ships_unbound_and_a_keymap_entry_can_bind_it():
    """The keyboard exit is the second ctrl+c; a one-key quit is opt-in."""
    assert all(action != "quit" for _, action in pairs(keymap.default_bindings()))

    built = keymap.bindings({"quit": "f4"})

    assert ("f4", "quit") in pairs(built)


def test_an_override_replaces_the_actions_chords():
    """Overrides replace, they do not append: the old chords are gone and the
    other actions keep their defaults."""
    built = keymap.bindings({"prompt_newline": ("f2",)})

    chords = [
        (binding.key, binding.action)
        for binding in built
        if isinstance(binding, Binding) and binding.action == "prompt_newline"
    ]
    assert chords == [("f2", "prompt_newline")]
    assert ("enter", "submit_prompt") in pairs(built)
    assert ("shift+enter", "prompt_newline") not in pairs(built)


def test_a_keymap_file_is_read_from_the_config_home(coco_home):
    write_yaml(
        keymap_file(),
        {"submit_prompt": "f2", "prompt_newline": ["alt+enter", "f3"]},
    )

    built, problems = keymap.read()

    assert problems == ()
    assert ("f2", "submit_prompt") in pairs(built)
    assert ("alt+enter", "prompt_newline") in pairs(built)
    assert ("f3", "prompt_newline") in pairs(built)
    assert ("enter", "submit_prompt") not in pairs(built)


def test_an_unknown_action_is_reported_and_ignored(coco_home):
    write_yaml(keymap_file(), {"nope": "f2"})

    built, problems = keymap.read()

    assert any("unknown action 'nope'" in problem for problem in problems)
    assert ("enter", "submit_prompt") in pairs(built)


def test_a_bad_value_is_reported_and_ignored(coco_home):
    write_yaml(keymap_file(), {"submit_prompt": 3})

    built, problems = keymap.read()

    assert any("submit_prompt must be a key" in problem for problem in problems)
    assert ("enter", "submit_prompt") in pairs(built)


def test_a_malformed_file_is_a_problem_and_the_defaults(coco_home):
    keymap_file().write_text("not: [valid", encoding="utf-8")

    built, problems = keymap.read()

    assert problems and "cannot read" in problems[0]
    assert ("enter", "submit_prompt") in pairs(built)


def test_an_absent_file_is_the_defaults(coco_home):
    built, problems = keymap.read()

    assert problems == ()
    assert built == keymap.default_bindings()
