"""Shared UI configuration: keymap overrides."""

from __future__ import annotations

from coco.agent import keymap
from coco.core.paths import keymap_file
from coco.core.yaml import write_yaml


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
                "other": {"approve": ["f3"], "open_changes": ["f4"]},
            },
        },
    )

    tui, tui_problems = keymap.read(front="tui")
    other, other_problems = keymap.read_actions(front="other")
    assert tui_problems == () and other_problems == ()
    tui_pairs = pairs(tui)
    assert ("ctrl+j", "prompt_newline") in tui_pairs
    assert ("shift+enter", "prompt_newline") not in tui_pairs
    assert ("f2", "approve") in tui_pairs
    assert other["approve"] == ("f3",)
    assert other["open_changes"] == ("f4",)
    assert other["prompt_newline"] == ("shift+enter",)


def test_keymap_fronts_malformed_is_reported(coco_home):
    write_yaml(keymap_file(), {"fronts": ["bad"]})
    actions, problems = keymap.read_actions(front="tui")
    assert actions == {}
    assert any("fronts must be a table" in problem for problem in problems)


def test_keymap_fronts_gui_entries_are_ignored(coco_home):
    write_yaml(keymap_file(), {"fronts": {"gui": {"approve": ["f3"]}}})
    bindings, problems = keymap.read(front="tui")
    assert problems == ()
    assert ("y", "approve") in pairs(bindings)
