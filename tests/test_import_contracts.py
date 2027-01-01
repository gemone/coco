"""The core/plugin boundary checked by the import contracts in .importlinter.

The contract must fail a ``coco.core`` import of a plugin package, and must
keep passing for the clean tree.
"""

from __future__ import annotations

from pathlib import Path

from importlinter.cli import lint_imports

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / ".importlinter")
CONTRACT = ("core-stack-does-not-import-plugins",)
PROBE = ROOT / "packages" / "coco" / "src" / "coco" / "core" / "constants.py"


def lint_contract() -> int:
    return lint_imports(
        config_filename=CONFIG,
        limit_to_contracts=CONTRACT,
        cache_dir=str(ROOT / ".pytest_cache" / "import-linter"),
        no_logo=True,
    )


def test_the_clean_tree_keeps_the_contract():
    assert lint_contract() == 0


def test_a_core_import_of_a_plugin_breaks_the_contract():
    original = PROBE.read_text(encoding="utf-8")
    try:
        PROBE.write_text(original + "\nimport coco.tools\n", encoding="utf-8")
        assert lint_contract() != 0
    finally:
        PROBE.write_text(original, encoding="utf-8")
