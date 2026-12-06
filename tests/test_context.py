"""The system-context plugin: standing instructions, file discovery, budget.

The hook is driven through the real machinery -- a RealContext, the pluggy
relay -- so the argument wiring between the hookspec and the implementation is
part of what is checked. Tests that assert counts or absence configure a
unique file name, so an AGENTS.md that happens to sit above the temporary
directory cannot change the outcome; the default names are checked by
containment and relative order only.
"""

from pathlib import Path

import pytest
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.models import Session
from coco.context import SystemContext

from conftest import assembly, plan_of, real_ctx

pytestmark = pytest.mark.anyio


async def system(root: Path, **section: object) -> str:
    """One turn's fragment from the real plugin over one config section."""
    app = AppConfig(plugin_config={"SystemContext": dict(section)})
    async with assembly(plan_of(SystemContext, config=app), config=app) as (ctx, asm):
        await asm.setup_all()
        [fragment] = ctx.hook.system_context(root=root, session=Session(id="t"))
    return fragment


async def test_the_standing_instructions_name_the_working_directory(tmp_path):
    """With no project files the fragment is still the agent's brief, and it
    says where the agent is running."""
    fragment = await system(tmp_path, files=["PROJECT_NOTES.md"])

    assert "You are coco, a coding agent." in fragment
    assert str(tmp_path) in fragment
    assert "PROJECT_NOTES.md" not in fragment, "no file was found, so none is announced"


async def test_the_standing_instructions_route_file_changes_to_the_file_tools(tmp_path):
    """The brief names the edit path: file tools change files, run_command
    runs programs."""
    fragment = await system(tmp_path)

    assert "write_file, edit_file" in fragment
    assert "run_command is for running programs" in fragment


async def test_a_project_file_is_announced_and_read(tmp_path):
    """A discovered file arrives as a section naming its path, contents
    verbatim."""
    notes = tmp_path / "PROJECT_NOTES.md"
    notes.write_text("RULE ONE: run the tests before claiming done")

    fragment = await system(tmp_path, files=["PROJECT_NOTES.md"])

    assert f"## {notes}" in fragment
    assert "RULE ONE: run the tests before claiming done" in fragment


async def test_outer_directories_come_first(tmp_path):
    """The walk goes up: a file above the working directory is read, and its
    text lands before the more specific file nearer the conversation."""
    (tmp_path / "PROJECT_NOTES.md").write_text("OUTER RULE")
    child = tmp_path / "child"
    child.mkdir()
    (child / "PROJECT_NOTES.md").write_text("INNER RULE")

    fragment = await system(child, files=["PROJECT_NOTES.md"])

    assert fragment.index("OUTER RULE") < fragment.index("INNER RULE")


async def test_both_shipped_names_are_read_in_order(tmp_path):
    """AGENTS.md and CLAUDE.md are both read when both exist, in the order the
    default list names them."""
    (tmp_path / "AGENTS.md").write_text("AGENTS MARKER")
    (tmp_path / "CLAUDE.md").write_text("CLAUDE MARKER")

    fragment = await system(tmp_path)

    assert "AGENTS MARKER" in fragment
    assert "CLAUDE MARKER" in fragment
    assert fragment.index("AGENTS MARKER") < fragment.index("CLAUDE MARKER")


async def test_an_empty_file_contributes_nothing(tmp_path):
    """Whitespace is not instruction: an empty file is skipped, header and
    all."""
    empty = tmp_path / "PROJECT_NOTES.md"
    empty.write_text("  \n\n")

    fragment = await system(tmp_path, files=["PROJECT_NOTES.md"])

    assert str(empty) not in fragment


async def test_the_budget_clips_the_files(tmp_path):
    """The character budget bounds the project files: the file that crosses
    it is cut, and the note says so."""
    (tmp_path / "PROJECT_NOTES.md").write_text("x" * 500)

    fragment = await system(tmp_path, files=["PROJECT_NOTES.md"], max_chars=120)

    assert "…(clipped)" in fragment
    assert fragment.count("x") < 500


async def test_custom_names_replace_the_defaults(tmp_path):
    """``files`` is the whole list: an AGENTS.md the configuration did not
    name is not read."""
    (tmp_path / "AGENTS.md").write_text("NOT READ")
    (tmp_path / "MVP.md").write_text("READ")

    fragment = await system(tmp_path, files=["MVP.md"])

    assert "READ" in fragment
    assert "NOT READ" not in fragment


async def test_extra_instructions_follow_the_base(tmp_path):
    """``instructions`` is the deployment's own text, in the same fragment."""
    fragment = await system(
        tmp_path, files=["PROJECT_NOTES.md"], instructions="Always answer in Chinese."
    )

    assert "Always answer in Chinese." in fragment
    assert fragment.index("You are coco") < fragment.index("Always answer in Chinese.")


async def test_an_empty_file_list_reads_no_project_file(tmp_path):
    """``[]`` is a valid whole list: no name is looked for, so an AGENTS.md
    in the working directory contributes nothing."""
    (tmp_path / "AGENTS.md").write_text("NOT READ")

    fragment = await system(tmp_path, files=[])

    assert "NOT READ" not in fragment
    assert "You are coco, a coding agent." in fragment


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"files": [""]}, "$.files[0]"),
        ({"files": "AGENTS.md"}, "$.files"),
        ({"max_chars": "lots"}, "$.max_chars"),
        ({"max_chars": -1}, "$.max_chars"),
        ({"instructions": 7}, "$.instructions"),
    ],
    ids=["empty-name", "names-as-string", "budget-as-word", "negative-budget", "instructions-as-number"],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``ContextConfig`` before any setup: an
    empty name, a budget that is not a non-negative number or a non-text
    instruction names the plugin and the field -- where the context used to
    keep its default and assemble anyway."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(SystemContext, config=AppConfig(plugin_config={"SystemContext": section}))

    assert "plugin 'SystemContext' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)
