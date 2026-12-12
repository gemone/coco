"""The system-context plugin: the standing brief and the extra text.

The hook is driven through the real machinery -- a RealContext, the pluggy
relay -- so the argument wiring between the hookspec and the implementation
is part of what is checked.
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
    """With no extra text the fragment is the agent's brief alone, and it says
    where the agent is running. A guidance file in the tree is the
    ``instruction`` plugin's fragment: the brief does not read it."""
    (tmp_path / "AGENTS.md").write_text("PROJECT RULE: run the tests first")

    fragment = await system(tmp_path)

    assert fragment.startswith("You are coco, a coding agent.")
    assert str(tmp_path) in fragment
    assert "PROJECT RULE" not in fragment


async def test_the_standing_instructions_route_file_changes_to_the_file_tools(tmp_path):
    """The brief names the edit path: file tools change files, run_command
    runs programs."""
    fragment = await system(tmp_path)

    assert "write_file, edit_file" in fragment
    assert "run_command is for running programs" in fragment


async def test_the_standing_instructions_name_the_task_check_as_the_contract(tmp_path):
    """The brief sends the model to the task's own check: the exact command
    it names, with a substitute that passes counting for nothing."""
    fragment = await system(tmp_path)

    assert "the exact command" in fragment
    assert "is not evidence" in fragment


async def test_extra_instructions_follow_the_base(tmp_path):
    """``instructions`` is the deployment's own text, in the same fragment."""
    fragment = await system(tmp_path, instructions="Always answer in Chinese.")

    assert "Always answer in Chinese." in fragment
    assert fragment.index("You are coco") < fragment.index("Always answer in Chinese.")


@pytest.mark.parametrize(
    ("section", "detail"),
    [
        ({"instructions": 7}, "$.instructions"),
        ({"files": ["AGENTS.md"]}, "unknown field `files`"),
        ({"max_chars": 20000}, "unknown field `max_chars`"),
    ],
    ids=["instructions-as-number", "files-key", "max-chars-key"],
)
def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, detail: str):
    """The section converts through ``ContextConfig`` before any setup: a
    non-text instruction names the plugin and the field, and a key the
    section does not declare (the project files are the ``instruction``
    plugin's) names the plugin and the unknown field."""
    with pytest.raises(ConfigError) as exc:
        real_ctx(SystemContext, config=AppConfig(plugin_config={"SystemContext": section}))

    assert "plugin 'SystemContext' configuration failed validation" in str(exc.value)
    assert detail in str(exc.value)
