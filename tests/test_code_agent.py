"""The code agent distribution: its profile, its fragment, its sessions.

The profile test drives the real assembly, so the listing order, the plugin
lookup by entry-point name and the prompt composition are all checked -- the
one thing a unit test of the fragment alone cannot prove.
"""

from pathlib import Path
from typing import ClassVar

import pytest
from coco.agent.capabilities import Loop
from coco.api import Sessions
from coco.api.models import Message, Session
from coco.api.provider import ModelSpec
from coco.code_agent import CodePrompt
from coco.core import registry
from coco.core.bus import EventBus
from coco.core.config import ConfigError, load
from coco.core.plan import plan_for

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio


class Recorder:
    """A model double that keeps the specs it was called with."""

    specs: ClassVar[list[ModelSpec]] = []

    async def complete(self, messages, *, spec, tools=(), on_delta=None) -> Message:
        Recorder.specs.append(spec)
        return Message.agent("ok")


def test_the_code_profile_lists_the_standard_set_plus_the_fragment(coco_home):
    """One listing, one name per plugin: the persona plugin and the guidance
    plugin are both listed before ``context``, so pluggy delivers their
    fragments after the base prompt, and the session store is present -- that
    is what makes a code conversation persist."""
    assert registry.plugin_names("code") == [
        "tools",
        "web-fetch",
        "agent-loop",
        "sessions",
        "history",
        "compaction",
        "instruction",
        "skill",
        "browser",
        "auto-learning",
        "code-prompt",
        "clock",
        "context",
        "auto-review",
        "agent-commands",
        "trace",
        "work-guard",
    ]


def test_the_code_profile_selects_sessions(coco_home):
    """Persistence is a profile decision: the code agent gets the same store
    the default chat profile gets."""
    plan = plan_for(load(), profile="code")

    assert plan.selected[Sessions] == "sessions"
    assert plan.selected[Loop] == "simple"


def test_the_fragment_refuses_another_profile(coco_home):
    """The persona is the code profile's: another profile that installs it
    fails at planning, naming the plugin and both profiles."""
    profiles = coco_home / "profiles"
    profiles.mkdir(exist_ok=True)
    (profiles / "stray.yaml").write_text("plugins: [code-prompt]\n")
    with pytest.raises(ConfigError, match="exclusive to profile") as info:
        plan_for(load(), profile="stray")
    assert "code-prompt" in str(info.value)
    assert "'code'" in str(info.value) and "'stray'" in str(info.value)


async def test_a_turn_carries_the_base_prompt_and_the_coding_fragment(coco_home, tmp_path, monkeypatch):
    """The profile assembles: ``context`` keeps its base prompt, the code
    fragment rides beside it, ``instruction`` appends the guidance files after
    the persona, and the loop hands the joined text to the model on every
    call. The working directory is the turn's root, so an AGENTS.md there is
    the guidance the profile picks up."""
    (tmp_path / "AGENTS.md").write_text("PROJECT RULE: run the tests before claiming done")
    monkeypatch.chdir(tmp_path)
    Recorder.specs.clear()
    async with assembly(plan_for(load(), profile="code"), bus=EventBus()) as (ctx, asm):
        await asm.setup_all()
        loop = ctx.select(Loop)
        session = Session(id="code")
        session.append(Message.human("rename the helper"))

        await loop.run_turn(ctx, session, model=Recorder(), spec=ModelSpec(id="m"))

    system = Recorder.specs[-1].system
    assert "You are coco, a coding agent" in system
    assert "You are coco's code agent" in system
    assert "read_file" in system and "run_command" in system
    assert "never curl or wget" in system, "the tool discipline routes fetches to web_fetch"
    assert "heredoc" not in system, "the heredoc rule is the command policy's, not the persona's"
    assert "say why" not in system, "no model ever wrote the one-line reason"
    assert "expected_digest" in system, "the tool discipline teaches the overwrite digest protocol"
    assert "PROJECT RULE: run the tests before claiming done" in system, "AGENTS.md is the guidance"
    # The profile lists ``instruction`` before the fragment and ``context``
    # after it, and pluggy delivers implementations last-registered-first, so
    # the base prompt leads, the persona reads as its continuation, and the
    # guidance files follow the persona.
    assert system.index("You are coco, a coding agent") < system.index("You are coco's code agent")
    assert system.index("You are coco's code agent") < system.index("PROJECT RULE")


async def test_the_fragment_stands_alone_when_context_is_absent():
    """The fragment's own spec declaration is enough: the code profile listing
    only this plugin still assembles -- it just loses the base prompt."""
    async with assembly(plan_of(CodePrompt, profile="code")) as (ctx, asm):
        await asm.setup_all()

        [fragment] = ctx.hook.system_context(root=Path.cwd(), session=Session(id="t"))

    assert fragment.startswith("You are coco's code agent")
