"""System context: the shipped ``system_context`` strategy.

The contract -- ``coco.api.hooks.SystemSpec.system_context`` -- is context
composition, not any one source: the loop joins every implementation's
fragment into the turn's system prompt. This plugin contributes the standing
instructions that describe the agent's job, with the deployment's own
``instructions`` text appended when one is configured. Two variants ship:
the default work-style brief and a minimal, mechanics-only one. The guidance
files -- the project's and the operator's ``AGENTS.md`` / ``CLAUDE.md``, the
instruction directories -- are the ``instruction`` plugin's fragment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import SystemSpec, hookimpl
from coco.api.models import Session
from coco.api.plugin import Plugin

#: The standing instructions. ``{root}`` is the turn's working directory.
_BASE = """\
You are coco, a coding agent. You work in {root} and act through the tools \
you are given.

Work in small, verifiable steps: read a file before changing it, run the \
project's tests when you change code, and report what the tools actually \
returned rather than what you expected. Finish against the task's own check: \
run the exact command, test or contract the task names, from the directory it \
names. If that check fails, fix the work -- a different invocation passing, \
or a sample of your own choosing, is not evidence. Change files with the file \
tools (write_file, edit_file); run_command is for running programs and \
pipelines. Put a file's content in the tool call that writes it, not in your \
reasoning -- the thinking text is not the deliverable. Ask before an action \
you cannot undo. Answer the question that was asked; length is not \
thoroughness."""

#: The minimal variant: the same standing role said in mechanics alone. It
#: names the identity, the working directory, how a tool call behaves, and
#: where the turn ends. Work style, tool choice and runtime reminders stay
#: out -- a deployment choosing this variant has its own prompt for those.
_MINIMAL = """\
You are coco, a coding agent. You work in {root} and act through the tools you \
are given.

Each tool call takes a name and a JSON object of arguments, and returns a text \
result. A failed call returns an error as its result; you can correct the call \
and try again. Every call and its result stay in the conversation for the rest \
of the turn, and the conversation is replayed to you on every model call.

The system prompt you are reading is rebuilt for each turn and is not part of \
the conversation.

Continue until the task is complete, then stop and report what you did. If a \
request needs information or a capability you do not have, say so plainly \
rather than guessing."""


class ContextConfig(Section, frozen=True):
    """The ``context`` section: the deployment's own text after the brief.

    ``variant`` selects the standing instructions: ``"default"`` is the
    shipped work-style brief, ``"minimal"`` the mechanics-only one. Both name
    the working directory. ``instructions`` is extra text appended to the
    chosen instructions (default ""), the place for deployment-specific rules
    that do not belong in a guidance file.
    """

    variant: Literal["default", "minimal"] = "default"
    instructions: str = ""


class SystemContext(Plugin):
    """Provides the shipped system-context strategy.

    Provides no capability: it contributes one ``@hookimpl``. Its ``context``
    config section is ``ContextConfig``, whose docstring says what each
    field does.
    """

    config_spec = ContextConfig

    def __init__(self) -> None:
        self._cfg = ContextConfig()

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        one section; the spec comes first or the core refuses the
        implementation."""
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(ContextConfig)

    @hookimpl
    def system_context(self, root: Path, session: Session) -> str:
        """The turn's fragment: the selected standing instructions over
        ``root``, then the configured extra text when there is one."""
        base = _MINIMAL if self._cfg.variant == "minimal" else _BASE
        parts = [base.format(root=root)]
        extra = self._cfg.instructions.strip()
        if extra:
            parts.append(extra)
        return "\n\n".join(parts)
