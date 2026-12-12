"""System context: the shipped ``system_context`` strategy.

The contract -- ``coco.api.hooks.SystemSpec.system_context`` -- is context
composition, not any one source: the loop joins every implementation's
fragment into the turn's system prompt. This plugin contributes the standing
instructions that describe the agent's job, with the deployment's own
``instructions`` text appended when one is configured. The guidance files --
the project's and the operator's ``AGENTS.md`` / ``CLAUDE.md``, the
instruction directories -- are the ``instruction`` plugin's fragment.
"""

from __future__ import annotations

from pathlib import Path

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


class ContextConfig(Section, frozen=True):
    """The ``context`` section: the deployment's own text after the brief.

    ``instructions`` is extra text appended to the standing instructions
    (default ""), the place for deployment-specific rules that do not belong
    in a guidance file.
    """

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
        """The turn's fragment: the standing instructions over ``root``, then
        the configured extra text when there is one."""
        parts = [_BASE.format(root=root)]
        extra = self._cfg.instructions.strip()
        if extra:
            parts.append(extra)
        return "\n\n".join(parts)
