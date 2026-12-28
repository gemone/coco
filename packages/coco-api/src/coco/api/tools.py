"""The tool contract: an extension point, not a capability.

Tools are many-contributors: any number of plugins contribute tools, and the
loop aggregates all of them. That is an extension point (pluggy hookspec), not
a capability (``select`` picks one of many) -- the distinction coco.api.hooks
documents. The hook is synchronous and returns tool objects whose ``run()`` is
async, which is compatible: pluggy gathers the objects, the loop awaits
``run()``.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Protocol

from coco.api.context import Context
from coco.api.hooks import hookspec
from coco.api.plugin import Plugin

if TYPE_CHECKING:
    from coco.api.models import Session
    from coco.api.provider import ModelSpec


class Tool(Protocol):
    """One callable the model may invoke.

    ``parameters`` is the JSON Schema object describing ``run``'s arguments.
    A result goes back to the model as ``Message.tool``; a tool reports
    failure by raising, and the loop turns the exception into the result
    text.

    A tool may also declare ``aliases: Mapping[str, str]``, each accepted
    argument name mapped onto the canonical one it stands for
    (``{"work_path": "cwd", "workdir": "cwd", "pwd": "cwd"}``). Aliases exist for models whose training
    prior uses a different name than the schema's: a weak free model sent
    ``workdir`` to ``run_command`` in 14 of 15 probes, whatever the
    description said, and every refusal cost a round. The loop maps a
    declared alias onto the canonical name before it checks the call, so the
    call runs and ``run()`` reads one name only; the alias stays out of the
    schema, since the model is not asked to learn it. A hit is silent, and
    given both the alias and the canonical name the canonical one wins. The
    attribute is read with ``getattr`` rather than declared here: a protocol
    member with a default is still required of every structural match, and
    declaring it would break every tool that aliases nothing.
    """

    name: str
    description: str
    parameters: Mapping[str, Any]
    read_only: bool

    async def run(self, arguments: Mapping[str, Any]) -> str: ...


class ToolsSpec:
    """Extension point: aggregate every contributed tool.

    ``tools`` answers the tools this plugin contributes to one model call.
    ``session`` is the conversation the call is for and ``spec`` the resolved
    model it will run with, so a plugin may contribute a different set per
    model or per session -- tiered tool access without a second assembly.
    Implementations declare only the parameters they use: pluggy hands each
    one its declared arguments, so a contributor that needs neither the
    session nor the model states neither. Callers always pass both.

    ``background_jobs`` lets a tool plugin that manages background jobs report
    how many are still running. The loop sums every implementation's answer --
    an implementation that does not override the hook means zero -- and uses
    the total so a turn waiting on a background job is not treated as making
    no progress.
    """

    @hookspec
    def tools(self, session: Session, spec: ModelSpec) -> Iterable[Tool]:
        # Return this plugin's tools. Synchronous; called once per round.
        ...

    @hookspec
    def background_jobs(self) -> int:
        # Return this plugin's count of live background jobs. Synchronous.
        ...


class ToolGuidanceSpec:
    """Extension point: tool plugins say how their tools are meant to be used.

    The loop collects every implementation's lines and appends them to the
    turn's system prompt under one ``# tool guidance`` heading, omitted when no
    line survives. Guidance lives with the tool that owns it, so a plugin can
    explain how its calls should be composed without editing the base prompt or
    another plugin's files. ``session`` is the conversation the turn is for and
    ``spec`` the resolved model it will run with, so the guidance may follow
    the session and the model exactly as the contributed tools do. ``tools`` is
    the effective tool names after the profile's ``tools_exclude`` filter, so a
    contributor can leave out lines naming tools the model cannot call.
    Implementations declare only the parameters they use; callers always pass
    all three.
    """

    @hookspec
    def tool_guidance(
        self, session: Session, spec: ModelSpec, tools: Collection[str]
    ) -> Iterable[str]:
        # Return this plugin's guidance lines. Synchronous; called per turn.
        ...


class ToolPlugin(Plugin):
    """Base for plugins that contribute tools through the extension point.

    ``setup`` registers the specs and this plugin's implementations, in that
    order: the core refuses an implementation whose spec was never declared
    (``ContractViolation``). Registering the same spec class from several
    plugins is safe (pluggy's ``add_hookspecs`` is re-entrant), so setup
    order stays irrelevant.
    """

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(ToolsSpec)
        ctx.register_hookspecs(ToolGuidanceSpec)
        ctx.register_hooks(self)
