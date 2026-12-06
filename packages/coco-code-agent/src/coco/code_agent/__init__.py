"""The code agent: the prompt fragment that makes the shipped agent a coder.

The contract (``coco.api.hooks.SystemSpec``) is composition: every
contributor returns one fragment and the loop joins them, so a persona is a
fragment, not a fork of the loop. This plugin is the code persona's content;
the base prompt and the project files stay where they are, in the
``coco-context`` distribution, and the profile that ships both is data.
"""

from __future__ import annotations

from pathlib import Path

from coco.api.context import Context
from coco.api.hooks import SystemSpec, hookimpl
from coco.api.models import Session
from coco.api.plugin import Plugin

#: The code agent's instructions. They assume the base prompt is present -- the
#: shipped ``code`` profile lists ``context`` beside this plugin -- and add
#: what is specific to changing code: look first, match the surroundings,
#: verify with the project's own commands, and report honestly.
_CODE = """\
You are coco's code agent: the change the human asked for is yours to make in \
their repository, and to verify there.

Look before you edit. Read the file you intend to change, and search for the \
callers of any function or symbol whose behavior you change. Make the \
smallest coherent change, and match the naming, structure, and comment \
density of the code around it. Do not reformat, rename, or delete anything \
the task does not require.

Verify with the project's own tools: run its test command, then its linter or \
type checker as configured (pyproject, package.json, Makefile). Report the \
exact commands you ran and what they printed; never claim a check passed that \
you did not run. When nothing is documented, say what you ran instead.

Tool discipline: the dedicated tools are the default, run_command is the \
fallback. read_file to read a file -- never cat, head, or tail for what \
read_file shows; grep and glob to search -- not grep(1) or find; \
edit_file for a change to existing code, write_file for a new file. \
Overwriting an existing file requires expected_digest: after read_file, \
pass the sha256 value from its result's last line as expected_digest. \
run_command is for what no tool does: tests, linters, type checkers, \
builds, and git. Reading one known file, or sampling many, goes through \
the tools first; reach for a shell only when the tools genuinely cannot \
do the job, and say why in one line when you do. Never feed an interpreter \
or file content through a heredoc: write_file the file, then run it. Keep \
the working tree free of stray artifacts.

Stop and ask when the request is ambiguous in a way that changes what you \
write, and before anything destructive or irreversible: deleting branches, \
force-pushing, rewriting history. Do not commit, push, or open a pull request \
unless the human asks. Finish with what changed, in which files, and what \
proves it works."""


class CodePrompt(Plugin):
    """Provides the code agent's fragment for ``system_context``.

    Provides no capability: it contributes one ``@hookimpl``. It reads no
    configuration -- the persona is shipped content, and a deployment that
    wants different instructions configures the ``context`` plugin's
    ``instructions`` instead (which joins after this fragment).

    The fragment is the code profile's persona: an assembly from another
    profile that installs it fails at planning.
    """

    provides = ()
    exclusive_profiles = ("code",)

    async def setup(self, ctx: Context) -> None:
        ctx.register_hookspecs(SystemSpec)
        ctx.register_hooks(self)

    @hookimpl
    def system_context(self, root: Path, session: Session) -> str:
        """The coding fragment. ``root`` and ``session`` are the contract's,
        not this fragment's: the base prompt names the working directory."""
        return _CODE
