"""The shell contract: which shell runs, how it is invoked, what separates.

``run_command`` executes a command line and the agent loop's command rules
parse the same line; both read the shell from this one module, so the
invocation, the separator rows and the rules can never disagree about who
speaks. The choice is the platform's: bash on POSIX, PowerShell on Windows.
"""

import os
from collections.abc import Mapping

#: The shell families, named. One row per family: what ends one command and
#: starts another, longest form first so ``||`` is never read as two ``|``.
#: PowerShell has no ``&``: at top level it is the call operator, not a
#: separator, and ``|&`` does not exist; ``&&``/``||`` are PowerShell 7 -- on
#: 5.1 the shell itself refuses the line, so the row entry is harmless.
SEPARATORS: Mapping[str, tuple[str, ...]] = {
    "bash": ("&&", "||", "|&", ";", "|", "&", "\n"),
    "powershell": ("&&", "||", ";", "|", "\n"),
}

#: The executable and its arguments for one command line: ``bash -c``, or
#: PowerShell with profile loading and the banner off -- a tool call wants
#: the command's effect, not the shell's startup. Windows PowerShell ships
#: with the OS, so it is the name invoked even where ``pwsh`` exists.
_INVOCATIONS: Mapping[str, tuple[str, ...]] = {
    "bash": ("bash", "-c"),
    "powershell": ("powershell", "-NoProfile", "-NonInteractive", "-Command"),
}


def shell_name() -> str:
    """The platform's shell: ``powershell`` on Windows, ``bash`` elsewhere."""
    return "powershell" if os.name == "nt" else "bash"


def invocation(name: str, command: str) -> list[str]:
    """The process invocation for one command line in one shell family."""
    return [*_INVOCATIONS[name], command]
