"""The shell contract: which shell runs, how it is invoked, what separates,
and how a command line's text is read.

``run_command`` executes a command line and the agent loop's command rules
parse the same line; both read the shell from this one module, so the
invocation, the separator rows and the rules can never disagree about who
speaks. The choice is the platform's -- bash on POSIX, PowerShell on Windows
-- unless ``COCO_SHELL`` names the session's shell: a family name (``bash``,
``zsh``, ``sh``, ``powershell``/``pwsh``) or the path to that executable.
The same variable is what lets a session running under pwsh say so, since
the platform cannot tell: an agent started from pwsh in a POSIX box is
still POSIX to ``os.name``.

This module is also the one implementation of the shell text vocabulary: the
command policy and the reviewer read the same blanking and splitting view
(``blanked``, ``shell_syntax``, ``shell_text``, ``segments``), so a quoted
separator, a comment or a stream redirect reads alike in both.
"""

import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

#: The shells ``COCO_SHELL`` may name, by family: the names and the executable
#: basenames that speak that family's language. The POSIX shells are one
#: family -- they agree on ``-c``, on the separators and on the quoting the
#: tokenizer reads -- and the PowerShell family has its own invocation and
#: row. A shell outside this table is a configuration error, not a guess.
SHELLS: Mapping[str, tuple[str, ...]] = {
    "bash": ("bash", "zsh", "sh", "dash", "ksh", "ash"),
    "powershell": ("powershell", "pwsh"),
}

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
#: the command's effect, not the shell's startup. The executable is a
#: placeholder: ``invocation`` replaces it with the configured path.
_INVOCATIONS: Mapping[str, tuple[str, ...]] = {
    "bash": ("bash", "-c"),
    "powershell": ("powershell", "-NoProfile", "-NonInteractive", "-Command"),
}


def family(shell: str) -> str:
    """The family a configured shell belongs to: ``bash`` or ``powershell``.

    ``shell`` is a family name, an executable's basename (``zsh``, ``pwsh``)
    or a path to either; an unknown one raises ``ValueError`` naming the
    supported families. Matching is on the basename, so ``/opt/pwsh-bin-7.6/pwsh``
    reads as ``powershell``.
    """
    base = re.split(r"[\\/]", shell.strip())[-1].removesuffix(".exe")
    if base in SEPARATORS:
        return base
    for name, executables in SHELLS.items():
        if base in executables:
            return name
    known = ", ".join(f"{name} ({', '.join(executables)})" for name, executables in SHELLS.items())
    raise ValueError(f"unsupported shell {shell!r}; supported: {known}")


def _configured() -> str:
    """``COCO_SHELL`` as the session declared it, empty when unset."""
    return os.environ.get("COCO_SHELL", "").strip()


def shell_name() -> str:
    """The session's shell family: ``COCO_SHELL``'s when it is set, otherwise
    the platform's -- ``powershell`` on Windows, ``bash`` elsewhere.

    The environment variable is how a session says what the platform cannot
    see: an agent started from pwsh on a POSIX box is still ``posix`` to
    ``os.name``, but its ``COCO_SHELL`` says ``pwsh``.
    """
    configured = _configured()
    if configured:
        return family(configured)
    return "powershell" if os.name == "nt" else "bash"


def shell_path() -> str:
    """The executable ``run_command`` starts: ``COCO_SHELL``'s resolved path
    when it names one, otherwise the platform shell found on ``PATH``.

    A configured name resolves through ``shutil.which`` (``pwsh`` on
    ``PATH``); a configured path that is not an executable file raises
    ``ValueError``, so a bad setting fails where it is read instead of
    turning every command into an exec error. An unset variable and an
    unsupported name alike fall back to the platform shell, or raise
    ``ValueError`` when that shell is not installed either.
    """
    configured = _configured()
    if not configured:
        return _on_path(str(Path(_INVOCATIONS[shell_name()][0])))
    family(configured)  # a name outside the table is a configuration error
    found = shutil.which(configured)
    if found is None:
        path = Path(configured).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise ValueError(f"COCO_SHELL {configured!r}: no such executable")
    return found


def shell_executable() -> str:
    """The executable to start: ``COCO_SHELL``'s resolved path when one is
    configured, otherwise the family's plain name (``bash``, ``powershell``)
    for the platform's ``PATH`` to resolve."""
    if _configured():
        return shell_path()
    return _INVOCATIONS[shell_name()][0]


def _on_path(executable: str) -> str:
    """``executable`` found on ``PATH``, or its bare name when it is not --
    the platform's own exec error names the missing shell then."""
    return shutil.which(executable) or executable


def invocation(name: str, command: str, executable: str | None = None) -> list[str]:
    """The process invocation for one command line in one shell family.

    ``executable`` replaces the family's default binary, so a named or
    absolute path (``/opt/pwsh-bin-7.6/pwsh``, ``zsh``) runs where the
    platform's own name might not; ``None`` keeps it.
    """
    argv = list(_INVOCATIONS[name])
    if executable is not None:
        argv[0] = executable
    return [*argv, command]


#: What the shell spells in more ways than one, read alike (``shell_syntax``):
#: a stream-only redirect -- ``2>&1``, ``2>&-``, ``>&2``, ``<&-``, anything
#: onto ``/dev/null`` -- moves a stream without writing a file and blanks
#: whole, so neither its ``&`` nor its ``>`` cuts the line or trips a dynamic
#: look; the ``&`` of ``&>``/``&>>`` and the ``|`` of ``>|`` drop, leaving the
#: write operator they spell.
ALIKE = re.compile(r"[0-9]?(?:>&|<&)[0-9-]|[0-9&]?>>?[ \t]?/dev/null|&(?=>)|(?<=>)\|")


def blanked(command: str, quotes: str = "'\"") -> str:
    """``command``'s characters with what the shell takes as text -- the
    spans ``quotes`` opens, the body of an ``((...))`` arithmetic expansion,
    a comment -- replaced by spaces. ``quotes`` names the quote characters
    read as text; a quote outside it still holds its span together (a ``'``
    inside ``"…"`` opens nothing)."""
    chars = list(command)
    index, size = 0, len(command)

    def blank(start: int, stop: int) -> None:
        chars[start:stop] = " " * (stop - start)

    while index < size:
        char = command[index]
        if char == "\\" and index + 1 < size:
            index += 2
            continue
        if char in "'\"":
            end = index + 1
            while end < size:
                here = command[end]
                end += 1
                if char == '"' and here == "\\" and end < size:
                    end += 1
                    continue
                if here == char:
                    break
            if char in quotes:
                blank(index, end)
            index = end
            continue
        if char == "#" and (index == 0 or command[index - 1].isspace()):
            end = command.find("\n", index)
            end = size if end == -1 else end
            blank(index, end)
            index = end
            continue
        if command.startswith("((", index):
            depth, end = 2, index + 2
            while end < size and depth:
                if command[end] == "(":
                    depth += 1
                elif command[end] == ")":
                    depth -= 1
                end += 1
            blank(index, end)
            index = end
            continue
        index += 1
    return "".join(chars)


def shell_syntax(command: str, quotes: str = "'\"") -> str:
    """``command`` with what the shell takes as text -- quoted spans, the body
    of an ``((...))`` arithmetic expansion, a comment -- blanked to spaces,
    and the shell's look-alikes made alike (``ALIKE``, read off the view
    with every quote blanked, so a quoted ``2>&1`` stays text): length
    preserved, what remains is the shell's own syntax. ``quotes`` names the
    quote characters read as text; a quote outside it still holds its span
    together (a ``'`` inside ``"…"`` opens nothing)."""
    chars = list(blanked(command, quotes))
    full = chars if quotes == "'\"" else list(blanked(command, "'\""))
    for match in ALIKE.finditer("".join(full)):
        start, stop = match.span()
        chars[start:stop] = " " * (stop - start)
    return "".join(chars)


def shell_text(command: str) -> str:
    """``command`` as the tokenizer reads it: ``shell_syntax``'s blanking
    and likening with the quotes kept in place, so the words come out as
    the shell splits them and a comment or a stream redirect is gone."""
    return shell_syntax(command, "")


@dataclass(frozen=True)
class Segment:
    """One segment of a split line; ``piped`` when a pipe feeds it the
    previous segment's output."""

    text: str
    piped: bool = False


def segments(command: str) -> tuple[Segment, ...]:
    """The line split on bash's separators, quote-aware: a separator inside
    quotes is text.

    The separators are read off ``shell_syntax``'s view -- quoted spans,
    arithmetic and comments blanked, stream redirects and the write-redirect
    spellings likened, length preserved -- and each segment is cut out of the
    text with the quotes kept (``shell_text``). Empty segments drop. A line
    with one segment is a single command.
    """
    view = shell_syntax(command)
    text = shell_text(command)
    parts: list[Segment] = []
    start, index, piped = 0, 0, False
    while index < len(view):
        separator = next(
            (candidate for candidate in SEPARATORS["bash"] if view.startswith(candidate, index)),
            None,
        )
        if separator is None:
            index += 1
            continue
        piece = text[start:index].strip()
        if piece:
            parts.append(Segment(piece, piped))
        piped = separator in ("|", "|&")
        index += len(separator)
        start = index
    piece = text[start:].strip()
    if piece:
        parts.append(Segment(piece, piped))
    return tuple(parts)
