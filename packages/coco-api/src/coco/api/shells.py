"""The shell contract: which shell runs, how it is invoked, what separates,
and how a command line's text is read.

``run_command`` executes a command line and the agent loop's command rules
parse the same line; both read the shell from this one module, so the
invocation, the separator rows and the rules can never disagree about who
speaks. The choice is the platform's: bash on POSIX, PowerShell on Windows.

This module is also the one implementation of the shell text vocabulary: the
command policy and the reviewer read the same blanking and splitting view
(``blanked``, ``shell_syntax``, ``shell_text``, ``segments``), so a quoted
separator, a comment or a stream redirect reads alike in both.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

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
