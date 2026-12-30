"""The shell contract: which shell runs, how it is invoked, what separates,
and how a command line's text is read.

``run_command`` executes a command line and the agent loop's command rules
parse the same line; both read the shell from this one module, so the
invocation, the separator rows, the working-directory resolution and the rules
can never disagree about who speaks or where the command runs. The choice is
the platform's -- bash on POSIX, PowerShell on Windows -- unless ``COCO_SHELL``
names the session's shell: a family name (``bash``, ``zsh``, ``sh``,
``powershell``/``pwsh``) or the path to that executable. The same variable is
what lets a session running under pwsh say so, since the platform cannot tell:
an agent started from pwsh in a POSIX box is still POSIX to ``os.name``.

This module is also the one implementation of the shell text vocabulary: the
command policy and the reviewer read the same blanking and splitting view
(``blanked``, ``shell_syntax``, ``shell_text``, ``segments``), so a quoted
separator, a comment or a stream redirect reads alike in both.
"""

import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The host path flavour, bound at import so a test patching ``os.name`` to
#: exercise Windows branches on POSIX still stats the host's own paths.
_PATH: type[Path] = type(Path())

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

#: PowerShell 5.1 writes its redirected stdout in the console OEM code page;
#: switching the console output encoding to UTF-8 first keeps PowerShell and
#: native child output decodable as UTF-8 by the host.
_POWERSHELL_UTF8 = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "


def family(shell: str) -> str:
    """The family a configured shell belongs to: ``bash`` or ``powershell``.

    ``shell`` is a family name, an executable's basename (``zsh``, ``pwsh``)
    or a path to either; an unknown one raises ``ValueError`` naming the
    supported families. Matching is on the casefolded basename with a
    trailing ``.exe`` dropped, so ``/opt/pwsh-bin-7.6/pwsh``,
    ``C:\\Program Files\\PowerShell\\7\\PowerShell.EXE`` and ``PWSH.EXE``
    all read as their family.
    """
    base = re.split(r"[\\/]", shell.strip())[-1].casefold().removesuffix(".exe")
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
    turning every command into an exec error. On Windows the extension is
    checked against ``PATHEXT`` (or ``shutil.which``) instead of the
    unreliable ``os.access(X_OK)``. An unset variable and an unsupported
    name alike fall back to the platform shell -- when that shell is
    PowerShell, ``pwsh`` covers a box without ``powershell`` -- or raise
    ``ValueError`` when no shell is installed either.
    """
    configured = _configured()
    if not configured:
        return _on_path(shell_name())
    family(configured)  # a name outside the table is a configuration error
    found = shutil.which(configured)
    if found is None:
        path = _PATH(configured).expanduser()
        if _executable(path):
            return str(path)
        raise ValueError(f"COCO_SHELL {configured!r}: no such executable")
    return found


def shell_executable() -> str:
    """The executable to start: ``COCO_SHELL``'s resolved path when one is
    configured, otherwise the family's plain name (``bash``,
    ``powershell``, or ``pwsh`` when PowerShell has no ``powershell`` on
    ``PATH``) for the platform's ``PATH`` to resolve."""
    if _configured():
        return shell_path()
    name = shell_name()
    names = _platform_names(name)
    if len(names) == 1:
        return names[0]
    return next((candidate for candidate in names if shutil.which(candidate) is not None), names[0])


def _platform_names(name: str) -> tuple[str, ...]:
    """The default executable names for one unconfigured shell family, in
    preference order: PowerShell prefers ``powershell`` and falls back to
    ``pwsh`` whenever ``powershell`` is absent; every other family has its
    one name."""
    primary = _INVOCATIONS[name][0]
    if name == "powershell":
        return (primary, "pwsh")
    return (primary,)


def _executable(path: Path) -> bool:
    """Whether ``path`` is an executable file: on POSIX, ``os.access`` says
    why; on Windows, an extension in ``PATHEXT`` -- ``os.access(X_OK)`` is
    unreliable there, reporting every readable file executable."""
    if not path.is_file():
        return False
    if os.name == "nt":
        suffix = path.suffix.casefold()
        pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD")
        extensions = {
            item.strip().casefold() if item.strip().startswith(".") else f".{item.strip().casefold()}"
            for item in pathext.split(";")
            if item.strip()
        }
        return suffix in extensions
    return os.access(path, os.X_OK)


def _on_path(name: str) -> str:
    """The platform shell for ``name`` found on ``PATH``, preferring the
    family's default binary and falling back to ``pwsh`` for an unconfigured
    PowerShell; its bare default name when not found -- the platform's own
    exec error names the missing shell then."""
    names = _platform_names(name)
    for candidate in names:
        found = shutil.which(candidate)
        if found is not None:
            return found
    return names[0]


def invocation(name: str, command: str, executable: str | None = None) -> list[str]:
    """The process invocation for one command line in one shell family.

    ``executable`` replaces the family's default binary, so a named or
    absolute path (``/opt/pwsh-bin-7.6/pwsh``, ``zsh``) runs where the
    platform's own name might not; ``None`` keeps it.
    """
    argv = list(_INVOCATIONS[name])
    if executable is not None:
        argv[0] = executable
    if name == "powershell" and not command.startswith(_POWERSHELL_UTF8):
        command = _POWERSHELL_UTF8 + command
    return [*argv, command]


def working_root(session_cwd: str = "", assembly_root: Path | None = None) -> Path:
    """The working tree a command runs in when the call declares no ``cwd``:
    the session's ``cwd`` when set, else the assembly root, else the process
    working directory. Resolved, so a symlinked root and its paths compare as
    one tree."""
    if session_cwd:
        return Path(session_cwd).resolve()
    if assembly_root is not None:
        return Path(assembly_root).resolve()
    return Path.cwd().resolve()


def work_dir(arguments: Mapping[str, Any], root: Path | None = None) -> Path:
    """``run_command``'s resolved working directory: ``cwd`` stripped, with
    ``~`` expanded and symlinks resolved -- ``root`` itself when empty or
    blank. A relative path is joined to ``root`` (the session/assembly root,
    the process working directory when absent), so ``cwd="src"`` is
    ``<root>/src``. The path has to be an existing directory inside ``root``
    or the platform temp directory: the result names where the command ran,
    so the place is one the session already owns. A path that is no directory
    -- a ``~user`` the machine has no user for too -- or outside both, is
    refused; a ``cwd`` of another type is refused too."""
    base = Path(root if root is not None else Path.cwd()).resolve()
    raw = arguments.get("cwd", "")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return base
    if not isinstance(raw, str):
        raise ValueError("cwd must be a directory path")
    shown = raw.strip()
    if os.name == "nt":
        shown = shown.replace("\\", "/")
    try:
        path = Path(shown).expanduser()
        if not path.is_absolute():
            path = base / path
        path = path.resolve()
    except RuntimeError as exc:
        # ``~nosuchuser``: no home directory to expand to.
        raise ValueError(f"cwd {shown!r} does not exist or is not a directory") from exc
    if not path.is_dir():
        raise ValueError(f"cwd {shown!r} does not exist or is not a directory")
    temp = Path(tempfile.gettempdir()).resolve()
    if not (path.is_relative_to(base) or path.is_relative_to(temp)):
        raise ValueError(
            f"cwd {shown!r} is outside the working tree {base.as_posix()} "
            f"and the temp directory {temp.as_posix()}"
        )
    return path


#: What the shell spells in more ways than one, read alike (``shell_syntax``):
#: a stream-only redirect -- ``2>&1``, ``2>&-``, ``>&2``, ``<&-``, anything
#: onto ``/dev/null`` -- moves a stream without writing a file and blanks
#: whole, so neither its ``&`` nor its ``>`` cuts the line or trips a dynamic
#: look; the ``&`` of ``&>``/``&>>`` and the ``|`` of ``>|`` drop, leaving the
#: write operator they spell.
ALIKE = re.compile(r"[0-9]?(?:>&|<&)[0-9-]|[0-9&]?>>?[ \t]?/dev/null|&(?=>)|(?<=>)\|")

#: PowerShell's redirect likening: ``2>&1`` and any stream redirect onto
#: ``$null`` (``2>$null``, ``>$null``) only move a stream -- ``$null`` is the
#: family's NUL -- so they blank whole. The variable matching is
#: case-insensitive as PowerShell variables are. ``&`` is left alone: at top
#: level it is the call operator, not a redirect prefix.
_POWERSHELL_ALIKE = re.compile(
    r"[0-9*]?>&[0-9]|[0-9*]?>>?[ \t]*\$null",
    re.IGNORECASE,
)

#: The likening pattern per shell family (``shell_syntax``).
_LIKEN: Mapping[str, re.Pattern[str]] = {
    "bash": ALIKE,
    "powershell": _POWERSHELL_ALIKE,
}

#: Characters that end a shell word: after one, an unquoted ``#`` begins a
#: comment. Whitespace is checked separately; these are the metacharacters
#: both families read as token boundaries (``;``/``&``/``|`` separate
#: commands, parentheses and braces open a construct, ``<``/``>`` start a
#: redirection). A ``#`` inside a word (``echo a#b``) stays text.
TOKEN_BREAKS = frozenset(";&|()<>{}")


def substitution_end(command: str, index: int) -> int:
    """The index just past the ``)`` closing the ``$(`` at ``index``.

    The substitution is scanned as its own shell context: a quote inside it
    holds its span, a backtick substitution is opaque, a nested ``$()``
    closes on its own ``)``, and a backslash takes the next character with
    it. An unterminated substitution runs to the end of ``command``.
    """
    return _substitution(command, index)[0]


def _backtick_end(command: str, index: int) -> int:
    """The index just past the backtick closing the span that opens at
    ``index``; a backslash takes the next character with it, so an escaped
    backtick stays inside and an escaped quote is text. An unterminated
    span runs to the end of ``command``."""
    size = len(command)
    end = index + 1
    while end < size:
        here = command[end]
        end += 1
        if here == "\\" and end < size:
            end += 1
            continue
        if here == "`":
            break
    return end


def _substitution(command: str, index: int) -> tuple[int, bool]:
    """``(end, closed)`` for the ``$(`` at ``index``: the index just past
    its closing ``)`` and whether that ``)`` was found."""
    size = len(command)
    end = index + 2
    depth = 1
    while end < size and depth:
        char = command[end]
        if char == "\\" and end + 1 < size:
            end += 2
            continue
        if char == "`":
            end = _backtick_end(command, end)
            continue
        if char == "$" and end + 1 < size and command[end + 1] == "'":
            end += 2
            while end < size:
                here = command[end]
                end += 1
                if here == "\\" and end < size:
                    end += 1
                    continue
                if here == "'":
                    break
            continue
        if char == "'":
            end += 1
            while end < size:
                here = command[end]
                end += 1
                if here == "'":
                    break
            continue
        if char == '"':
            end = _double_quoted_end(command, end)
            continue
        if char == "$" and end + 1 < size and command[end + 1] == "(":
            end = _substitution(command, end)[0]
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        end += 1
    return end, depth == 0


def _double_quoted_end(command: str, index: int) -> int:
    """The index just past the ``"`` closing the bash double-quoted span at
    ``index``; a nested ``$()`` is scanned in its own context and a backtick
    substitution is opaque, so a quote inside either does not close the
    span."""
    size = len(command)
    end = index + 1
    while end < size:
        here = command[end]
        end += 1
        if here == "\\" and end < size:
            end += 1
            continue
        if here == '"':
            break
        if here == "`":
            end = _backtick_end(command, end - 1)
            continue
        if here == "$" and end < size and command[end] == "(":
            end = _substitution(command, end - 1)[0]
    return end


def _arithmetic_end(command: str, index: int) -> int:
    """The index just past the ``))`` closing the bash arithmetic expansion
    or command whose ``((`` opens at ``index``.

    A nested ``$(...)`` or backtick substitution is skipped whole, so a
    parenthesis inside it never closes the arithmetic early; an unterminated
    span runs to the end of ``command``.
    """
    size = len(command)
    depth, end = 2, index + 2
    while end < size and depth:
        char = command[end]
        if char == "\\" and end + 1 < size:
            end += 2
            continue
        if char == "`":
            end = _backtick_end(command, end)
            continue
        if char == "$" and end + 1 < size and command[end + 1] == "(":
            end = _substitution(command, end)[0]
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        end += 1
    return end


def _blank_arithmetic(command: str, start: int, end: int, quotes: str, shell: str) -> list[str]:
    """``command[start:end]`` (the ``((...))`` opening at ``start``) with the
    arithmetic text blanked and every command substitution inside it kept
    visible the way the unquoted ``$(...)`` branch reads its body: the
    ``$(`` and ``)`` delimiters stay, the body is blanked by its own quote
    rules, and a backtick span keeps its backticks around its blanked body.
    ``end`` is the span end ``_arithmetic_end`` found. A bare ``((...))``
    command keeps its delimiters, so the split line carries it as a segment
    of its own instead of losing the command; a ``$((...))`` expansion is
    part of its word and stays blanked whole."""
    chars = [" "] * (end - start)
    if start == 0 or command[start - 1] != "$":
        chars[0] = "("
        chars[1] = "("
        if command[end - 2 : end] == "))":
            chars[end - start - 2] = ")"
            chars[end - start - 1] = ")"
    index, stop = start + 2, end
    while index < stop:
        char = command[index]
        if char == "\\" and index + 1 < stop:
            index += 2
            continue
        if char == "`":
            close = min(_backtick_end(command, index), stop)
            closed = close > index + 1 and command[close - 1] == "`"
            inner = command[index + 1 : close - 1 if closed else close]
            rendered = "`" + blanked(inner, quotes, shell) + ("`" if closed else "")
            chars[index - start : index - start + len(rendered)] = list(rendered)
            index = close
            continue
        if char == "$" and index + 1 < stop and command[index + 1] == "(":
            if command.startswith("$((", index):
                nested_end = min(_arithmetic_end(command, index + 1), stop)
                chars[index + 1 - start : nested_end - start] = _blank_arithmetic(
                    command, index + 1, nested_end, quotes, shell
                )
                index = nested_end
                continue
            sub_end, closed = _substitution(command, index)
            if sub_end > stop:
                sub_end, closed = stop, False
            inner = command[index + 2 : sub_end - 1 if closed else sub_end]
            rendered = "$(" + blanked(inner, quotes, shell) + (")" if closed else "")
            chars[index - start : index - start + len(rendered)] = list(rendered)
            index = sub_end
            continue
        if char == "$" and index + 1 < stop and command[index + 1] == "'":
            close = index + 2
            while close < stop:
                here = command[close]
                close += 1
                if here == "\\" and close < stop:
                    close += 1
                    continue
                if here == "'":
                    break
            index = close
            continue
        index += 1
    return chars


def blanked(command: str, quotes: str = "'\"", shell: str = "bash") -> str:
    """``command``'s characters with what the shell takes as text -- the
    spans ``quotes`` opens, the body of a bash ``((...))`` arithmetic
    expansion, the body of a bash ``$(...)`` command substitution, a
    comment -- replaced by spaces. ``quotes`` names the quote characters read
    as text; a quote outside it still holds its span together (a ``'``
    inside ``"…"`` opens nothing). A ``$(...)`` is scanned as its own
    context: its body is blanked by its own quote rules, and a quote inside
    it never opens or closes an outer span. A ``$(...)`` inside a
    double-quoted span is read the same way -- its delimiters and blanked
    body stay visible so the inner commands reach ``segments``, while the
    rest of the quoted span is text. An arithmetic expansion's body
    is read the same way: a ``$(...)`` or backtick command substitution
    inside ``$((...))`` or ``((...))`` stays visible as ``$(`` ... ``)`` or
    a backtick span around its blanked body, since bash runs it. A bare
    ``((...))`` command keeps its delimiters, so it stays visible as its own
    segment; a ``$((...))`` expansion stays blanked whole as part of its word.
    An unquoted
    ``#`` at a word start (line start, after whitespace, or after a
    token-breaking character such as ``;``, ``|`` or ``&``) begins a comment
    to the end of its line; ``echo a#b`` keeps its ``#`` as text.

    ``shell`` selects the family's lexing: bash reads ``\\`` as the escape,
    a double-quoted ``\\"`` as an escaped quote, and a ``$'...'`` ANSI-C
    quoted span with backslash escapes to its closing unescaped ``'``;
    PowerShell reads a backtick as the escape, ``''``/``""`` inside a
    single/double-quoted span as a literal quote, and leaves ``\\`` an
    ordinary character (the default is bash, keeping existing callers on the
    POSIX rules).
    """
    if family(shell) == "powershell":
        return _blanked_powershell(command, quotes)
    chars = list(command)
    index, size = 0, len(command)
    at_token_start = True

    def blank(start: int, stop: int) -> None:
        chars[start:stop] = " " * (stop - start)

    while index < size:
        char = command[index]
        if char == "\\" and index + 1 < size:
            index += 2
            at_token_start = False
            continue
        if char == "$" and index + 1 < size and command[index + 1] == "'":
            end = index + 2
            while end < size:
                here = command[end]
                end += 1
                if here == "\\" and end < size:
                    end += 1
                    continue
                if here == "'":
                    break
            if "'" in quotes:
                blank(index, end)
            index = end
            at_token_start = False
            continue
        if char in "'\"":
            end = index + 1
            nested: list[tuple[int, int, bool]] = []
            while end < size:
                here = command[end]
                end += 1
                if char == '"' and here == "\\" and end < size:
                    end += 1
                    continue
                if char == '"' and here == "$" and end < size and command[end] == "(":
                    close, closed = _substitution(command, end - 1)
                    if not command.startswith("$((", end - 1):
                        nested.append((end - 1, close, closed))
                    end = close
                    continue
                if char == '"' and here == "`":
                    end = _backtick_end(command, end - 1)
                    continue
                if here == char:
                    break
            if char in quotes:
                blank(index, end)
                for start, close, closed in nested:
                    stop = close - 1 if closed else close
                    chars[start : start + 2] = "$("
                    chars[start + 2 : stop] = list(blanked(command[start + 2 : stop], quotes, shell))
                    if closed:
                        chars[stop] = ")"
            index = end
            at_token_start = False
            continue
        if command.startswith("$(", index) and not command.startswith("$((", index):
            end, closed = _substitution(command, index)
            stop = end - 1 if closed else end
            chars[index + 2 : stop] = list(blanked(command[index + 2 : stop], quotes, shell))
            index = end
            at_token_start = False
            continue
        if char == "#" and at_token_start:
            end = command.find("\n", index)
            end = size if end == -1 else end
            blank(index, end)
            index = end
            at_token_start = True
            continue
        if command.startswith("((", index):
            end = _arithmetic_end(command, index)
            chars[index:end] = _blank_arithmetic(command, index, end, quotes, shell)
            index = end
            at_token_start = False
            continue
        at_token_start = char.isspace() or char in TOKEN_BREAKS
        index += 1
    return "".join(chars)


def _blanked_powershell(command: str, quotes: str) -> str:
    """PowerShell's ``blanked`` view: backtick escapes (unquoted and inside a
    double-quoted span), doubled quotes inside a quoted span, ``#`` comments,
    and no backslash, ``$()`` or backtick-substitution lexing."""
    chars = list(command)
    index, size = 0, len(command)
    at_token_start = True

    def blank(start: int, stop: int) -> None:
        chars[start:stop] = " " * (stop - start)

    while index < size:
        char = command[index]
        if char == "`" and index + 1 < size:
            index += 2
            at_token_start = False
            continue
        if char == "'":
            end = index + 1
            while end < size:
                if command[end] == "'":
                    if end + 1 < size and command[end + 1] == "'":
                        end += 2
                        continue
                    end += 1
                    break
                end += 1
            if char in quotes:
                blank(index, end)
            index = end
            at_token_start = False
            continue
        if char == '"':
            end = index + 1
            while end < size:
                here = command[end]
                if here == "`" and end + 1 < size:
                    end += 2
                    continue
                if here == '"':
                    if end + 1 < size and command[end + 1] == '"':
                        end += 2
                        continue
                    end += 1
                    break
                end += 1
            if char in quotes:
                blank(index, end)
            index = end
            at_token_start = False
            continue
        if char == "#" and at_token_start:
            end = command.find("\n", index)
            end = size if end == -1 else end
            blank(index, end)
            index = end
            at_token_start = True
            continue
        at_token_start = char.isspace() or char in TOKEN_BREAKS
        index += 1
    return "".join(chars)


def shell_syntax(command: str, quotes: str = "'\"", shell: str = "bash") -> str:
    """``command`` with what the shell takes as text -- quoted spans, the body
    of a bash ``((...))`` arithmetic expansion, a comment -- blanked to
    spaces, except that a command substitution inside ``$((...))`` or
    ``((...))`` stays visible, and the family's look-alikes made alike
    (``ALIKE`` for bash, ``$null``/redirect likening for PowerShell, read off
    the view with every quote blanked, so a quoted ``2>&1`` stays text):
    length preserved, what remains is the shell's own syntax. ``quotes``
    names the quote characters read as text; a quote outside it still holds
    its span together (a ``'`` inside ``"…"`` opens nothing)."""
    name = family(shell)
    chars = list(blanked(command, quotes, shell=name))
    full = chars if quotes == "'\"" else list(blanked(command, "'\"", shell=name))
    for match in _LIKEN[name].finditer("".join(full)):
        start, stop = match.span()
        chars[start:stop] = " " * (stop - start)
    return "".join(chars)


def shell_text(command: str, shell: str = "bash") -> str:
    """``command`` as the tokenizer reads it: ``shell_syntax``'s blanking
    and likening with the quotes kept in place, so the words come out as
    the shell splits them and a comment or a stream redirect is gone."""
    return shell_syntax(command, "", shell=shell)


def invoked_views(text: str, shell: str = "bash") -> tuple[str, ...]:
    """The rule-matching views of one command segment.

    Bash answers the segment as written: its spelling is its own vocabulary.
    PowerShell answers the segment as written plus, when different, the
    canonical view with any leading call or dot-source operator (``& cmd``,
    ``. cmd``) and the quotes around the first token (``& 'Remove-Item'
    ...``) stripped. A rule is tested against every view, so a rule written
    for either spelling matches and an operator-shaped rule still sees the
    raw segment. Only the first token is unquoted: later arguments keep
    their quoting as written.
    """
    name = family(shell)
    if name != "powershell":
        return (text,)
    canonical = _powershell_invoked(text)
    return (text,) if canonical == text else (text, canonical)


def _powershell_invoked(text: str) -> str:
    """``text`` without a leading PowerShell call/dot-source operator and
    the quotes around its first token, or ``text`` unchanged when neither is
    present."""
    rest = text.strip()
    changed = rest != text
    while len(rest) >= 2 and rest[0] in "&." and (
        rest[1].isspace() or (rest[0] == "&" and rest[1] in "'\"")
    ):
        rest = rest[1:].lstrip()
        changed = True
    unquoted = _unquote_first_token(rest)
    if unquoted != rest:
        changed = True
        rest = unquoted
    return rest if changed else text


def _unquote_first_token(text: str) -> str:
    """``text`` with its first token's surrounding quotes removed, when that
    token is wholly quoted and ends at a word boundary; otherwise unchanged.
    A doubled quote inside the token is the family's literal quote."""
    if not text or text[0] not in "'\"":
        return text
    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            if index + 1 < len(text) and text[index + 1] == quote:
                chars.append(quote)
                index += 2
                continue
            rest = text[index + 1 :]
            if not rest or rest[0].isspace():
                return "".join(chars) + rest
            return text
        chars.append(char)
        index += 1
    return text


@dataclass(frozen=True)
class Segment:
    """One segment of a split line; ``piped`` when a pipe feeds it the
    previous segment's output."""

    text: str
    piped: bool = False


def segments(command: str, shell: str = "bash") -> tuple[Segment, ...]:
    """The line split on ``shell``'s separators, quote-aware: a separator
    inside quotes is text.

    The separators are read off ``shell_syntax``'s view -- quoted spans,
    arithmetic and comments blanked, stream redirects and the write-redirect
    spellings likened, length preserved -- and each segment is cut out of the
    text with the quotes kept (``shell_text``). The family defaults to bash,
    so existing callers keep the POSIX row; PowerShell's row has no ``&``
    (top-level it is the call operator) and reads backtick escapes and
    doubled single quotes instead. Empty segments drop. A line with one
    segment is a single command.
    """
    name = family(shell)
    view = shell_syntax(command, shell=name)
    text = shell_text(command, shell=name)
    separators = SEPARATORS[name]
    escape = "`" if name == "powershell" else "\\"
    parts: list[Segment] = []
    start, index, piped = 0, 0, False
    while index < len(view):
        if view[index] == escape and index + 1 < len(view):
            index += 2
            continue
        separator = next(
            (candidate for candidate in separators if view.startswith(candidate, index)),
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
