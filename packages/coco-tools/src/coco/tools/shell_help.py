"""``shell_help``: how the session's shell documents a command.

The two shell families answer "what does this command do" in different
places, and a model carrying one family's habit into the other gets it wrong
-- a ``man`` page does not exist for a PowerShell cmdlet, and a bash builtin
has no ``Get-Help`` topic. The family is read from the same
``coco.api.shells`` contract ``run_command`` starts, so the answer can never
describe a shell the session does not run.

Two sources, in order:

1. The machine's own lookup -- ``help`` for a bash builtin, ``man`` for the
   rest of the bash family, ``Get-Help <command> -Full`` under PowerShell --
   when it is installed and has the topic.
2. The tldr pages, fetched as Markdown from the tldr-pages tree, when the
   local lookup has nothing. A PowerShell command lives in ``pages/windows/``;
   a POSIX one in ``pages/common/`` first, then ``pages/osx/`` on macOS, then
   ``pages/linux/``. File names are looked up lowercased, because the
   repository lowercases them.

The fetch goes through ``web_fetch`` -- the tool that owns fetching, as
``run_command``'s own guidance says -- so a deployment's fetch settings,
User-Agent and error shapes apply here too; this module never reaches the
network itself.

The result names its source, so the model knows whether it read the machine
or the community pages. A command neither source knows is an error naming
both, never an invented page.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Awaitable, Callable, Mapping
from pathlib import PureWindowsPath
from typing import Any

import anyio

from coco.api.shells import shell_name

#: One page fetched through ``web_fetch``: its ``run`` takes the tool's
#: argument mapping and answers the page's text.
FetchPage = Callable[[Mapping[str, Any]], Awaitable[str]]

#: Where the tldr pages live: ``<base>/<context>/<command>.md``. The
#: repository is what the ``tldr`` clients sync from, one file per command,
#: so a plain GET is the whole lookup. ``ShellHelp`` takes the base from the
#: ``tools`` section, so a deployment can point at a mirror or a local cache.
TLDR_PAGES = "https://raw.githubusercontent.com/tldr-pages/tldr/main/pages"

#: The contexts a command's page can live in, per family, in lookup order:
#: ``common`` holds the cross-platform pages (``cd``, ``grep``, ``tar``),
#: cmdlets are Windows-only and live in ``windows``, and ``linux`` holds the
#: pages for a command that exists there alone. macOS inserts ``osx`` after
#: ``common`` in ``_tldr_contexts``.
TLDR_CONTEXTS: Mapping[str, tuple[str, ...]] = {
    "bash": ("common", "linux"),
    "powershell": ("windows", "common"),
}


def _tldr_contexts(shell: str) -> tuple[str, ...]:
    """The contexts to try for one shell family on this host: a bash lookup
    on macOS prefers its ``osx`` pages over the Linux ones."""
    contexts = TLDR_CONTEXTS[shell]
    if shell == "bash" and sys.platform == "darwin":
        return (contexts[0], "osx", *contexts[1:])
    return contexts


#: How long one local lookup or one page fetch may take before it is
#: abandoned: a help query that hangs must not hold the turn.
_HELP_TIMEOUT = 20.0

#: The default cap on one result, in characters; the page is cut at a line
#: boundary with a note when it runs longer.
_TLDR_CHARS = 6000

#: The bash builtins ``help`` answers for and ``man`` does not; the list is
#: what ``help`` with no argument prints, trimmed to the ones a command line
#: actually reaches for.
_BUILTINS = frozenset(
    {
        "alias",
        "bg",
        "break",
        "cd",
        "command",
        "continue",
        "echo",
        "eval",
        "exec",
        "exit",
        "export",
        "fg",
        "getopts",
        "hash",
        "help",
        "jobs",
        "kill",
        "let",
        "local",
        "printf",
        "pwd",
        "read",
        "readonly",
        "return",
        "set",
        "shift",
        "shopt",
        "source",
        "test",
        "times",
        "trap",
        "type",
        "ulimit",
        "umask",
        "unalias",
        "unset",
        "wait",
    }
)

#: The command name a page is looked up by: one word, no path, no flags.
_COMMAND = re.compile(r"^[A-Za-z0-9_.:+-]+$")


def _command_name(command: str) -> str:
    """The command as a page is named: a stripped bare word -- ``ls``,
    ``git``, ``Get-ChildItem``. A path, a whole line or an option-like name is
    not one, and the caller refuses it with the reason."""
    name = command.strip()
    return name if name and not name.startswith("-") and _COMMAND.match(name) else ""


def _tldr_urls(name: str, shell: str, base: str) -> list[str]:
    """The page URLs to try for one command, in the family's context order.
    The repository lowercases its file names, so the name is matched that
    way."""
    slug = name.lower()
    return [f"{base}/{context}/{slug}.md" for context in _tldr_contexts(shell)]


def _is_bash(executable: str) -> bool:
    """Whether the executable is bash itself, under its POSIX name or its
    Windows ``bash.exe`` -- a full path is accepted either way, with either
    separator, so a config naming a Windows path is understood on any host."""
    return PureWindowsPath(executable).stem.casefold() == "bash"


def _local_bash(executable: str, name: str) -> str:
    """``help`` for a bash builtin and ``man`` for the rest, as the machine
    has them; empty when neither answers."""
    if name in _BUILTINS and _is_bash(executable):
        try:
            done = subprocess.run(
                [executable, "-c", f"help {name}"],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_HELP_TIMEOUT,
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            done = None
        if done is not None and done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    if shutil.which("man") is not None:
        try:
            done = subprocess.run(
                ["man", "-P", "cat", "--", name],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_HELP_TIMEOUT,
                env={**os.environ, "MANPAGER": "cat", "PAGER": "cat"},
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            done = None
        if done is not None and done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    return ""


def _local_powershell(executable: str, name: str) -> str:
    """``Get-Help <name> -Full`` for one cmdlet; empty when the machine has
    no help for it -- help may be uninstalled (``Update-Help``)."""
    try:
        done = subprocess.run(
            [
                executable,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                f"[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Help '{name}' -Full",
            ],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_HELP_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return ""
    if done.returncode != 0:
        return ""
    text = done.stdout.strip()
    # An uninstalled help answers with a sentence about ``Update-Help``
    # rather than the topic: that is not documentation.
    if not text or "Update-Help" in text or "could not find" in text:
        return ""
    return text


def _local(executable: str, name: str, shell: str) -> str:
    """The machine's own documentation for one command, empty when it has
    none."""
    if shell == "bash":
        return _local_bash(executable, name)
    return _local_powershell(executable, name)


async def _page(fetch: FetchPage, url: str) -> str:
    """One tldr page through ``web_fetch``; an HTTP 404 is the "not here"
    answer, any other failure raises with the URL named. A raw ``.md`` page
    is plain text, so ``web_fetch`` hands it back verbatim -- no extractor
    sits between the page and the model."""
    try:
        return await fetch({"url": url})
    except ValueError as exc:
        if "HTTP 404" in str(exc):
            return ""
        raise


def _trim(text: str, limit: int) -> str:
    """``text`` capped at ``limit`` characters, cut at a line boundary with a
    note saying so."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = cut.rfind("\n")
    if boundary > limit // 2:
        cut = cut[:boundary]
    return cut + "\n… (clipped; the page continues)"


class ShellHelp:
    """``shell_help``: a command's documentation, from the session's shell.

    The machine's own lookup comes first -- its answer is the version that is
    installed -- and the tldr pages answer when it has none. The result names
    which source it read and for which family.
    """

    def __init__(
        self,
        executable: str,
        shell: str,
        pages: str = TLDR_PAGES,
        max_chars: int = _TLDR_CHARS,
        *,
        fetch: FetchPage,
    ) -> None:
        self._executable = executable
        self._shell = shell
        self._pages = pages.rstrip("/")
        self._max_chars = max_chars
        #: The page fetch is the assembly's ``web_fetch`` tool, handed in:
        #: fetching belongs to that tool, and this one never opens the
        #: network itself.
        self._fetch = fetch
        self.name = "shell_help"
        self.description = (
            "Look up how a command works in the session's shell and return "
            "its documentation: the machine's own help first (help for a "
            "bash builtin, man for a program, Get-Help for a PowerShell "
            "cmdlet), then the tldr page when the machine has none. The "
            "result names its source. Use it instead of running man, --help "
            "or Get-Help through run_command."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": (
                        "one command name, a bare word: ls, git, Get-ChildItem "
                        "-- not a path and not a whole command line"
                    ),
                },
            },
            "required": ["command"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        raw = str(arguments.get("command", ""))
        name = _command_name(raw)
        if not name:
            raise ValueError(f"shell_help takes one bare command name, not {raw!r}")
        text = await anyio.to_thread.run_sync(_local, self._executable, name, self._shell)
        if text:
            return _trim(f"[{self._label(name)}] {name}\n{text}", self._max_chars)
        if not self._pages:
            raise ValueError(
                f"shell_help: no {self._shell} documentation for {name!r} on this "
                "machine, and the tldr lookup is off (tools.shell_help_pages is empty)"
            )
        for url in _tldr_urls(name, self._shell, self._pages):
            page = await _page(self._fetch, url)
            if not page.strip():
                continue
            source = url[len(self._pages) + 1 :] if url.startswith(self._pages + "/") else url
            return _trim(f"[tldr: {source}]\n{page.strip()}", self._max_chars)
        raise ValueError(
            f"shell_help: no {self._shell} documentation for {name!r} -- neither "
            f"the machine's help nor the tldr pages ({', '.join(_tldr_contexts(self._shell))}) "
            "know that command"
        )

    def _label(self, name: str) -> str:
        """The source word a machine answer leads with: ``help`` for a bash
        builtin, ``man`` for a program, ``Get-Help`` for a cmdlet."""
        if self._shell == "powershell":
            return "Get-Help"
        return "help" if name in _BUILTINS else "man"
