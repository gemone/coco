"""The built-in toolset: what a coding agent needs on the working tree.

Third parties contribute their own tools through the same extension point;
this module is the bundled set -- one flat module, no framework. Tools raise
on failure (the loop turns the exception into the result text) and clip
huge-but-valid output instead of refusing it.
"""

import contextlib
import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath
from subprocess import PIPE
from types import MappingProxyType
from typing import Annotated, Any

import anyio
import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import ContractViolation
from coco.api.files import atomic_write_bytes
from coco.api.hooks import (
    TOOL_REFUSAL_PREFIXES,
    CommandSpec,
    CommandVerdict,
    RoundCall,
    TurnNotesSpec,
    WriteSpec,
    hookimpl,
)
from coco.api.models import Event, Session
from coco.api.provider import ModelSpec
from coco.api.tasks import (
    TASK_EVENT_KINDS,
    TASK_FINISHED,
    TASK_STARTED,
    TASK_UPDATED,
    BackgroundTasks,
    TaskInfo,
)
from coco.api.tools import Tool, ToolPlugin
from coco.api.shells import (
    Segment,
    invocation,
    segments,
    shell_executable,
    shell_name,
    shell_syntax,
    shell_text,
    work_dir,
    working_root,
)
from coco.tools.document import ReadDocument
from coco.tools.ignore import walk_files
from coco.tools.resources import TaskController
from coco.tools.shell_help import ShellHelp
from coco.tools.textfile import (
    DecodeError,
    TextFile,
    decode,
    encode_new,
    normalize_lf,
)
from coco.tools.views import ToolDisplaySpec, ToolDisplays, _peel
from coco.tools.web import WebFetchTool

#: ``run_command`` head-clips each output stream to this many characters.
_OUTPUT_LIMIT = 30_000
#: Bytes ``run_command`` retains per output stream while draining: enough to
#: decode the ``_OUTPUT_LIMIT``-character prefix ``_head`` returns, even in
#: worst-case 4-byte UTF-8.
_OUTPUT_BYTE_LIMIT = 4 * _OUTPUT_LIMIT
#: ``read_file`` keeps at most this many lines and this many bytes per call.
_READ_LINES = 2_000
_READ_BYTES = 256 * 1024
#: ``grep`` scans at most this many files, this many bytes per file (larger
#: files are skipped), and returns at most this many hits.
_HITS = 200
_FILES = 2_000
_FILE_BYTES = 1024 * 1024
#: ``glob`` lists at most this many paths per call.
_GLOBS = 200
#: ``run_command``'s default foreground timeout, in seconds.
_DEFAULT_TIMEOUT = 60.0
#: The longest foreground run ``run_command`` accepts; longer work belongs to
#: a background task, where no turn waits on it. The ``timeout_cap`` default.
_FOREGROUND_CAP = 180.0
#: How long ``run_command`` waits for its drains after the shell exits; a
#: background child holding the pipe must not hold the result.
_DRAIN_GRACE = 0.2
#: How long ``_kill_group`` gives a process group to exit after ``SIGTERM``
#: before escalating to ``SIGKILL``.
_KILL_GRACE = 1.0
#: How often ``_kill_group`` checks whether the group is still alive while it
#: waits out ``_KILL_GRACE``.
_KILL_POLL = 0.05
#: The most diff lines one ``write_file``/``edit_file`` result carries; the
#: rest fold into a count.
_DIFF_LINES = 30


#: Whether process groups and path separators follow the Windows rules;
#: patched by tests to exercise the Windows branches on any host.
_WINDOWS = os.name == "nt"

#: Tools whose result carries a file patch the change note reads.
_CHANGE_TOOLS = frozenset({"write_file", "edit_file"})


def _changed_file(
    tool: str, arguments: str, result: str
) -> tuple[str, str, int, int] | None:
    """The (path, verb, added, removed) a finished write/edit result carries,
    or ``None`` for anything else -- an error, a call that does not name a
    path, or a result with no patch below its head line."""
    if tool not in _CHANGE_TOOLS or not result:
        return None
    if result.startswith(TOOL_REFUSAL_PREFIXES):
        return None
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return None
    path = parsed.get("path") if isinstance(parsed, dict) else None
    if not isinstance(path, str) or not path:
        return None
    head, _, patch = result.partition("\n")
    if tool == "write_file" and head.startswith("created "):
        lines = re.search(r"\((\d+) lines,", head)
        return path, "created", int(lines[1]) if lines is not None else 0, 0
    if not patch.strip():
        return None
    lines, _ = _peel(patch)
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    verb = "wrote" if tool == "write_file" else "edited"
    return path, verb, added, removed


class ToolsConfig(Section, frozen=True):
    """The ``tools`` section: the built-in toolset's knobs.

    ``timeout_cap`` is the longest foreground run ``run_command`` accepts, in
    seconds (greater than 0; default 180): a call's ``timeout`` is capped at
    it with a note naming the cap, and longer work belongs to a background
    task, which ignores it. ``intercept_commands`` (default true) keeps the
    command policy on -- a read is served by the file tools, a write, a
    heredoc input, a ``curl`` or a directory change (``cd``, ``pushd``,
    ``popd``: the directory is ``cwd``'s to declare) is refused with
    the dedicated tool named, chains included, and the first
    ``command_policy`` verdict wins, so a deployment's own policy outranks
    the built-in one; false turns every policy off. ``shell_help_pages`` is
    the base URL ``shell_help`` fetches tldr pages from (default the
    tldr-pages repository's raw tree), so a deployment can point at a mirror
    or a local cache; an empty string leaves only the machine's own help.
    """

    timeout_cap: Annotated[float, msgspec.Meta(gt=0)] = _FOREGROUND_CAP
    intercept_commands: bool = True
    shell_help_pages: str = "https://raw.githubusercontent.com/tldr-pages/tldr/main/pages"


#: Shell syntax whose effect cannot be read from the words alone: a
#: substitution or a glob (pipes and chains are split before this look, see
#: ``segments``). Quoted text is the shell's text, not its syntax, so the
#: look runs on ``shell_syntax``'s view. The policy stays out of these --
#: they run as written.
_SHELL_DYNAMIC = frozenset("|&;$`*?[]{}()\n")

#: Character devices that serve the machine rather than the work, named in
#: POSIX spelling: Git Bash on Windows understands these names in its shell
#: while Python cannot resolve them there.
_POSIX_DEVICES = frozenset(
    {"/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty"}
)

#: Commands whose whole effect is writing their redirect target: ``:`` and
#: ``true`` write nothing else, ``echo``/``printf`` their text, ``cat``/
#: ``nl``/``sort``/``uniq``/``base64`` their input or files.
_REDIRECT_WRITERS = frozenset(
    {":", "true", "false", "echo", "printf", "cat", "nl", "sort", "uniq", "base64"}
)

#: The heredoc and here-string operators feeding content into a command:
#: ``<<``, ``<<-`` and ``<<<`` followed by a delimiter word -- a name, a
#: quoted name, ``$NAME`` or ``${NAME}`` for a variable one. A left shift in
#: arithmetic (``$(( x << 2 ))``) and a ``<<`` inside quotes are neither --
#: ``shell_syntax`` blanks both before the look.
_HEREDOC = re.compile(r"(?:<<-|<<<|<<)\s*(?=[A-Za-z0-9_$\"'\\])")

#: Readers that take what the previous segment printed when they name no
#: file of their own -- a pipe's filters. A served source makes them drop
#: off the serve: the model gets the whole text instead of a view of it.
_FILTERS = frozenset(
    {"cat", "head", "tail", "grep", "sed", "awk", "nl", "wc", "cut", "sort", "uniq", "tr"}
)

#: The heads whose file operands the policy serves through the file tools.
#: An absolute or ``~``-relative operand under them is left to the shell:
#: the file tools resolve against the working tree, so the serve would
#: read elsewhere or fail.
_READERS = frozenset({"cat", "head", "tail", "nl", "ls", "grep", "awk"})

#: ``python``, ``python3``, ``python3.12``: the interpreter whose ``-c`` code
#: the policy reads for a file opened to write.
_PYTHON = re.compile(r"python(?:\d+(?:\.\d+)*)?")

#: ``open(..., 'w')`` in interpreter code: a write mode as the second
#: argument or through ``mode=``, whatever the first argument holds.
_OPEN_WRITE = re.compile(
    r"""open\(.{0,200}?,\s*(?:mode\s*=\s*)?['"][wax][b+]*['"]\s*[,)]""", re.DOTALL
)

#: The in-place editing flag of ``sed`` and ``perl``: alone or clustered as
#: ``-i``, ``-ni``, ``-pi``, suffixed as ``-i.bak``; ``--in-place`` apart.
_INPLACE = re.compile(r"-[a-zA-Z]*i[a-zA-Z0-9.]*")

#: ``sed -n 'N,Mp'``: a line range, ``$`` as the last line.
_SED_RANGE = re.compile(r"(\d+)(?:,(\$|\d+))?p")

#: ``awk`` programs that print whole lines: ``{print}``, ``$0``, ``1``.
_AWK_WHOLE = re.compile(r"\{?\s*(?:print(?:\s+\$0)?|\$0)\s*\}?")

#: ``awk`` programs that select lines by number.
_AWK_RANGE = re.compile(r"NR\s*(>=|<=|==)\s*(\d+)(?:\s*&&\s*NR\s*<=\s*(\d+))?")

#: ``curl`` flags that send more than a GET -- data, forms, uploads, a
#: method -- and the ones that write a file. Each is refused with
#: ``web_fetch`` named.
_CURL_UPLOAD = frozenset(
    {
        "-d", "--data", "--data-raw", "--data-binary", "--data-urlencode", "--data-ascii",
        "-F", "--form", "--form-string", "-T", "--upload-file", "-X", "--request", "--json",
    }
)
_CURL_WRITES = frozenset(
    {
        "-o", "--output", "-O", "--remote-name", "-J", "--remote-header-name",
        "-D", "--dump-header", "-c", "--cookie-jar",
    }
)
#: The flags of a plain GET: silent, show-error, location, insecure, fail,
#: compressed, globoff, verbose, disable; and the ones that take a value (a
#: header, a user agent, a time limit, a referer). A flag in neither set
#: leaves the line alone.
_CURL_PLAIN = frozenset(
    {
        "-s", "--silent", "-S", "--show-error", "-L", "--location", "-k", "--insecure",
        "-f", "--fail", "--compressed", "-g", "--globoff", "-v", "--verbose", "-q", "--disable",
    }
)
_CURL_VALUED = frozenset(
    {
        "-H", "--header", "-A", "--user-agent", "-m", "--max-time", "-e", "--referer",
        "--connect-timeout",
    }
)

#: The refusal texts, one line of guidance each: the tool that does the job,
#: never a recap of the command.
_WRITE_GUIDANCE = "write files with write_file"
_EDIT_GUIDANCE = "edits belong to edit_file"
_FETCH_GUIDANCE = "fetch pages with web_fetch"
_UPLOAD_GUIDANCE = "fetch pages with web_fetch — uploads are not supported here"
_CWD_GUIDANCE = "run_command runs in cwd — set it instead of cd"

#: A directory change at the head of a segment: ``cd``, ``pushd``, ``popd``
#: ending at a word boundary -- ``cd$IFS/tmp`` reads as ``cd``, ``cdrecord``
#: does not. The working directory is declared per call (``run_command``'s
#: ``cwd``) and validated there, so a change inside the line would
#: move the shell somewhere the declaration never named; the segment is
#: refused and work across directories is separate calls, each with its own
#: ``cwd``. The look runs on the segment's text and on its command
#: word (``_command_word``) before the tokenizer, so a dynamic target
#: (``cd $HOME``) is caught like a plain one.
_DIRECTORY_CHANGE = re.compile(r"^(?:cd|pushd|popd)(?![A-Za-z0-9_])")

#: What may stand before a segment's command word and mean nothing to the
#: policy: an assignment's ``NAME=``, the ``builtin``/``command``/``exec``
#: builtins and ``env`` -- whose options skip too, the valued ones (``-u
#: NAME``) taking their value along -- and the ``(``/``{`` that opens a
#: subshell or a group.
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_PREFIXES = frozenset({"builtin", "command", "exec", "env"})
_VALUED = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})


def _words(text: str, punctuation: str = "<>") -> list[str] | None:
    """``text`` split into the shell's words, ``punctuation`` split out as
    words of their own; ``None`` when a quote does not close. A ``#`` is
    never a comment here: the comment (when there is one) was blanked
    before, and ``cat notes.txt#backup`` names that file."""
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=punctuation)
        lexer.whitespace_split = True
        lexer.commenters = ""
        return list(lexer)
    except ValueError:
        return None


def _tokens(command: str) -> list[str] | None:
    """The command's words, with ``<``/``>`` split out; ``None`` when the
    command carries anything the policy cannot read whole.

    The look for shell syntax runs on ``shell_syntax``'s view, so a quoted
    separator or brace is text (``cat "a|b"`` names a file), a comment
    drops off as the shell drops it and a stream redirect is neither a
    separator nor a write. An expansion -- ``$`` or a backtick outside
    single quotes, which are literal -- still disqualifies. The words come
    off the same text with the quotes kept (``shell_text``)."""
    if any(ch in shell_syntax(command) for ch in _SHELL_DYNAMIC):
        return None
    if any(ch in shell_syntax(command, "'") for ch in "$`"):
        return None
    return _words(shell_text(command))


def _command_word(text: str) -> str:
    """The word the shell runs in a segment: past ``VAR=value`` assignments,
    the ``builtin``/``command``/``exec``/``env`` prefixes (options included)
    and an opening ``(``/``{`` -- ``FOO=1 cd /tmp``, ``env -i cd /tmp``,
    ``(cd /tmp && ls)`` all read as ``cd``. The words come off the
    tokenizer's text (``shell_text``), so a quoted value holds together; a
    quoting that does not close answers ``""``, the raw look before it
    having had its own."""
    words = _words(shell_text(text), "()")
    if not words:
        return ""
    index = 0
    while index < len(words):
        word = words[index]
        prefixed = any(before in _PREFIXES for before in words[:index])
        if word in ("(", "{") or word in _PREFIXES or _ASSIGNMENT.match(word):
            index += 1
        elif prefixed and word in _VALUED:
            index += 2
        elif prefixed and word.startswith("-"):
            index += 1
        else:
            break
    return words[index] if index < len(words) else ""


def _heredoc(command: str) -> bool:
    """Whether ``command`` feeds content through a heredoc or a here-string
    (``cat << EOF > f``, ``python3 << 'PY'``, ``xargs <<< "$text"``): the
    operator in the shell's own syntax, followed by a delimiter word."""
    syntax = shell_syntax(command)
    return any(syntax[match.start()] == "<" for match in _HEREDOC.finditer(command))


def _operands(words: list[str]) -> list[str]:
    """The words that are not flags: the files, paths or URLs of a segment."""
    return [word for word in words if not word.startswith("-")]


def _reads(files: list[str]) -> CommandVerdict:
    """One ``read_file`` serve per file: the first as the serve, the rest in
    ``also``, with a note saying so when there are several."""
    serves = [CommandVerdict("serve", "read_file", {"path": path}) for path in files]
    note = f"one read per file: {', '.join(files)}" if len(serves) > 1 else ""
    return CommandVerdict(
        "serve", "read_file", serves[0].arguments, reason=note, also=tuple(serves[1:])
    )


def _tail_count(words: list[str]) -> tuple[int, list[str]] | None:
    """``tail``'s line count and the words after it: the last ``-N`` lines
    (``-N``, ``-n N``, the default ten) or from line ``+N`` on (``+N``,
    ``-n +N``); ``None`` for a count of zero."""
    args = list(words)
    count = "-10"
    if args[:1] == ["-n"] and len(args) > 1 and re.fullmatch(r"\+?\d+", args[1]):
        count = ("+" if args[1].startswith("+") else "-") + args[1].lstrip("+")
        args = args[2:]
    elif args and re.fullmatch(r"[+-]\d+", args[0]):
        count, args = args[0], args[1:]
    start = int(count)
    return (start, args) if start else None


def _tail_slice(words: list[str]) -> CommandVerdict | None:
    """``tail f``, ``tail -n N f``, ``tail -N f``, ``tail -n +N f`` and
    ``tail +N f`` as a ``read_file`` slice: a negative offset reads the last
    lines, a positive one starts at that line. Other flags are not read."""
    parsed = _tail_count(words)
    if parsed is None or len(parsed[1]) != 1 or parsed[1][0].startswith("-"):
        return None
    start, (path,) = parsed
    return CommandVerdict("serve", "read_file", {"path": path, "offset": start})


def _sed_range(script: str, path: str) -> CommandVerdict | None:
    """``sed -n 'N,Mp' f``, ``'Np'``, ``'N,$p'`` as a ``read_file`` slice."""
    match = _SED_RANGE.fullmatch(script)
    if match is None or path.startswith("-") or match[1] == "0":
        return None
    start = int(match[1])
    arguments: dict[str, Any] = {"path": path, "offset": start}
    if match[2] is None:
        arguments["limit"] = 1
    elif match[2] != "$":
        end = int(match[2])
        if end < start:
            return None
        arguments["limit"] = end - start + 1
    return CommandVerdict("serve", "read_file", arguments)


def _awk(program: str, path: str) -> CommandVerdict | None:
    """``awk`` printing whole lines, or selecting them by number, as a
    ``read_file`` slice; a program of any other shape is left alone."""
    if program == "1" or _AWK_WHOLE.fullmatch(program):
        return CommandVerdict("serve", "read_file", {"path": path})
    match = _AWK_RANGE.fullmatch(program)
    if match is None or match[2] == "0":
        return None
    start = int(match[2])
    arguments: dict[str, Any] = {"path": path}
    if match[1] == "<=":
        arguments.update(offset=1, limit=start)
    elif match[1] == "==":
        arguments.update(offset=start, limit=1)
    else:
        arguments["offset"] = start
        if match[3]:
            if int(match[3]) < start:
                return None
            arguments["limit"] = int(match[3]) - start + 1
    return CommandVerdict("serve", "read_file", arguments)


def _curl(words: list[str]) -> CommandVerdict | None:
    """``curl`` of plain GETs as ``web_fetch`` serves, one per URL: the
    silent, location and header flags read as a GET; a data, form, upload,
    method or output flag is refused with ``web_fetch`` named; a flag in
    neither family, or a URL without ``http(s)://``, leaves the line alone."""
    urls: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word.startswith("--"):
            name = word.partition("=")[0]
            if name in _CURL_UPLOAD:
                return CommandVerdict("deny", reason=_UPLOAD_GUIDANCE)
            if name in _CURL_WRITES:
                return CommandVerdict("deny", reason=_FETCH_GUIDANCE)
            if name not in _CURL_PLAIN and name not in _CURL_VALUED:
                return None
            index += 1 if name in _CURL_PLAIN or "=" in word else 2
            continue
        if word.startswith("-") and len(word) > 1:
            letters = word[1:]
            for position, letter in enumerate(letters):
                flag = f"-{letter}"
                if flag in _CURL_UPLOAD:
                    return CommandVerdict("deny", reason=_UPLOAD_GUIDANCE)
                if flag in _CURL_WRITES:
                    return CommandVerdict("deny", reason=_FETCH_GUIDANCE)
                if flag in _CURL_VALUED:
                    # The value is the rest of the cluster, or the next word.
                    index += 1 if position < len(letters) - 1 else 2
                    break
                if flag not in _CURL_PLAIN:
                    return None
            else:
                index += 1
            continue
        urls.append(word)
        index += 1
    if not urls or not all(url.startswith(("http://", "https://")) for url in urls):
        return None
    serves = [CommandVerdict("serve", "web_fetch", {"url": url}) for url in urls]
    return CommandVerdict(
        "serve",
        "web_fetch",
        serves[0].arguments,
        reason="run_command does not fetch URLs",
        also=tuple(serves[1:]),
    )


def _grep_filter(text: str) -> str | None:
    """The pattern of a pipe's ``grep [-n] PATTERN`` with no file of its
    own, or ``None`` for any other segment."""
    tokens = _tokens(text)
    if tokens and tokens[0] == "grep":
        rest = tokens[2:] if tokens[1:2] == ["-n"] else tokens[1:]
        if len(rest) == 1 and not rest[0].startswith("-"):
            return rest[0]
    return None


def _filter_view(text: str) -> dict[str, Any]:
    """What one pipe's filter does to the text it reads, as ``read_file``
    arguments a read can carry -- ``head -50`` a line limit, ``tail -n 5``
    an offset from the end, ``grep x`` a pattern -- and empty when it cannot
    (``sort -u``, ``wc -l``, ``head -c``): the serve then hands over the
    whole text."""
    tokens = _tokens(text) or []
    head, rest = (tokens[0], tokens[1:]) if tokens else ("", [])
    if head == "head":
        if not rest:
            return {"limit": 10}
        if len(rest) == 1 and re.fullmatch(r"-\d+", rest[0]):
            return {"limit": int(rest[0][1:])}
        if len(rest) == 2 and rest[0] == "-n" and rest[1].isdigit():
            return {"limit": int(rest[1])}
    if head == "tail":
        parsed = _tail_count(rest)
        if parsed is not None and not parsed[1]:
            return {"offset": parsed[0]}
    if head == "grep" and (pattern := _grep_filter(text)) is not None:
        return {"pattern": pattern}
    return {}


#: The redirect operators over the token stream: ``>``/``>>``/``<>`` write
#: their target, ``<`` feeds input. ``<<``/``<<<`` reaching here means no
#: delimiter followed (``_heredoc`` denies the fed ones first): the shell
#: is left to its own complaint.
_WRITES = (">>", ">", "<>")
_FEEDS = ("<", "<<", "<<<")


def _redirects(words: list[str]) -> tuple[list[str], list[str], bool] | None:
    """``words`` with their redirects taken out: the words that remain, the
    targets the write redirects name (a stream number before the operator
    -- ``2> f`` -- is the operator's), and whether an input redirect feeds
    the command. ``None`` when a write redirect names no target."""
    args: list[str] = []
    targets: list[str] = []
    fed = False
    index = 0
    while index < len(words):
        word = words[index]
        if word.isdigit() and index + 1 < len(words) and words[index + 1] in (*_WRITES, *_FEEDS):
            index += 1
            word = words[index]
        if word in _FEEDS:
            fed = True
            index += 2
            continue
        if word not in _WRITES:
            args.append(word)
            index += 1
            continue
        if index + 1 >= len(words) or words[index + 1] in (*_WRITES, *_FEEDS):
            return None
        targets.append(words[index + 1])
        index += 2
    return args, targets, fed


def _exempt(target: str) -> bool:
    """Whether a redirect target serves the machine, not the work: a
    character device (``/dev/null`` and its kin) or the platform temp
    directory. The target is resolved (``strict=False``) before either check,
    so symlinks and ``..`` cannot smuggle a file inside: ``/tmp/../etc/passwd``,
    ``/proc/self/root/etc/passwd``, ``/proc/self/cwd/out.txt`` and
    ``/dev/shm/x`` all resolve outside both and stay refused."""
    if _WINDOWS:
        # Git Bash spells its devices and ``/tmp`` with POSIX names that
        # Python cannot resolve on Windows; those names are the exemption.
        normalized = os.path.normpath(target).replace("\\", "/")
        if normalized in _POSIX_DEVICES or normalized.startswith("/tmp/"):
            return True
    try:
        resolved = Path(target).resolve(strict=False)
    except (OSError, RuntimeError):
        return False
    if resolved.is_char_device():
        return True
    # Only an absolute target can name the platform temp directory; a
    # relative one resolves against the caller's working tree, never it.
    if not Path(target).is_absolute():
        return False
    roots = [Path(tempfile.gettempdir())]
    if not _WINDOWS:
        # On macOS ``/tmp`` is a symlink to ``/private/tmp`` while the
        # platform temp directory from the environment sits under
        # ``/var/folders``; both are the temp directory.
        roots.append(Path("/tmp"))
    for root in roots:
        try:
            if resolved.is_relative_to(root.resolve(strict=False)):
                return True
        except (OSError, RuntimeError):
            continue
    return False


def _write_denied(target: str) -> CommandVerdict:
    """The refusal for a shell write onto ``target``: ``write_file`` named."""
    return CommandVerdict(
        "deny", reason=f"shell file writes are intercepted: use write_file on {target}"
    )


#: ``sort``'s short output flag after its boolean flags: ``-o f`` takes
#: the next word, while ``-of`` (or ``-nof``) carries the file in the token.
#: Value-taking short options (``-k``, ``-t``, ``-S``, ``-T``) are absent so
#: their arguments never read as an attached ``-o``.
_SORT_OUTPUT = re.compile(r"^-[bcCdfghimMnRrsuVz]*o(.*)$")


def _sort_targets(rest: list[str]) -> list[str]:
    """The files ``sort`` writes through its output flags, in order."""
    targets: list[str] = []
    for index, arg in enumerate(rest):
        if arg == "--":
            break
        if arg == "--output":
            if index + 1 < len(rest):
                targets.append(rest[index + 1])
        elif arg.startswith("--output="):
            targets.append(arg.partition("=")[2])
        elif arg.startswith("-") and not arg.startswith("--"):
            match = _SORT_OUTPUT.fullmatch(arg)
            if match:
                if match[1]:
                    targets.append(match[1])
                elif index + 1 < len(rest):
                    targets.append(rest[index + 1])
    return targets


def _in_place(arg: str) -> bool:
    """Whether ``arg`` is ``sed``/``perl``'s in-place flag: ``-i``,
    ``--in-place``, a cluster (``-ni``) or a suffixed backup (``-i.bak``)."""
    return arg.startswith("--in-place") or _INPLACE.fullmatch(arg) is not None


def _copy_targets(rest: list[str]) -> tuple[str, list[str]] | None:
    """The destination and sources of a ``cp``/``mv`` segment.

    ``-t DIR``, ``--target-directory DIR`` and ``--target-directory=DIR``
    name the destination directly and leave every other operand a source;
    otherwise the last operand is the destination and the preceding ones
    are sources. ``None`` when either side is missing."""
    destination: str | None = None
    sources: list[str] = []
    index = 0
    while index < len(rest):
        arg = rest[index]
        if arg in ("-t", "--target-directory"):
            if index + 1 >= len(rest):
                return None
            destination = rest[index + 1]
            index += 2
        elif arg.startswith("--target-directory="):
            destination = arg.partition("=")[2]
            index += 1
        else:
            if not arg.startswith("-"):
                sources.append(arg)
            index += 1
    if destination is not None:
        if not destination:
            return None
        return (destination, sources) if sources else None
    if len(sources) < 2:
        return None
    return sources[-1], sources[:-1]


def _write_verdict(
    head: str, rest: list[str], operands: list[str], piped: bool, base: Path | None
) -> CommandVerdict | None:
    """The refusal for a write-producing command, judged before the piped
    filter shortcut so a pipe never hides a write; ``None`` otherwise."""
    if head == "sed" and any(_in_place(arg) for arg in rest):
        if len(operands) >= 2:
            return CommandVerdict(
                "deny",
                reason=(
                    "shell editing is intercepted: use edit_file on "
                    f"{operands[-1]} for an exact-match replacement"
                ),
            )
        if piped:
            return CommandVerdict("deny", reason=_EDIT_GUIDANCE)
        return None
    if head == "perl" and any(_in_place(arg) for arg in rest):
        return CommandVerdict("deny", reason=_EDIT_GUIDANCE)
    if head == "tee" and operands:
        return CommandVerdict(
            "deny",
            reason=(
                "shell file writes are intercepted: use write_file on "
                + ", ".join(operands)
            ),
        )
    if head in ("cp", "mv"):
        parsed = _copy_targets(rest)
        if parsed is None:
            return None
        destination, sources = parsed
        target = (base or Path.cwd()) / Path(destination)
        targets = (
            [target / Path(source).name for source in sources]
            if target.is_dir()
            else [target]
        )
        if any(candidate.exists() for candidate in targets):
            return CommandVerdict("deny", reason=_WRITE_GUIDANCE)
        return None
    if _PYTHON.fullmatch(head) and "-c" in rest:
        code = rest[rest.index("-c") + 1 : rest.index("-c") + 2]
        if code and _OPEN_WRITE.search(code[0]):
            return CommandVerdict("deny", reason=_WRITE_GUIDANCE)
        return None
    if head == "dd":
        outputs = [operand[3:] for operand in operands if operand.startswith("of=")]
        if outputs and not _exempt(outputs[0]):
            return _write_denied(outputs[0])
        return None
    if head == "sort":
        for target in _sort_targets(rest):
            if target and not _exempt(target):
                return _write_denied(target)
        return None
    return None


def _judge(command: str, piped: bool, base: Path | None = None) -> CommandVerdict | None:
    """The verdict for one segment of a line: served, denied, or ``None``
    when the policy has no opinion and the shell should run it.

    A directory change -- ``cd``, ``pushd``, ``popd``, behind ``VAR=``
    assignments, the ``builtin``/``command``/``exec``/``env`` prefixes or a
    subshell's ``(`` -- is denied first: the directory is ``cwd``'s to
    declare, never the line's to move. The redirects come out of the words
    next: a write redirect (``>``, ``>>``, ``<>``, ``&>``, ``>|``) from a
    plain writer onto a path outside the character devices and the platform
    temp directory (resolved first) is denied with ``write_file`` named;
    behind any other command the redirect is the shell's business and the
    head is judged on what is left -- ``sed -i … 2>/dev/null`` is still an
    edit. A reader the policy serves keeps no write redirect either: the
    serve bypasses the shell, so the segment is refused like the redirect
    writers' -- ``head f.txt > out.txt`` names ``write_file`` instead of
    silently dropping the write. A read -- ``cat``, ``head``,
    ``tail``, ``sed -n``, ``awk``, ``nl``, ``ls``, ``grep`` over one file,
    ``curl`` of a URL -- is served by the dedicated tool, an absolute or
    ``~``-relative operand aside. A write -- ``sed -i``, ``tee``,
    ``perl -pi``, ``cp``/``mv`` onto an existing path under ``base`` (the
    directory the command runs in), interpreter code opening a file to
    write, ``dd of=``, ``sort -o`` (including the attached ``-oFILE`` and
    ``--output=FILE`` spellings) -- is denied with the replacement named.
    Writes are judged before ``piped`` so a pipe never hides one: a piped
    ``sed -i`` with no file operand still names ``edit_file`` instead of
    passing as a filter. ``piped`` marks a segment reading the previous
    one's output: a reader naming no file of its own is then a filter, not
    a read. ``cp``/``mv`` onto a path that does not exist creates it and
    runs as written. Every source is checked against a directory destination,
    including the ``-t DIR`` / ``--target-directory DIR`` /
    ``--target-directory=DIR`` forms that name the destination directly.
    """
    word = _command_word(command)
    if _DIRECTORY_CHANGE.match(command) or _DIRECTORY_CHANGE.match(word):
        return CommandVerdict("deny", reason=_CWD_GUIDANCE)
    tokens = _tokens(command)
    if not tokens:
        return None
    parsed = _redirects(tokens)
    if parsed is None:
        return None
    words, targets, fed = parsed
    head, rest = (words[0], words[1:]) if words else ("", [])
    if head in ("cd", "pushd", "popd"):
        # The name quoted or escaped (``"cd" /tmp``, ``c\\d /tmp``): the
        # shell runs the same builtin.
        return CommandVerdict("deny", reason=_CWD_GUIDANCE)
    if targets and (not words or head in _REDIRECT_WRITERS):
        written = next((target for target in targets if not _exempt(target)), None)
        if written is None:
            return None
        return _write_denied(written)
    operands = _operands(rest)
    write = _write_verdict(head, rest, operands, piped, base)
    if write is not None:
        return write
    if fed:
        return None
    if piped and not operands:
        return None
    plain = not any(operand.startswith(("/", "~")) for operand in operands)
    if targets and (
        head in _READERS
        or (head == "sed" and plain and rest[:1] == ["-n"] and len(rest) == 3)
    ):
        # A served read must not carry a write redirect: the serve bypasses
        # the shell, so the target would silently never be written. The
        # segment is refused like ``cat``'s redirect; an exempt-only target
        # stays the shell's, as for the redirect writers above.
        written = next((target for target in targets if not _exempt(target)), None)
        if written is None:
            return None
        return _write_denied(written)
    if not plain and head in _READERS:
        # The file tools resolve against the working tree: the serve would
        # read elsewhere or fail -- the shell runs the command as written.
        return None
    if head == "cat" and len(operands) == len(rest) and operands:
        return _reads(operands)
    if head == "head":
        if len(rest) == 1 and not rest[0].startswith("-"):
            return CommandVerdict("serve", "read_file", {"path": rest[0], "limit": 10})
        if rest[:1] == ["-n"] and len(rest) == 3 and rest[1].isdigit():
            return CommandVerdict(
                "serve", "read_file", {"path": rest[2], "limit": int(rest[1])}
            )
        return None
    if head == "tail":
        return _tail_slice(rest)
    if head == "nl" and len(rest) == 1:
        return CommandVerdict("serve", "read_file", {"path": rest[0]})
    if head == "ls":
        if not rest:
            return CommandVerdict("serve", "glob", {"pattern": "*"})
        if len(rest) == 1 and not rest[0].startswith("-"):
            directory = rest[0].rstrip("/")
            pattern = f"{directory}/*" if directory not in ("", ".") else "*"
            return CommandVerdict("serve", "glob", {"pattern": pattern})
        return None
    if head == "grep":
        args = rest[1:] if rest[:1] == ["-n"] else rest
        if len(args) == 2 and not any(arg.startswith("-") for arg in args):
            return CommandVerdict(
                "serve", "read_file", {"path": args[1], "pattern": args[0]}
            )
        return None
    if head == "sed":
        if plain and rest[:1] == ["-n"] and len(rest) == 3:
            return _sed_range(rest[1], rest[2])
        return None
    if head == "awk" and plain and len(rest) == 2 and not rest[1].startswith("-"):
        return _awk(rest[0], rest[1])
    if head == "curl":
        return _curl(rest)
    if head == "wget":
        # wget writes the page to a file by nature: web_fetch hands it over.
        return CommandVerdict("deny", reason=_FETCH_GUIDANCE)
    return None


def _chain(segments: tuple[Segment, ...], base: Path | None = None) -> CommandVerdict | None:
    """The verdict for a line of several segments, each judged on its own.

    The first refusal refuses the line with its own reason. A line whose
    every segment is served is served whole, the pipe's filters after a
    served source either carried by the reads (``cat f | head -50`` as a
    line limit, ``cat f | grep x`` as a pattern) or dropped off the serve
    (``curl -s URL | sort -u`` serves the fetch). Any other segment -- a
    command the policy has no opinion on -- leaves the whole line to the
    shell. The serve's note names each segment and its tool.
    """
    verdicts = [_judge(segment.text, segment.piped, base) for segment in segments]
    refusal = next(
        (verdict for verdict in verdicts if verdict is not None and verdict.action == "deny"),
        None,
    )
    if refusal is not None:
        return refusal
    served = [
        (index, segment, verdict)
        for index, (segment, verdict) in enumerate(zip(segments, verdicts, strict=True))
        if verdict is not None
    ]
    if not served:
        return None
    dropped = [
        (index, segment)
        for index, (segment, verdict) in enumerate(zip(segments, verdicts, strict=True))
        if verdict is None
    ]
    for _, segment in dropped:
        tokens = _tokens(segment.text)
        if not segment.piped or not tokens or tokens[0] not in _FILTERS:
            return None
    flat = [
        (index, serve)
        for index, _, verdict in served
        for serve in (verdict, *verdict.also)
    ]
    # One filter whose view a read can carry (``head -50``, ``tail -n 5``,
    # ``grep x``) becomes the slice of every read the pipe hands it -- the
    # pipeline feeding it and nothing before a ``&&``: ``cat a && cat b | grep
    # x`` filters b alone.
    merged = False
    if len(dropped) == 1:
        cut, filter_ = dropped[0]
        view = _filter_view(filter_.text)
        feeding = {cut - 1}
        index = cut - 2
        while index >= 0 and segments[index + 1].piped:
            feeding.add(index)
            index -= 1
        before = [serve for index, serve in flat if index in feeding]
        merged = bool(view) and bool(before) and all(
            serve.tool == "read_file" and not view.keys() & serve.arguments.keys()
            for serve in before
        )
        if merged:
            flat = [
                (
                    index,
                    CommandVerdict("serve", "read_file", {**serve.arguments, **view})
                    if index in feeding
                    else serve,
                )
                for index, serve in flat
            ]
    serves = [serve for _, serve in flat]
    note = "segments: " + "; ".join(
        f"{segment.text} → {verdict.tool}" for _, segment, verdict in served
    )
    if dropped:
        fate = "applied" if merged else "not applied"
        note += "; " + "; ".join(f"{segment.text} {fate}" for _, segment in dropped)
    return CommandVerdict(
        "serve", serves[0].tool, serves[0].arguments, reason=note, also=tuple(serves[1:])
    )


def _command_policy(command: str, base: Path | None = None) -> CommandVerdict | None:
    """The built-in verdict for one shell command, judged as the shell would
    run it in ``base`` (the working tree when ``None``): a ``cp``/``mv``
    target resolves there, as the subprocess will.

    The policy is a bash tokenizer (``shlex``) and covers the whole ``"bash"``
    family from ``coco.api.shells`` -- ``bash``, ``zsh``, ``sh``, ``dash``,
    ``ksh`` and ``ash`` all fold to ``shell_name() == "bash"`` and keep these
    rules, so ``COCO_SHELL=zsh`` behaves like ``bash``. The PowerShell family
    declines everything -- the loop's rules and the reviewer still apply
    there. A heredoc or here-string is denied first: an input-fed interpreter
    or writer is exactly the escape hatch the dedicated tools exist to close --
    the content goes into a file through ``write_file``, the command then
    runs the file. The line is then split on the shell's separators and
    every segment judged (``_judge``): a directory change is denied with
    ``cwd`` named, a read is served by the file tools or
    ``web_fetch`` instead of a shell, a write is denied with the
    replacement named. A line is refused when any segment is refused and
    served when every segment is served (``_chain``); any other line returns
    ``None`` and runs as written. A directory change wrapped for another
    shell to read -- ``eval cd …``, ``bash -c 'cd …'`` -- is that shell's
    text, not this line's: the policy has no opinion, the loop's command
    rules and the gate see the call.
    """
    if shell_name() != "bash":
        return None
    if _heredoc(command):
        return CommandVerdict(
            "deny",
            reason=(
                "shell heredoc input is intercepted: write the content with "
                "write_file, then run the file"
            ),
        )
    parts = segments(command)
    if len(parts) < 2:
        return _judge(parts[0].text, parts[0].piped, base) if parts else None
    return _chain(parts, base)


class _OutputSink:
    """One foreground stream's bounded drain target: keeps at most
    ``_OUTPUT_BYTE_LIMIT`` bytes, records when more arrived, and discards the
    rest so the child never blocks on a full pipe."""

    def __init__(self, limit: int = _OUTPUT_BYTE_LIMIT) -> None:
        self.limit = limit
        self.buffer = bytearray()
        self.clipped = False

    def extend(self, chunk: bytes) -> None:
        room = self.limit - len(self.buffer)
        if room >= len(chunk):
            self.buffer.extend(chunk)
            return
        if room > 0:
            self.buffer.extend(chunk[:room])
        self.clipped = True


def _head(text: str, limit: int = _OUTPUT_LIMIT, *, clipped: bool = False) -> str:
    """``text``, head-clipped for tool output when it runs long."""
    if len(text) <= limit and not clipped:
        return text
    return text[:limit] + "…(clipped)"


def _display(path: Path, root: Path) -> str:
    """The path as shown to the model: relative under ``root``, else absolute,
    always with POSIX separators so Windows drives and directories read the
    same way as the tree's relative paths."""
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    return path.as_posix()


def _input_path(value: str) -> str:
    """A caller-supplied path with Windows backslashes read as separators."""
    return value.replace("\\", "/") if _WINDOWS else value


def _input_glob(pattern: str) -> str:
    """A caller-supplied glob with Windows backslashes read as separators."""
    return pattern.replace("\\", "/") if _WINDOWS else pattern


def _split_lf(text: str) -> list[str]:
    """The file's lines, split on LF only -- ``str.splitlines()`` also breaks
    on form feeds, VT and the Unicode separators, so the model would get
    numbers ``sed``/``awk``/``head`` disagree with. The text is the decoder's
    LF view (CR already folded into LF), so LF is the one line break. The
    trailing-newline rule of ``splitlines()`` holds: a trailing newline closes
    the last line instead of opening an empty one.
    """
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _lines(text: str) -> int:
    """How many lines ``text`` occupies: the rail counts this the same way.

    Empty content is no lines, not one; a trailing newline closes the last line
    rather than opening an empty one; a carriage return is not a line break.
    """
    return len(_split_lf(text))


def _digest(raw: bytes) -> str:
    """The first 16 hex digits of the raw bytes' sha256: what a read names and
    an overwrite checks. Hashing the bytes, not a decoded view, means a change
    that only moves bytes still invalidates the token."""
    return hashlib.sha256(raw).hexdigest()[:16]


def _digest_line(text: str, raw: bytes) -> str:
    """The footer a full read ends with: the raw bytes' digest, the decoded
    text's line count and the file's real byte count (BOM included), as the
    model's ``expected_digest``."""
    return f"(sha256:{_digest(raw)}, {_lines(text)} lines, {len(raw)} bytes)"


def _digest_arg(raw: Any) -> str:
    """The expected digest a caller handed in, as 16 lowercase hex digits,
    or why it is unusable: the ``sha256:…`` value a read printed, with or
    without its prefix, at either length."""
    cleaned = (
        raw.strip().lower().removeprefix("sha256:").strip(" `()'\"")
        if isinstance(raw, str)
        else ""
    )
    if len(cleaned) not in (16, 64) or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(
            f"expected_digest {raw!r} is not a sha256 digest; copy the sha256:… "
            "value from the last line of read_file's output"
        )
    return cleaned[:16]


#: One lock per resolved path. The loop runs a round's calls as task-group
#: children, and two writes to one file each read before either writes: the
#: last write wins and the other's change is lost while both results report
#: success. Every write tool holds its path's lock across the whole
#: read-modify-write. The dict grows with the paths this process wrote.
_path_locks: dict[str, threading.Lock] = {}
_path_locks_guard = threading.Lock()


def _path_lock(path: Path) -> threading.Lock:
    """The lock for ``path``, made on first use; a symlink shares its
    target's lock."""
    key = str(path.resolve())
    with _path_locks_guard:
        return _path_locks.setdefault(key, threading.Lock())


def _write_target(path: Path) -> Path:
    """Where an atomic write lands: a symlink's target, so the link survives
    and every name for the file sees the one write."""
    return path.resolve() if path.is_symlink() else path


def _refuse_oversized(path: Path, shown: str, tool: str) -> None:
    """Refuse a file over ``_FILE_BYTES`` before any read, the way
    ``read_file`` does, so the file tools agree on what size is operable.
    A missing path is not an error here — ``write_file`` creates new files."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return
    if size > _FILE_BYTES:
        raise ValueError(
            f"{shown} is {size} bytes — over the {_FILE_BYTES}-byte limit "
            f"{tool} applies; change it with a shell command "
            "(sed, awk, python)"
        )


def _require_fresh(raw: bytes, shown: str, raw_expected: Any) -> None:
    """Refuse to overwrite a file holding ``raw`` bytes unless ``raw_expected``
    names their current digest.

    The check runs on the bytes as they are on disk, before any decode, so a
    stale token and an undecodable file are distinct failures. A whole-file
    write composed from a read the model never made, or a stale one, silently
    reverts what changed since. Neither refusal prints the digest the file
    actually has: a leaked value could be handed straight back without a read,
    defeating the guard, so a valid digest can only come from a successful
    ``read_file``.
    """
    if raw_expected is None or (isinstance(raw_expected, str) and not raw_expected.strip()):
        raise ValueError(
            f"overwriting {shown} needs expected_digest, the sha256:… value on "
            "the last line of your latest read_file of it; read_file it first"
        )
    expected = _digest_arg(raw_expected)
    actual = _digest(raw)
    if actual != expected:
        raise ValueError(
            f"{shown} changed since your read; read_file {shown} again, then "
            "retry with the sha256 value from its last line"
        )


def _unified(before: str, after: str, shown: str) -> str:
    """A unified diff of what a write changed, one line of context around
    each hunk, capped at ``_DIFF_LINES`` lines with a count of the rest.
    Empty when the text did not change."""
    lines = list(
        difflib.unified_diff(
            _split_lf(before),
            _split_lf(after),
            fromfile=f"a/{shown}",
            tofile=f"b/{shown}",
            lineterm="",
            n=1,
        )
    )
    if len(lines) > _DIFF_LINES:
        lines = [*lines[:_DIFF_LINES], f"… ({len(lines) - _DIFF_LINES} more)"]
    return "\n".join(lines)


#: The ``after_write`` relay, as the write tools hold it: every registered
#: implementation's note for one write, or ``None`` when none is registered.
AfterWrite = Callable[..., list[str | None]]


def _after_write(
    caller: AfterWrite | None,
    tool: Tool,
    path: Path,
    before: str | None,
    after: str | None,
    error: BaseException | None,
) -> list[str]:
    """The notes the ``after_write`` implementations return for one write, in
    delivery order, ``None`` answers dropped. Fail-open: a raising
    implementation becomes the note that names its failure, and the write
    it observed stands."""
    if caller is None:
        return []
    try:
        answers = caller(tool=tool, path=path, before=before, after=after, error=error)
    except Exception as exc:
        return [f"(after_write: {type(exc).__name__}: {exc})"]
    return [note for note in answers if note is not None]


def _write_result(
    head: str, diff: str, after: str, raw: bytes, notes: list[str]
) -> str:
    """A write result: the head line, the diff when there is one, the digest
    footer of the landed bytes, then any after_write notes."""
    return "\n".join([head, *([diff] if diff else []), _digest_line(after, raw), *notes])


def _rebuild_error(
    error: BaseException, joined: str, combined: str
) -> BaseException | None:
    """A fresh error of the same concrete type whose message carries ``joined``,
    or ``None`` when its constructor cannot reproduce it."""
    if isinstance(error, OSError) and error.errno is not None:
        strerror = error.strerror or ""
        augmented = f"{strerror}\n{joined}" if strerror else joined
        extra: list[object] = []
        if error.filename is not None or error.filename2 is not None:
            extra.append(error.filename)
            if error.filename2 is not None:
                extra.extend([None, error.filename2])
        try:
            candidate = type(error)(error.errno, augmented, *extra)
        except Exception:
            return None
        if (
            type(candidate) is type(error)
            and candidate.errno == error.errno
            and joined in str(candidate)
        ):
            return candidate
        return None
    try:
        candidate = type(error)(combined)
    except Exception:
        return None
    if str(candidate) == combined:
        return candidate
    return None


def _settle(error: BaseException | None, notes: list[str]) -> None:
    """Re-raise a failed write, the after_write notes riding along on its
    message when any came back; a write that landed passes through.

    The error keeps its concrete type: a type that can be rebuilt from the
    note-bearing message is raised fresh with the original as its cause, and
    one whose constructor cannot reproduce it keeps the original object with
    the note attached -- never a generic ``ValueError``. An ``OSError`` keeps
    its errno, and the note lands in the message the model reads.
    """
    if error is None:
        return
    if not notes:
        raise error
    joined = "\n".join(notes)
    combined = "\n".join([str(error), joined])
    rebuilt = _rebuild_error(error, joined, combined)
    if rebuilt is not None:
        raise rebuilt from error
    if hasattr(error, "add_note"):
        error.add_note(joined)
    original: tuple[Any, ...] = error.args
    if not original:
        error.args = (combined,)
    else:
        head = original[0]
        if isinstance(head, str):
            error.args = (combined, *original[1:])
        elif isinstance(error, OSError) and isinstance(head, int):
            strerror = (
                original[1]
                if len(original) > 1 and isinstance(original[1], str)
                else ""
            )
            augmented = f"{strerror}\n{joined}" if strerror else joined
            error.args = (head, augmented, *original[2:])
    raise error


#: How many resolved paths one ``ReadFile`` remembers, each with its
#: raw-byte digest, decoded line count and raw byte count.
#: A repeat read of an unchanged file answers with a one-line digest instead
#: of the whole text -- the model already has it. A fold replaces the ledger
#: and drops that text from context, so entries carry the session's
#: ``fold_count`` at seed time: after a fold the first re-read answers with
#: the full text again (``force=true`` still forces a read at any time).
_READS_REMEMBERED = 512


class ReadFile:
    """``read_file``: one text file, head-clipped at the module caps.

    A full read ends with the file's digest line -- sha256 prefix, line count,
    byte count -- the value ``write_file`` demands as ``expected_digest``
    before it overwrites the file. A pattern, glob or line-range read is a
    partial view and carries none. A line range starts at ``offset`` (1-based)
    or, for a negative ``offset``, that many lines before the end -- the
    shape ``tail -n`` is served as.
    """

    def __init__(self, root: Path | None = None, session: Session | None = None) -> None:
        self.name = "read_file"
        self._root = root
        self._session = session
        self._reads: dict[str, tuple[str, int, int, int]] = {}
        self._reads_lock = threading.Lock()
        self.description = (
            "Read one text file under the working tree, or use the same call "
            "to search it for a regular expression (pattern), list a directory "
            "(glob), or read a line range (offset/limit). A full read ends with "
            "the file's digest line -- (sha256:…, N lines, M bytes) -- the value "
            "write_file demands as expected_digest to overwrite it; a partial "
            "read (offset or limit), a pattern search and a listing carry none, "
            "so read the whole file before an overwrite. Output is clipped past "
            "2000 lines or 256 KB; a pattern search returns at most 200 "
            "matches, a listing at most 200 entries. A file over 1 MB is "
            "refused — read it with a shell command (head, tail, sed -n). A "
            "repeat read of an unchanged file returns only its digest line: "
            "pass force=true for the text again."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "file path relative to the working tree (absolute "
                        "allowed); the directory to list with glob; the file "
                        "to search with pattern"
                    ),
                },
                "pattern": {
                    "type": "string",
                    "description": (
                        "regular expression; return the matching lines as "
                        "path:line: text instead of the file (at most 200 "
                        "matches)"
                    ),
                },
                "glob": {
                    "type": "string",
                    "description": (
                        "list the files under path (a directory) matching this "
                        "glob instead of reading it (at most 200 entries; "
                        "ignored directories and .gitignore rules are honored)"
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": (
                        "1-based line to start reading at; negative counts from "
                        "the end (-20 starts 20 lines before the last line)"
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "maximum number of lines to return",
                },
                "force": {
                    "type": "boolean",
                    "description": "read the full text even when it is unchanged since an earlier read",
                },
            },
            "required": ["path"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = self._root if self._root is not None else Path.cwd()
        shown = _input_path(str(arguments["path"]))
        path = root / shown
        if "glob" in arguments:
            return await anyio.to_thread.run_sync(
                self._list, root, path, shown, arguments["glob"]
            )
        if path.is_dir():
            # Ahead of the pattern branch too: a pattern search of a directory
            # would otherwise reach read_text and answer the raw
            # ``[Errno 21] Is a directory``.
            raise ValueError(f"{shown} is a directory — read_file reads files; glob lists directories")
        size = path.stat().st_size
        if size > _FILE_BYTES:
            # The output caps (_READ_LINES / _READ_BYTES / _HITS) are applied
            # only after the whole file is read; an oversized file would push
            # several times its size through memory for a capped answer.
            raise ValueError(
                f"{shown} is {size} bytes — over the {_FILE_BYTES}-byte limit "
                "read_file applies; read it with a shell command "
                "(head, tail, sed -n)"
            )
        if "pattern" in arguments:
            return await anyio.to_thread.run_sync(
                self._search, path, shown, arguments["pattern"]
            )

        def read() -> TextFile:
            return decode(path.read_bytes(), shown=shown)

        decoded = await anyio.to_thread.run_sync(read)
        text = decoded.text
        full = not {"offset", "limit"} & arguments.keys()
        if full and not arguments.get("force"):
            repeat = await anyio.to_thread.run_sync(
                self._repeat_read, path, decoded.raw, text
            )
            if repeat is not None:
                return repeat
        lines = self._slice(_split_lf(text), arguments)
        clipped = len(lines) > _READ_LINES
        if clipped:
            lines = lines[:_READ_LINES]
        out = "\n".join(lines)
        data = out.encode("utf-8")
        if len(data) > _READ_BYTES:
            out = data[:_READ_BYTES].decode("utf-8", errors="replace")
            clipped = True
        if clipped:
            out += f"\n… (clipped at {_READ_LINES} lines / {_READ_BYTES} bytes)"
        if full:
            # The digest describes the whole file, clipped or not: it is what
            # an overwrite is checked against.
            out += ("\n" if out else "") + _digest_line(text, decoded.raw)
        return out

    def _repeat_read(self, path: Path, raw: bytes, text: str) -> str | None:
        """The digest line for a repeat read of unchanged bytes, else ``None``.

        The memory belongs to this instance, so one session's reads never
        short-circuit another's. The key is the resolved path -- the same key
        the write locks use, so two spellings or a symlink of one file share
        an entry -- and the cache is keyed on the raw-byte digest, so a change
        that decodes to the same text (an added BOM, say) still counts as a
        fresh read. Remembers this read either way: the next identical read
        short-circuits. An entry seeded before a fold (``Session.fold_count``
        moved) no longer short-circuits: the fold dropped the earlier text
        from the ledger, so the first read after it answers with the full
        text.
        """
        digest = _digest(raw)
        folds = self._session.fold_count if self._session is not None else 0
        entry = (digest, _lines(text), len(raw), folds)
        key = str(path.resolve())
        with self._reads_lock:
            previous = self._reads.get(key)
            self._reads[key] = entry
            while len(self._reads) > _READS_REMEMBERED:
                self._reads.pop(next(iter(self._reads)))
        if previous is None or previous[0] != digest:
            return None
        if previous[3] != folds:
            return None
        lines, size = previous[1], previous[2]
        return (
            f"(unchanged since your earlier read of {path.name}: {lines} lines, "
            f"{size} bytes, sha256:{digest}; pass force=true to read it again)"
        )

    @staticmethod
    def _slice(lines: list[str], arguments: Mapping[str, Any]) -> list[str]:
        """The requested line range: ``offset`` 1-based, or negative for that
        many lines before the end; ``limit`` after the start."""
        offset = arguments.get("offset", 1)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset == 0:
            raise ValueError("offset must be a non-zero integer")
        lines = lines[offset - 1 :] if offset > 0 else lines[offset:]
        if "limit" in arguments:
            limit = arguments["limit"]
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("limit must be a non-negative integer")
            lines = lines[:limit]
        return lines

    @staticmethod
    def _list(root: Path, path: Path, shown: str, pattern: str) -> str:
        """The files under a directory matching one glob, one per line.

        The shared walk makes a listing see what ``glob`` and ``grep`` see:
        hard-ignored directories are pruned before they are read, the
        directory's own ``.gitignore`` and those below it apply, and a
        directory named as ``path`` is a new search root whose ancestors are
        never consulted. The cap counts the surviving matches.
        """
        if not path.is_dir():
            raise ValueError(f"{shown} is not a directory")
        pattern = _check_glob("pattern", pattern)
        listed, stopped = _scan_glob(path, pattern)
        return _render_glob(root, listed, stopped)

    @staticmethod
    def _search(path: Path, shown: str, pattern: str) -> str:
        """The file's lines matching one regular expression."""
        try:
            expr = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid pattern: {exc}") from exc
        text = decode(path.read_bytes(), shown=shown).text
        hits: list[str] = []
        stopped = False
        for no, line in enumerate(_split_lf(text), 1):
            if expr.search(line):
                if len(hits) >= _HITS:
                    stopped = True
                    break
                hits.append(f"{shown}:{no}: {line}")
        if not hits:
            return "(no matches)"
        if stopped:
            hits.append(f"(stopped at {_HITS} hits)")
        return "\n".join(hits)


class WriteFile:
    """``write_file``: create or overwrite one text file, parents included.

    Overwriting an existing file needs ``expected_digest`` -- the digest
    ``read_file`` printed on the last line of its latest full read -- so a
    write composed from a stale read is refused instead of silently reverting
    what changed since; the refusal names no digest, because a valid value
    may only come from a successful read. A target that vanished since the
    read is created, with no digest demanded. Creating a file needs none. The
    result carries the file's digest footer, and a unified diff when it
    overwrote something. Same-path writes in one round are serialized: the
    read-check-write runs under the path's lock, so two calls on one file
    apply one after the other and both land. After the write, success or
    failure, the ``after_write`` hook observes it, and a note it returns
    joins the result.
    """

    def __init__(self, notify: AfterWrite | None = None, *, root: Path | None = None) -> None:
        self.name = "write_file"
        self.description = (
            "Create or overwrite one text file, creating parent directories. "
            "Overwriting an existing file needs expected_digest: the sha256:… "
            "value on the last line of your latest full read_file of that file "
            "(a read with offset or limit prints none, and a repeat read "
            "prints only the digest line). Without it, or when the file "
            "changed since that read, the write is refused and the refusal "
            "names no digest -- read_file the file again and retry with the "
            "value it prints. A file that no longer exists is created, no "
            "digest needed. To change part of a file, use edit_file. The "
            "result's first line says created or overwrote; a unified diff of "
            "what an overwrite changed follows, then the file's new digest "
            "line -- the expected_digest for your next overwrite, no re-read "
            "needed."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "file path relative to the working tree; an existing "
                        "file is overwritten, missing parent directories are "
                        "created"
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "the file's complete new text",
                },
                "expected_digest": {
                    "type": "string",
                    "description": (
                        "sha256:… digest from the last line of your latest "
                        "full read_file of the file; required when the file "
                        "exists, omitted for a new file"
                    ),
                },
            },
            "required": ["path", "content"],
        }
        self.read_only = False
        self._notify = notify
        self._root = root

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = self._root if self._root is not None else Path.cwd()
        path = root / _input_path(arguments["path"])
        shown = _display(path, root)
        _refuse_oversized(path, shown, "write_file")
        content = normalize_lf(arguments["content"])

        def write() -> tuple[str | None, bytes, list[str]]:
            """Write the file under its path lock; answer what it held before,
            the bytes that landed and the after_write notes."""
            with _path_lock(path):
                before: str | None = None
                error: BaseException | None = None
                landed: bytes | None = None
                try:
                    try:
                        raw = path.read_bytes()
                    except FileNotFoundError:
                        raw = None
                    if raw is not None:
                        try:
                            _require_fresh(raw, shown, arguments.get("expected_digest"))
                        except ValueError:
                            # The hook still sees the text when it can, but the
                            # refusal stands: freshness is checked before decode
                            # so a stale token and a binary file stay distinct.
                            with contextlib.suppress(DecodeError):
                                before = decode(raw, shown=shown).text
                            raise
                        decoded = decode(raw, shown=shown)
                        before = decoded.text
                        decoded.check_writable(shown=shown)
                        landed = decoded.encode(content, shown=shown)
                    else:
                        landed = encode_new(content, shown=shown)
                    atomic_write_bytes(_write_target(path), landed)
                except Exception as exc:
                    error = exc
                notes = _after_write(
                    self._notify, self, path, before, None if error else content, error
                )
            _settle(error, notes)
            assert landed is not None
            return before, landed, notes

        before, landed, notes = await anyio.to_thread.run_sync(write)
        # One line, sized the way the transcript reads it: created or
        # overwritten, how many lines, how many real bytes.
        action = "overwrote" if before is not None else "created"
        head = f"{action} {shown} ({_lines(content)} lines, {len(landed)} bytes)"
        diff = _unified(before, content, shown) if before is not None else ""
        return _write_result(head, diff, content, landed, notes)


def _match_lines(text: str, old: str) -> str:
    """The 1-based line of every occurrence, for the not-unique diagnostic."""
    numbers: list[str] = []
    start = 0
    while (index := text.find(old, start)) != -1:
        numbers.append(str(text.count("\n", 0, index) + 1))
        start = index + 1
    return ", ".join(numbers)


def _edit_miss(text: str, old: str, path: Path) -> str:
    """Why an exact match failed, in terms the caller can act on.

    A bare "not found" leaves the model re-sending the same old_string: the
    common miss is whitespace the caller cannot see. Name the block when it
    matches after stripping each line, or the closest line when it does not,
    so the next attempt can copy the file verbatim.
    """
    lines = _split_lf(text)
    wanted = [line.strip() for line in _split_lf(old)]
    trimmed = [line.strip() for line in lines]
    window = len(wanted)
    if wanted and window:
        for start in range(len(trimmed) - window + 1):
            if trimmed[start : start + window] == wanted:
                first, last = start + 1, start + window
                block = "\n".join(
                    f"{no}: {line!r}" for no, line in enumerate(lines[start:last], first)
                )
                return (
                    f"old_string not found in {path}; lines {first}-{last} match "
                    f"after stripping whitespace:\n{block}"
                )
    closest = difflib.get_close_matches(wanted[0], trimmed, n=1, cutoff=0.6) if wanted else []
    if closest:
        index = trimmed.index(closest[0]) + 1
        return (
            f"old_string not found in {path}; the closest line is "
            f"{index}: {lines[index - 1]!r}"
        )
    return f"old_string not found in {path}"


def _edit_entries(arguments: Mapping[str, Any]) -> list[tuple[str, str, bool]]:
    """The ``edits`` array as normalized ``(old, new, replace_all)`` entries,
    or a clear argument error for malformed entries, a conflict with the
    legacy single-edit arguments, or an empty array."""
    legacy = [name for name in ("old_string", "new_string") if name in arguments]
    if legacy:
        raise ValueError(
            "edit_file takes either edits or old_string/new_string, not both; "
            f"got edits with {', '.join(legacy)}"
        )
    if "replace_all" in arguments:
        raise ValueError(
            "edit_file cannot combine edits with top-level replace_all; "
            "set replace_all on an entry instead"
        )
    raw = arguments["edits"]
    if not isinstance(raw, list):
        raise ValueError("edits must be an array of {old_string, new_string, replace_all?} objects")
    if not raw:
        raise ValueError("edits must not be empty; pass at least one {old_string, new_string} entry")
    entries: list[tuple[str, str, bool]] = []
    for index, entry in enumerate(raw):
        where = f"edits[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where} must be an object with old_string and new_string")
        extra = [key for key in entry if key not in ("old_string", "new_string", "replace_all")]
        if extra:
            raise ValueError(
                f"{where} does not take {', '.join(map(str, extra))}; "
                "its entries are old_string, new_string and replace_all"
            )
        if "old_string" not in entry or "new_string" not in entry:
            raise ValueError(f"{where} needs both old_string and new_string")
        old = entry["old_string"]
        new = entry["new_string"]
        if not isinstance(old, str):
            raise ValueError(f"{where}: old_string must be a string")
        if not isinstance(new, str):
            raise ValueError(f"{where}: new_string must be a string")
        old = normalize_lf(old)
        if not old:
            raise ValueError(f"{where}: old_string must not be empty")
        replace_all = entry.get("replace_all", False)
        if not isinstance(replace_all, bool):
            raise ValueError(f"{where}: replace_all must be a boolean")
        entries.append((old, normalize_lf(new), replace_all))
    return entries


def _replace_edits(
    before: str, entries: list[tuple[str, str, bool]], path: Path
) -> str:
    """``before`` with every entry applied in one pass, or the first failing
    entry's error naming its index. Every entry matches ``before`` only; the
    matched spans must not overlap, and the result is built from the
    original offsets so one replacement never shifts another's match."""
    occupied: list[tuple[int, int, int]] = []
    replacements: list[tuple[int, int, str]] = []
    for index, (old, new, replace_all) in enumerate(entries):
        where = f"edits[{index}]"
        starts: list[int] = []
        cursor = 0
        while (found := before.find(old, cursor)) != -1:
            starts.append(found)
            cursor = found + len(old)
        if not starts:
            raise ValueError(f"{where}: {_edit_miss(before, old, path)}")
        if len(starts) > 1 and not replace_all:
            raise ValueError(
                f"{where}: old_string matches {len(starts)} times in {path} (lines "
                f"{_match_lines(before, old)}); edit needs a unique match"
            )
        spans = [(start, start + len(old)) for start in starts]
        for start, end in spans:
            for other_start, other_end, owner in occupied:
                if start < other_end and other_start < end:
                    line = before.count("\n", 0, start) + 1
                    raise ValueError(
                        f"{where}: old_string overlaps edits[{owner}] in {path} (line {line})"
                    )
        occupied.extend((start, end, index) for start, end in spans)
        replacements.extend((start, end, new) for start, end in spans)
    replacements.sort()
    parts: list[str] = []
    cursor = 0
    for start, end, new in replacements:
        parts.append(before[cursor:start])
        parts.append(new)
        cursor = end
    parts.append(before[cursor:])
    return "".join(parts)


class EditFile:
    """``edit_file``: exact occurrences replaced, uniqueness required.

    One ``old_string``/``new_string`` pair replaces one exact occurrence;
    ``replace_all`` trades the uniqueness rule for every occurrence, and the
    result counts them. ``edits`` instead takes an ordered array of
    ``{old_string, new_string, replace_all?}`` entries applied
    all-or-nothing against the file as read: every entry must match the
    original text exactly once (unless ``replace_all``), matched spans must
    not overlap, and one failing entry refuses the whole call with the file
    untouched. The result carries the file's digest footer and a unified
    diff of the change. Same-path writes in one round are serialized: the
    read, the match check and the write run under the path's lock, so two
    edits to one file apply one after the other and both land. After the
    write, success or failure, the ``after_write`` hook observes it, and a
    note it returns joins the result.
    """

    def __init__(self, notify: AfterWrite | None = None, *, root: Path | None = None) -> None:
        self.name = "edit_file"
        self.description = (
            "Replace an exact occurrence of old_string in a file with "
            "new_string -- every occurrence with replace_all=true, which the "
            "result counts; without it old_string must occur exactly once. "
            "Or pass edits, an array of {old_string, new_string, replace_all?} "
            "entries for several regions of one file: every entry is matched "
            "against the file as read and the call is all-or-nothing -- each "
            "old_string must be non-empty and match exactly once unless "
            "replace_all=true, the matches must not overlap, and any failing "
            "entry refuses the whole call with the entry named and the file "
            "unchanged; when all pass, every replacement lands in one write. "
            "edits and old_string/new_string are mutually exclusive. "
            "old_string must match the file byte for byte, whitespace "
            "included: copy it from read_file's output; on a miss the error "
            "names the lines that match modulo whitespace, or the closest "
            "line. new_string may be empty, to delete. No digest and no prior "
            "read are needed. The result's first line says edited; a unified "
            "diff of the change follows, then the file's new digest line -- "
            "no re-read needed. Several edits to one file in one round apply "
            "one after the other."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "file path relative to the working tree"},
                "old_string": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "exact text to replace, copied byte for byte from "
                        "read_file's output; must occur exactly once unless "
                        "replace_all=true"
                    ),
                },
                "new_string": {
                    "type": "string",
                    "description": "replacement text; empty deletes old_string",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "replace every occurrence of old_string instead of requiring exactly one",
                },
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "description": (
                        "several replacements for one file applied all-or-nothing "
                        "against the file as read, in place of old_string/new_string; "
                        "each entry's old_string must be non-empty and match the "
                        "original exactly once unless replace_all=true, and matches "
                        "must not overlap"
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_string": {
                                "type": "string",
                                "minLength": 1,
                                "description": "exact text to replace, copied byte for byte from read_file's output",
                            },
                            "new_string": {
                                "type": "string",
                                "description": "replacement text; empty deletes old_string",
                            },
                            "replace_all": {
                                "type": "boolean",
                                "description": "replace every occurrence of old_string in this entry",
                            },
                        },
                        "required": ["old_string", "new_string"],
                    },
                },
            },
            "required": ["path"],
        }
        self.read_only = False
        self._notify = notify
        self._root = root

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = self._root if self._root is not None else Path.cwd()
        path = root / _input_path(arguments["path"])
        shown = _display(path, root)
        _refuse_oversized(path, shown, "edit_file")
        entries: list[tuple[str, str, bool]] | None = None
        old = new = ""
        replace_all = False
        if "edits" in arguments:
            entries = _edit_entries(arguments)
        else:
            if "old_string" not in arguments or "new_string" not in arguments:
                raise ValueError(
                    "edit_file needs either edits or both old_string and new_string"
                )
            old = normalize_lf(arguments["old_string"])
            if not old:
                raise ValueError("old_string must not be empty")
            new = normalize_lf(arguments["new_string"])
            replace_all = arguments.get("replace_all", False)
            if not isinstance(replace_all, bool):
                raise ValueError("replace_all must be a boolean")

        def apply() -> tuple[str, str, bytes, int, list[str]]:
            """Read, check and write under the path lock; answer the decoded
            text before, the decoded text after, the landed bytes, how many
            occurrences moved (0 for an ``edits`` call) and the after_write
            notes."""
            with _path_lock(path):
                before = after = ""
                count = 0
                landed: bytes | None = None
                error: BaseException | None = None
                try:
                    raw = path.read_bytes()
                    decoded = decode(raw, shown=shown)
                    before = decoded.text
                    decoded.check_writable(shown=shown)
                    if entries is None:
                        count = before.count(old)
                        if count == 0:
                            raise ValueError(_edit_miss(before, old, path))
                        if count > 1 and not replace_all:
                            raise ValueError(
                                f"old_string matches {count} times in {path} (lines "
                                f"{_match_lines(before, old)}); edit needs a unique match"
                            )
                        after = before.replace(old, new)
                    else:
                        after = _replace_edits(before, entries, path)
                    landed = decoded.encode(after, shown=shown)
                    atomic_write_bytes(_write_target(path), landed)
                except Exception as exc:
                    error = exc
                notes = _after_write(
                    self._notify, self, path, before, None if error else after, error
                )
            _settle(error, notes)
            assert landed is not None
            return before, after, landed, count, notes

        before, after, landed, count, notes = await anyio.to_thread.run_sync(apply)
        if entries is not None:
            old_lines = sum(_lines(old) for old, _, _ in entries)
            new_lines = sum(_lines(new) for _, new, _ in entries)
            head = f"edited {shown} ({old_lines} -> {new_lines} lines)"
        else:
            delta = f"{_lines(old)} -> {_lines(new)} lines"
            head = f"edited {shown} ({delta})"
            if replace_all:
                head = f"edited {shown} ({count} replaced; {delta})"
        return _write_result(
            head, _unified(before, after, shown), after, landed, notes
        )


#: Process-group leaders (the session leader pid) whose group may still have
#: members: a command that returns while ``cmd &`` children keep running.
_live_groups: set[int] = set()
_live_groups_lock = threading.Lock()


def _remember_group(pgid: int) -> None:
    with _live_groups_lock:
        _live_groups.add(pgid)


def _forget_group(pgid: int) -> None:
    with _live_groups_lock:
        _live_groups.discard(pgid)


def _spawn_kwargs() -> dict[str, Any]:
    """Spawn options that give the child its own group: POSIX starts a new
    session (the pid is the group id and ``killpg`` reaches members), Windows
    uses a new process group (``taskkill /T`` walks the tree)."""
    if _WINDOWS:
        return {
            "creationflags": getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
            )
        }
    return {"start_new_session": True}


def _group_alive(pgid: int) -> bool:
    """Whether any member of the process group still runs.

    Windows has no process-group liveness probe through ``killpg``; the
    Windows branch answers False so callers report no survivors there."""
    if _WINDOWS:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _group_members(pgid: int) -> list[int]:
    """Live pids in the process group, read from ``/proc``; Windows answers
    an empty list (no ``/proc`` and no ``getpgid``)."""
    if _WINDOWS:
        return []
    members: list[int] = []
    with contextlib.suppress(OSError):
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                if os.getpgid(pid) == pgid:
                    members.append(pid)
            except (ProcessLookupError, PermissionError, OSError):
                continue
    return sorted(members)


def _background_note(pgid: int) -> str:
    """A note naming the group's survivors, or empty when the group is gone.

    A completed command whose background children still run keeps its group
    registered so ``teardown`` can kill it; a fully finished command is
    forgotten here. Windows has no group liveness probe, so ``_group_alive``
    answers False and this never reports survivors there.
    """
    if not _group_alive(pgid):
        _forget_group(pgid)
        return ""
    members = _group_members(pgid) or [pgid]
    pids = ", ".join(str(pid) for pid in members)
    return f"background: {len(members)} process(es) still running (pids {pids})"


def _group_gone(pid: int, proc: Any) -> bool:
    """Whether the process group has exited, after letting ``proc`` reap its
    leader so a zombie does not keep ``killpg(0)`` answering alive."""
    if proc is not None:
        with contextlib.suppress(ProcessLookupError, OSError):
            poll = getattr(proc, "poll", None)
            if poll is not None:
                poll()
            else:
                _ = proc.returncode
    return not _group_alive(pid)


def _await_group_gone(pid: int, proc: Any) -> bool:
    """Wait at most ``_KILL_GRACE`` for the group to exit; True when it did."""
    deadline = time.monotonic() + _KILL_GRACE
    while True:
        if _group_gone(pid, proc):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(_KILL_POLL, remaining))


async def _await_group_gone_async(pid: int, proc: Any) -> bool:
    """Wait at most ``_KILL_GRACE`` for the group to exit without blocking
    the event loop; True when it did."""
    deadline = time.monotonic() + _KILL_GRACE
    while True:
        if _group_gone(pid, proc):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await anyio.sleep(min(_KILL_POLL, remaining))


def _signal_group(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, sig)


def _request_group_exit(pid: int, proc: Any) -> None:
    """Send the first termination signal without waiting: ``SIGTERM`` to the
    POSIX group, ``taskkill /F /T`` plus ``proc.kill()`` on Windows."""
    if _WINDOWS:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        if proc is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                proc.kill()
        return
    _signal_group(pid, signal.SIGTERM)


def _escalate_group(pid: int, proc: Any) -> None:
    """Wait out ``_KILL_GRACE`` after ``SIGTERM`` and send ``SIGKILL`` to
    survivors; a no-op on Windows, where ``taskkill /F`` already ended the
    tree."""
    if _WINDOWS:
        return
    if _await_group_gone(pid, proc):
        return
    _signal_group(pid, signal.SIGKILL)


def _kill_group(pid: int, proc: Any = None) -> None:
    """Kill ``pid``'s process tree after a bounded graceful window.

    POSIX sends ``SIGTERM`` to the process group, waits at most ``_KILL_GRACE``
    for it to exit, then sends ``SIGKILL`` to anything that survives. Windows
    runs ``taskkill /F /T`` and falls back to ``proc.kill()`` when given.
    Blocking: async callers use ``_kill_group_async``."""
    _request_group_exit(pid, proc)
    _escalate_group(pid, proc)


async def _kill_group_async(pid: int, proc: Any = None) -> None:
    """``_kill_group`` without blocking the event loop: the grace wait polls
    with ``anyio.sleep``; Windows runs the blocking ``taskkill`` in a worker
    thread. A cancelled caller skips the rest of the grace, still sends
    ``SIGKILL`` to the survivors, then re-raises."""
    if _WINDOWS:
        await anyio.to_thread.run_sync(_kill_group, pid, proc)
        return
    _signal_group(pid, signal.SIGTERM)
    try:
        if await _await_group_gone_async(pid, proc):
            return
    except BaseException:
        # Cancellation must not leave a SIGTERM-trapping group behind: the
        # synchronous kill had no checkpoint in the grace window.
        _signal_group(pid, signal.SIGKILL)
        raise
    _signal_group(pid, signal.SIGKILL)


def _kill_tree(proc: Any) -> None:
    """Kill the command's whole process tree after the graceful window; on
    POSIX the group is its session, on Windows ``taskkill /F /T`` walks it
    and ``proc.kill()`` backs up the leader."""
    _kill_group(proc.pid, proc)


async def _kill_tree_async(proc: Any) -> None:
    """``_kill_tree`` without blocking the event loop."""
    if _WINDOWS:
        await anyio.to_thread.run_sync(_kill_tree, proc)
        return
    await _kill_group_async(proc.pid, proc)


#: How many background jobs may run at once; one runaway turn must not fill
#: the process table.
_JOBS_LIMIT = 64

#: How many background job records a registry keeps in total, live and
#: finished; past this, the oldest finished records are evicted.
_JOBS_RETAINED = 512

@dataclass
class _Job:
    """One background command: the process, its log, and its outcome."""

    id: str
    proc: Any
    log: Path
    command: str
    started: float
    finished: float | None = None
    thread: threading.Thread | None = None
    cwd: str = ""
    session: str = ""
    started_wall: float = 0.0
    finished_wall: float | None = None
    stopped: bool = False
    stopping: bool = False
    stop_done: threading.Event | None = None
    on_escalated: Callable[[], None] | None = None


def _job_running(job: _Job) -> bool:
    """Whether the job still owns a running process: its leader, or on
    POSIX any survivor of its process group after the leader exited. A
    launcher whose child outlives it stays stoppable and killable at
    teardown; ``poll`` blocks on nothing and the group probe is one
    ``killpg``. Windows has no group liveness probe, so there the leader
    alone decides."""
    if job.proc.poll() is None:
        return True
    return _group_alive(job.proc.pid)


def _signal_job(job: _Job, lock: threading.Lock) -> bool:
    """Mark a running ``job`` stopped, send its group ``SIGTERM`` without
    waiting, and start the background escalation that sends ``SIGKILL`` after
    ``_KILL_GRACE`` and then emits ``TASK_UPDATED``. True when the job was
    running (including one whose stop is already in flight, and one whose
    leader exited but whose group still has survivors), False when it is
    unknown or fully gone."""
    with lock:
        if job.stopping:
            if not _job_running(job):
                return False
            retry = True
        elif not _job_running(job):
            return False
        else:
            job.stopped = True
            job.stop_done = threading.Event()
            job.stopping = True
            retry = False
    # POSIX sends SIGTERM with a plain syscall; Windows runs taskkill, which
    # blocks, so its whole stop runs on the escalation thread. A stop asked
    # again while the escalation is in flight re-sends SIGTERM.
    if not _WINDOWS:
        _signal_group(job.proc.pid, signal.SIGTERM)
    if retry:
        return True

    def escalate() -> None:
        try:
            if _WINDOWS:
                _request_group_exit(job.proc.pid, job.proc)
            _escalate_group(job.proc.pid, job.proc)
            _await_job_reaped(job)
            if job.on_escalated is not None:
                job.on_escalated()
        finally:
            if job.stop_done is not None:
                job.stop_done.set()

    threading.Thread(target=escalate, daemon=True).start()
    return True


def _await_job_reaped(job: _Job) -> None:
    """Wait briefly for ``job``'s process to be reaped so the event posted
    after the escalation carries its exit code instead of ``running``."""
    deadline = time.monotonic() + _KILL_GRACE
    while _job_running(job) and time.monotonic() < deadline:
        time.sleep(_KILL_POLL)


def _prune_finished(jobs: dict[str, _Job], limit: int) -> None:
    """Evict the oldest finished records from ``jobs`` until it holds at most
    ``limit`` entries; live jobs are never evicted. ``jobs`` is
    insertion-ordered, so the oldest finished records come first."""
    excess = len(jobs) - limit
    if excess <= 0:
        return
    for jid in [jid for jid, job in jobs.items() if not _job_running(job)][:excess]:
        jobs.pop(jid, None)


def _elapsed(job: _Job) -> float:
    """Seconds since the job started: until now while it runs."""
    if _job_running(job):
        return time.monotonic() - job.started
    end = job.finished if job.finished is not None else time.monotonic()
    return end - job.started


def _job_state(job: _Job) -> str:
    """The job's state word: ``running`` or ``exited <code>``."""
    code = job.proc.poll()
    return "running" if code is None else f"exited {code}"


def _task_status(job: _Job) -> str:
    state = _job_state(job)
    if state == "running":
        return f"task {job.id}: running (pid {job.proc.pid}, {_elapsed(job):.0f}s)"
    return f"task {job.id}: {state} after {_elapsed(job):.0f}s"


#: How much of a job log ``task logs`` reads before taking its last lines.
_TAIL_BYTES = 64 * 1024


def _tail(job: _Job, lines: int) -> str:
    """The last ``lines`` lines of the job's log, head-clipped for the wire."""
    try:
        with job.log.open("rb") as log:
            log.seek(0, 2)
            size = log.tell()
            log.seek(max(0, size - _TAIL_BYTES))
            text = log.read().decode("utf-8", errors="replace")
    except OSError:
        text = ""
    if not text:
        return "(no output yet)"
    return _head("\n".join(text.splitlines()[-lines:]))


class _TaskService:
    """The background-task registry and structured event source.

    An assembly's ``CodingTools`` owns a service and provides it as the
    ``BackgroundTasks`` capability. Directly constructed tools share the
    lazily created default service from ``_default_task_service``.
    """

    def __init__(self, emit: Callable[[str, TaskInfo], None] | None = None) -> None:
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._dir: Path | None = None
        self._emit = emit
        self._spawning = 0

    def _info(self, job: _Job) -> TaskInfo:
        code = job.proc.poll()
        if code is None:
            state = "running"
        elif job.stopped:
            state = "stopped"
        elif code != 0:
            state = "failed"
        else:
            state = "exited"
        return TaskInfo(
            id=job.id,
            command=job.command,
            cwd=job.cwd,
            state=state,
            exit_code=code,
            started_at=job.started_wall or time.time(),
            finished_at=job.finished_wall,
            session=job.session,
        )

    def _emit_job(self, kind: str, job: _Job) -> None:
        if self._emit is None:
            return
        # Task events are display-only; a broken subscriber never kills the
        # command or its waiter.
        with contextlib.suppress(Exception):
            self._emit(kind, self._info(job))

    def _wait(self, job: _Job) -> None:
        job.proc.wait()
        job.finished = time.monotonic()
        job.finished_wall = time.time()
        with self._lock:
            stop_done = job.stop_done if job.stopping else None
        if stop_done is not None:
            # A stop's escalation posts TASK_UPDATED before TASK_FINISHED.
            stop_done.wait()
        self._emit_job(TASK_FINISHED, job)

    def start_job(self, command: str, cwd: Path, session: str = "") -> _Job:
        with self._lock:
            live = sum(1 for job in self._jobs.values() if _job_running(job))
            if live + self._spawning >= _JOBS_LIMIT:
                raise ValueError(
                    f"too many background tasks ({_JOBS_LIMIT}); stop one with the task tool"
                )
            if self._dir is None:
                self._dir = Path(tempfile.mkdtemp(prefix="coco-jobs-"))
            job_id = uuid.uuid4().hex[:12]
            log_path = self._dir / f"{job_id}.log"
            self._spawning += 1
        # The spawn runs outside the lock so list/get/stop do not wait on it;
        # the pending slot keeps the limit honest across concurrent starts.
        try:
            with log_path.open("wb") as log:
                proc = subprocess.Popen(
                    invocation(shell_name(), command, shell_executable()),
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **_spawn_kwargs(),
                )
        except BaseException:
            with self._lock:
                self._spawning -= 1
            raise
        job = _Job(
            id=job_id,
            proc=proc,
            log=log_path,
            command=command,
            started=time.monotonic(),
            cwd=str(cwd),
            session=session,
            started_wall=time.time(),
            on_escalated=lambda: self._emit_job(TASK_UPDATED, job),
        )
        with self._lock:
            self._spawning -= 1
            self._jobs[job_id] = job
            _prune_finished(self._jobs, _JOBS_RETAINED)
        thread = threading.Thread(target=self._wait, args=(job,), daemon=True)
        job.thread = thread
        self._emit_job(TASK_STARTED, job)
        thread.start()
        return job

    def job(self, task_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(task_id)

    def live(self) -> list[_Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [job for job in jobs if _job_running(job)]

    def list(self) -> tuple[TaskInfo, ...]:
        with self._lock:
            jobs = list(self._jobs.values())
        return tuple(self._info(job) for job in jobs)

    def get(self, task_id: str) -> TaskInfo | None:
        job = self.job(task_id)
        return None if job is None else self._info(job)

    def logs(self, task_id: str, tail: int | None = None) -> str:
        job = self.job(task_id)
        if job is None:
            return ""
        try:
            with job.log.open("rb") as log:
                if tail is None:
                    text = log.read().decode("utf-8", errors="replace")
                else:
                    log.seek(0, 2)
                    size = log.tell()
                    log.seek(max(0, size - _TAIL_BYTES))
                    text = log.read().decode("utf-8", errors="replace")
                    text = "\n".join(text.splitlines()[-tail:])
        except OSError:
            return ""
        return text

    def stop(self, task_id: str) -> bool:
        """Signal a live task's group and return at once; a background thread
        waits out ``_KILL_GRACE``, escalates to ``SIGKILL`` and posts
        ``TASK_UPDATED``. Called on the runtime's event-loop thread, so no
        part of it may block."""
        with self._lock:
            job = self._jobs.get(task_id)
        if job is None:
            return False
        return _signal_job(job, self._lock)

    def status_text(self, job: _Job) -> str:
        return _task_status(job)

    def list_text(self) -> str:
        with self._lock:
            jobs = list(self._jobs.values())
        if not jobs:
            return "(no tasks)"
        lines = []
        for job in jobs:
            state = _job_state(job)
            head = " ".join(job.command.split())[:80]
            lines.append(f"task {job.id}: {state} ({_elapsed(job):.0f}s) {head}")
        return "\n".join(lines)

    def tail_text(self, job: _Job, lines: int) -> str:
        return _tail(job, lines)

    async def teardown(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
            self._jobs.clear()
            jobs_dir = self._dir
            self._dir = None
        for job in jobs:
            if _job_running(job):
                await _kill_group_async(job.proc.pid, job.proc)
        for job in jobs:
            if job.thread is not None:
                await anyio.to_thread.run_sync(job.thread.join, 5.0)
        if jobs_dir is not None:
            shutil.rmtree(jobs_dir, ignore_errors=True)


#: The shared registry for directly constructed tools (``RunCommand()``,
#: ``Task()``, ``CodingTools()``); ``CodingTools.teardown`` drains it.
_DEFAULT_TASKS: _TaskService | None = None


def _default_task_service() -> _TaskService:
    global _DEFAULT_TASKS
    if _DEFAULT_TASKS is None:
        _DEFAULT_TASKS = _TaskService()
    return _DEFAULT_TASKS


def _parse_run_args(arguments: Mapping[str, Any]) -> tuple[float, bool]:
    """``run_command``'s validated timeout and background flag."""
    raw_timeout = arguments.get("timeout")
    background = bool(arguments.get("background", False))
    if raw_timeout is None:
        return _DEFAULT_TIMEOUT, background
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or raw_timeout <= 0
    ):
        raise ValueError("timeout must be a positive number of seconds")
    return float(raw_timeout), background


#: What ``run_command``'s description says about one shell family: how the
#: family is named, the common commands the dedicated tools answer, how a
#: directory change reads there, how the ``cwd`` parameter asks for it, and
#: how to look a command up. Keyed by ``coco.api.shells``'s family names --
#: the same names the invocation row carries -- so the prompt names no shell
#: the runner does not start. The rows differ where the shells do: a bash line
#: reads with ``cat`` and ``ls``, a PowerShell one with ``Get-Content`` and
#: ``Get-ChildItem``; only bash's policy intercepts the write and directory
#: spellings it names, so the PowerShell row states the dedicated-tool
#: preference as guidance and names no refusal there or in ``cwd_note``. The
#: documentation row is how the shell itself answers "what does this do":
#: ``man``/``--help``/``help`` under bash, ``Get-Help`` (and the about_
#: topics) under PowerShell.
@dataclass(frozen=True)
class _ShellPrompt:
    name: str
    commands: str
    directory: str
    cwd_note: str
    docs: str


_SHELL_PROMPTS: Mapping[str, _ShellPrompt] = MappingProxyType(
    {
        "bash": _ShellPrompt(
            name="bash",
            commands=(
                "cat, head, tail and grep over files are served through "
                "read_file, ls through glob, a plain curl through web_fetch; "
                "shell file writes (>, >>, tee, sed -i, open(..., 'w')) and "
                "heredoc input are refused -- write the content with "
                "write_file, edit with edit_file, then run the file."
            ),
            directory="a cd, pushd or popd segment is refused",
            cwd_note="Set it instead of cd -- a cd segment is refused",
            docs=(
                "look a command up with man <command> or <command> --help, "
                "and a shell builtin with help <builtin>"
            ),
        ),
        "powershell": _ShellPrompt(
            name="PowerShell",
            commands=(
                "use read_file for Get-Content and Select-String over files, "
                "glob for Get-ChildItem, web_fetch for Invoke-WebRequest, and "
                "write_file or edit_file for file writes (Set-Content, "
                "Add-Content, Out-File, Tee-Object, >, >>) or a here-string "
                "(@'...'@), then run the file."
            ),
            directory="a directory is declared with cwd, not with a cd or Set-Location segment",
            cwd_note="Set it instead of cd or Set-Location",
            docs=(
                "look a command up with Get-Help <command> -Full, list a "
                "cmdlet's parameters with Get-Help <command> -Parameter *, "
                "and read a topic with Get-Help about_<topic> -- there is no "
                "man page for a cmdlet"
            ),
        ),
    }
)


def _run_description(prompt: _ShellPrompt, executable: str = "") -> str:
    """``run_command``'s description for one shell family: the shared
    timeout, output and ``cwd`` rules around that family's commands.

    ``executable`` is the configured shell path, named when it is not the
    family's plain name -- a session on ``/opt/pwsh-bin-7.6/pwsh`` should see
    which binary its lines go to, not just the family's word for it."""
    head = f"Run one command line with {prompt.name}"
    if executable and Path(executable).name != prompt.name.lower():
        head += f" ({executable})"
    return (
        f"{head} and return its exit code, "
        "stdout and stderr; a non-zero exit is data, not a failure. The "
        "command runs in cwd -- a directory inside the working tree or the "
        "system temp directory, the working tree when omitted; to run inside "
        "a subdirectory set cwd to it (cwd=\"src\" runs in <tree>/src): "
        f"{prompt.directory}, and every result carries (in <path>). "
        "Foreground runs default to 60 s and cap at 180 s; a timeout kills "
        "the process group and keeps the partial output -- for longer work "
        "pass background=true and read the task with the task tool. "
        f"Prefer the dedicated tools for the common work: {prompt.commands} "
        f"To {prompt.docs}. "
        "Each output stream is clipped past 30000 characters."
    )


class RunCommand:
    """``run_command``: one command in the platform's shell; a non-zero exit
    is data, not failure.

    A foreground command runs against a timeout (``_DEFAULT_TIMEOUT``, or the
    call's ``timeout``, clamped to the cap with a notice; a milliseconds-shaped
    value is read as milliseconds). A timeout kills the command's process group
    and still returns what it managed to say. The cap is configurable through
    the ``tools`` config section's ``timeout_cap`` (default 180).
    ``background=true`` starts the command as a task instead, so longer work
    outlives the turn and is inspected through the ``task`` tool; a background
    task ignores ``timeout``.

    ``cwd`` is the directory the command runs in: an existing directory
    inside the working tree or the platform temp directory, ``~`` expanded;
    empty is the working tree itself (``coco.api.shells.work_dir``). Every result names the
    directory it ran in -- ``(in <path>)`` closes the head line -- and the
    policy refuses ``cd``, ``pushd`` and ``popd``: a change inside the line
    would move the shell somewhere the declaration never named, so work
    across directories is separate calls, each with its own ``cwd``.
    The directory is resolved before the policy reads the line, and handed
    to it: a ``cp``/``mv`` target is judged where the shell will find it.
    The refusal of a directory change is the bash-family policy's; the
    PowerShell family declines every command and keeps the guidance only.

    ``work_path``, ``workdir`` and ``pwd`` are declared aliases of ``cwd``
    (``aliases``, the ``Tool`` contract): a weak free model sent ``workdir``
    in 14 of 15 probes whatever the description said, and the refusal that
    met it cost a round each time. The loop maps an alias onto ``cwd``
    before the call is checked, so ``run()`` reads ``cwd`` only and the
    schema stays without the aliases.
    """

    #: Declared argument aliases (``Tool``): the prior's name -> the
    #: canonical one. A proxy: the mapping is the class's constant.
    aliases: Mapping[str, str] = MappingProxyType({"work_path": "cwd", "workdir": "cwd", "pwd": "cwd"})

    def __init__(
        self,
        timeout_cap: float = _FOREGROUND_CAP,
        *,
        policy: Callable[[str, Path], CommandVerdict | None] | None = None,
        servants: Mapping[str, Tool] | None = None,
        root: Path | None = None,
        tasks: _TaskService | None = None,
        session: str = "",
    ) -> None:
        self._root = root
        self._tasks = _default_task_service() if tasks is None else tasks
        self._session = session
        self._timeout_cap = timeout_cap
        #: The command policy consults before a shell ever starts, with the
        #: command and the directory it would run in: ``serve`` replies with
        #: a file tool's own result, ``deny`` refuses with the replacement's
        #: name. ``None`` runs every command as written.
        self._policy = policy
        self._servants = dict(servants or {})
        self.name = "run_command"
        shell = _SHELL_PROMPTS[shell_name()]
        self.description = _run_description(shell, shell_executable())
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": f"one command line for {shell.name}",
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "seconds a foreground run may take before it is "
                        "killed, partial output kept; default 60, capped at "
                        "the configured cap (180 by default); a background "
                        "task ignores it"
                    ),
                },
                "background": {
                    "type": "boolean",
                    "description": (
                        "run as a background task and return its task id "
                        "instead of waiting; read it with the task tool"
                    ),
                },
                "cwd": {
                    "type": "string",
                    "description": (
                        "the directory the command runs in: an existing "
                        "directory inside the working tree or the system temp "
                        "directory (~ expanded); empty runs in the working "
                        f"tree. {shell.cwd_note} (\"src\" runs the command "
                        "in <tree>/src); work_path, workdir and pwd are "
                        "accepted as aliases"
                    ),
                },
            },
            "required": ["command"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        cwd = work_dir(arguments, self._root)
        verdict = self._policy(arguments["command"], cwd) if self._policy is not None else None
        if verdict is not None and verdict.action == "deny":
            raise ValueError(verdict.reason)
        if verdict is not None:
            served = await self._serve(verdict, cwd)
            if served is not None:
                return served
        timeout, background = _parse_run_args(arguments)
        if background:
            job = self._tasks.start_job(arguments["command"], cwd, self._session)
            return f"task {job.id} (pid {job.proc.pid}): running (in {cwd.as_posix()})"
        notice = ""
        if timeout > self._timeout_cap:
            if timeout >= 1000.0:
                # A value like 300000 is milliseconds, not seconds: nobody
                # asks for 80 hours of foreground time under a 180 s cap.
                timeout /= 1000.0
            if timeout > self._timeout_cap:
                notice = (
                    f"(timeout capped at {self._timeout_cap:g}s of the requested "
                    f"{timeout:g}s; use background=true for longer runs)"
                )
                timeout = self._timeout_cap

        command = invocation(shell_name(), arguments["command"], shell_executable())
        # The command runs in its own session so the timeout can kill the
        # whole tree: killing the direct child alone leaves a pipeline's
        # members (``... | grep ...``) orphaned and running.
        proc = await anyio.open_process(
            command,
            stdin=subprocess.DEVNULL,
            stdout=PIPE,
            stderr=PIPE,
            cwd=cwd,
            **_spawn_kwargs(),
        )
        # The pid is the session leader and therefore the process-group id.
        _remember_group(proc.pid)
        out = _OutputSink()
        err = _OutputSink()
        pending = 2
        drained = anyio.Event()

        async def drain(stream: Any, sink: _OutputSink) -> None:
            nonlocal pending
            async for chunk in stream:
                sink.extend(chunk)
            pending -= 1
            if pending == 0:
                drained.set()

        timed_out = False
        try:
            with anyio.fail_after(timeout):
                async with anyio.create_task_group() as group:
                    group.start_soon(drain, proc.stdout, out)
                    group.start_soon(drain, proc.stderr, err)
                    await proc.wait()
                    # The leader is gone. A background child still holds the
                    # pipe's write end, so waiting for EOF would wait for it;
                    # give the drains a moment to take what the leader wrote,
                    # then stop them.
                    with anyio.move_on_after(_DRAIN_GRACE):
                        await drained.wait()
                    group.cancel_scope.cancel()
        except TimeoutError:
            # Kill the tree, reap it, and keep what the drains already hold:
            # the partial output is the most useful thing the result carries.
            timed_out = True
            await _kill_tree_async(proc)
            _forget_group(proc.pid)
            with anyio.move_on_after(1.0):
                await proc.wait()
        finally:
            if proc.returncode is None:
                # Aborted while the leader still runs -- cancellation
                # (Ctrl+C, the turn's cancel watcher, agent.turn.cancel)
                # or an error before ``wait`` returned. Mirror the timeout
                # branch: kill the whole tree and forget the group, so a
                # ``cmd &`` child does not outlive the turn until assembly
                # teardown. The shield lets the SIGTERM grace and SIGKILL
                # escalation complete despite the pending cancellation.
                with anyio.CancelScope(shield=True):
                    await _kill_tree_async(proc)
                _forget_group(proc.pid)
            with contextlib.suppress(Exception):
                await proc.aclose()
        out_text = bytes(out.buffer).decode("utf-8", errors="replace")
        err_text = bytes(err.buffer).decode("utf-8", errors="replace")
        # Where it ran rides the head line: the model can always confirm its
        # location, and a kill that left no exit code still names it.
        where = f"(in {cwd.as_posix()})"
        sections = []
        if notice:
            sections.append(notice)
        sections.append(f"exit {proc.returncode} {where}" if proc.returncode is not None else where)
        if out_text:
            sections += ["stdout:", _head(out_text, clipped=out.clipped)]
        if err_text:
            sections += ["stderr:", _head(err_text, clipped=err.clipped)]
        if timed_out:
            sections.append(
                f"(timed out after {timeout:g}s; partial output above; "
                "re-run with background=true for longer work)"
            )
        else:
            background_note = _background_note(proc.pid)
            if background_note:
                sections.append(background_note)
        return "\n".join(sections)

    async def _serve(self, verdict: CommandVerdict, cwd: Path) -> str | None:
        """The result of a serve verdict: every tool it names, in order, under
        one ``[served by …]`` line that carries the verdict's note and, like
        every result, the directory the call declared. ``None`` when a named
        tool is not among the servants, so the shell runs the command as
        written.

        The file tools resolve a relative path against the working tree, so
        under a declared ``cwd`` a served read is handed the path under
        that directory; a listing's glob is rooted at the tree and cannot be
        moved, so a listing is left to the shell, which runs it in ``cwd``."""
        serves = (verdict, *verdict.also)
        base_root = (self._root if self._root is not None else Path.cwd()).resolve()
        declared = cwd != base_root
        servants: list[Tool] = []
        calls: list[dict[str, Any]] = []
        for serve in serves:
            servant = self._servants.get(serve.tool)
            if servant is None or (declared and serve.tool == "glob"):
                return None
            arguments = dict(serve.arguments)
            path = _input_path(str(arguments.get("path", "")))
            if declared and path and not Path(path).is_absolute():
                arguments["path"] = str(cwd / path)
            servants.append(servant)
            calls.append(arguments)
        header = f"[served by {', '.join(dict.fromkeys(serve.tool for serve in serves))}"
        if verdict.reason:
            header += f" — {verdict.reason}"
        header += f"] (in {cwd.as_posix()})"
        results = [
            await servant.run(arguments) for servant, arguments in zip(servants, calls, strict=True)
        ]
        return header + "\n" + "\n\n".join(results)


class Task:
    """``task``: inspect, read or stop a background command started above."""

    def __init__(self, tasks: _TaskService | None = None) -> None:
        self._tasks = _default_task_service() if tasks is None else tasks
        self.name = "task"
        self.description = (
            "Inspect, read or stop a background task started by run_command "
            "with background=true. action=list lists every task and needs no "
            "id; status, logs and stop need the task id run_command returned. "
            "status reports running or the exit code; logs returns the last "
            "lines of the task's output (default 200, at most 1000); stop "
            "kills the task's process group and reports its exit code."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "logs", "stop", "list"],
                    "description": (
                        "list: every task, no id needed; status: running or "
                        "the exit code; logs: the last lines of output; stop: "
                        "kill the task's process group"
                    ),
                },
                "id": {
                    "type": "string",
                    "description": (
                        "task id, as returned by run_command with "
                        "background=true; required for status, logs and stop"
                    ),
                },
                "lines": {
                    "type": "integer",
                    "description": "log lines to read, for action=logs (default 200, at most 1000)",
                },
            },
            "required": ["action"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        action = arguments["action"]
        if action == "list":
            return self._tasks.list_text()
        if action not in {"status", "logs", "stop"}:
            raise ValueError(f"task: unknown action {action!r}")
        task_id = arguments.get("id")
        if not task_id:
            raise ValueError(f"task: id is required for {action}")
        job = self._tasks.job(task_id)
        if job is None:
            return f"(unknown task: {task_id})"
        if action == "status":
            return self._tasks.status_text(job)
        if action == "logs":
            raw = arguments.get("lines", 200)
            lines = raw if isinstance(raw, int) and not isinstance(raw, bool) else 200
            lines = max(1, min(1000, lines))
            return await anyio.to_thread.run_sync(self._tasks.tail_text, job, lines)
        # action == "stop"; base the result on the stop itself so a fully
        # gone task is never reported as stopped.
        if not self._tasks.stop(task_id):
            return f"task {task_id}: not running"
        if job.thread is not None:
            await anyio.to_thread.run_sync(job.thread.join, 5.0)
        code = job.proc.poll()
        if code is None:
            # The group kill did not reach the leader; kill it directly and
            # give the waiter a last brief chance to reap.
            with contextlib.suppress(ProcessLookupError, OSError):
                job.proc.kill()
            with anyio.move_on_after(1.0):
                await anyio.to_thread.run_sync(job.proc.wait)
            code = job.proc.poll()
        return f"task {job.id}: stopped (exit {code})"


def _check_glob(name: str, pattern: str) -> str:
    """Reject a glob whose file match can only be empty for the wrong reason,
    and return it with Windows backslashes normalized to ``/``.

    An empty, absolute or trailing-slash pattern would otherwise answer
    ``(no matches)`` and leave the caller guessing whether the tree or the
    pattern was wrong. On Windows a drive path (``C:\\...``, ``C:/...``) is
    absolute too. A trailing slash selects directories only, and every glob
    here matches files; ``vendor/**`` is how the files under one are named.
    """
    pattern = _input_glob(pattern)
    if not pattern:
        raise ValueError(f"Unacceptable {name}: ''")
    if PurePosixPath(pattern).is_absolute() or (
        _WINDOWS and PureWindowsPath(pattern).is_absolute()
    ):
        raise NotImplementedError("Non-relative patterns are unsupported")
    if pattern.endswith("/"):
        raise ValueError(
            f"Unacceptable {name}: {pattern!r} selects directories only; "
            f"match the files under one with e.g. 'vendor/**'"
        )
    return pattern


def _scan_glob(root: Path, pattern: str) -> tuple[list[Path], bool]:
    """The files under ``root`` matching ``pattern``, in walk order, capped.

    The cap counts matches, not entries visited: ignored or non-matching
    files cannot consume it. ``stopped`` reports that a further match exists,
    which is what the truncation note means.
    """
    pattern = _input_glob(pattern)

    def matches(path: Path) -> bool:
        return PurePosixPath(path.relative_to(root).as_posix()).full_match(pattern)

    found: list[Path] = []
    for path in walk_files(root):
        if not matches(path):
            continue
        if len(found) >= _GLOBS:
            return found, True
        found.append(path)
    return found, False


def _render_glob(root: Path, found: list[Path], stopped: bool) -> str:
    """One matching file per line, shown relative to ``root``, plus the cap
    note when a further match was left out."""
    if not found:
        return "(no matches)"
    lines = [_display(path, root) for path in found]
    if stopped:
        lines.append(f"(stopped at {_GLOBS} entries)")
    return "\n".join(lines)


class Glob:
    """``glob``: matching files, one per line, capped."""

    def __init__(self, root: Path | None = None) -> None:
        self.name = "glob"
        self._root = root
        self.description = (
            "List the files (never directories) under the working tree that "
            "match a glob pattern, sorted, one per line, at most 200 entries; "
            "** searches recursively (**/*.py finds every Python file). Find "
            "files by name here, by content with grep."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "glob pattern relative to the working tree; ** searches recursively",
                }
            },
            "required": ["pattern"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = self._root if self._root is not None else Path.cwd()
        pattern = _check_glob("pattern", arguments["pattern"])

        # The walk prunes ignored directories before reading them, so a
        # literal pattern such as ``.venv/**/*.py`` still cannot list one,
        # and it is lazy: the cap stops it without materializing the tree.
        found, stopped = await anyio.to_thread.run_sync(_scan_glob, root, pattern)
        return _render_glob(root, found, stopped)


def _glob_arg(name: str, value: Any) -> str | None:
    """An optional single glob filter, or ``None`` when it was not given.

    A value of any other type is a clear error: a list of globs or a number
    would otherwise silently filter nothing. The pattern itself is held to
    the same rules as ``glob`` and a ``read_file`` listing.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a glob string, not {type(value).__name__}")
    return _check_glob(name, value)


class Grep:
    """``grep``: line hits across the tree, capped on hits, files and bytes.

    A ``path`` that names one file searches that file alone, in the same
    ``path:line: text`` shape: the model that reaches for ``grep`` with a
    file used to get ``(no matches)``, since a file rglobs to nothing.
    ``include`` and ``exclude`` globs select candidate files by their path
    relative to the search root, before the file and hit caps count them.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.name = "grep"
        self._root = root
        self.description = (
            "Search every file under a directory (default the working tree), "
            "recursively, or the one file path names, line by line for a "
            "regular expression, and return the hits as path:line: text, at "
            "most 200 hits over the first 2000 files; files over 1 MB are "
            "skipped and counted in a trailing note. include and exclude "
            "globs narrow the candidate files by their path relative to the "
            "search root, before the file and hit caps; with neither, every "
            "non-ignored file is a candidate."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "regular expression to match per line",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "directory to search recursively, default the working "
                        "directory, or the one file to search"
                    ),
                },
                "include": {
                    "type": "string",
                    "description": (
                        "search only files whose path relative to the search "
                        "root matches this glob (e.g. **/*.py); when path names "
                        "one file, its basename relative to its parent "
                        "directory is matched (e.g. *.py); before the caps"
                    ),
                },
                "exclude": {
                    "type": "string",
                    "description": (
                        "skip files whose path relative to the search root "
                        "matches this glob (e.g. vendor/**); when path names "
                        "one file, its basename relative to its parent "
                        "directory is matched; applied after include"
                    ),
                },
            },
            "required": ["pattern"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        pattern = re.compile(arguments["pattern"])
        root = self._root if self._root is not None else Path.cwd()
        base = root / _input_path(arguments.get("path", "."))
        include = _glob_arg("include", arguments.get("include"))
        exclude = _glob_arg("exclude", arguments.get("exclude"))

        def candidates() -> Iterator[Path]:
            # An explicitly named file is searched as given: ignore rules
            # exist for tree walks, not for a path the caller chose. A
            # directory is a trusted search root (a symlink to a directory is
            # entered once as that root); the cap counts filtered files.
            # The ``is_file`` stat runs here, in the worker thread, not on the
            # event loop. For one file the filter root is its parent, so a
            # filter names it by basename; for a directory it is the directory.
            if base.is_file():
                filter_root = base.parent
                source: Iterable[Path] = (base,)
            else:
                filter_root = base
                source = walk_files(base)
            if include is None and exclude is None:
                # Unfiltered: no per-candidate Path is built at all.
                yield from islice(source, _FILES)
                return

            def selected(path: Path) -> bool:
                relative = PurePosixPath(path.relative_to(filter_root).as_posix())
                if include is not None and not relative.full_match(include):
                    return False
                return exclude is None or not relative.full_match(exclude)

            yield from islice((path for path in source if selected(path)), _FILES)

        iterator = candidates()
        hits: list[str] = []
        oversized = 0
        undecodable = 0
        unreadable = 0
        stopped = False

        def pull() -> Path | None:
            return next(iterator, None)

        def scan(path: Path, remaining: int) -> tuple[list[str], str | None, bool]:
            mark = _display(path, root)
            try:
                if path.stat().st_size > _FILE_BYTES:
                    return [], "oversized", False
                raw = path.read_bytes()
                decoded = decode(raw, shown=mark)
            except OSError:
                return [], "unreadable", False
            except DecodeError:
                return [], "undecodable", False
            lines = _split_lf(decoded.text)
            matched: list[str] = []
            for index, line in enumerate(lines, 1):
                if pattern.search(line):
                    matched.append(f"{mark}:{index}: {line.strip()}")
                    if len(matched) == remaining:
                        cut = any(pattern.search(later) for later in lines[index:])
                        return matched, None, cut
            return matched, None, False

        while len(hits) < _HITS:
            file = await anyio.to_thread.run_sync(pull)
            if file is None:
                break
            matched, status, cut = await anyio.to_thread.run_sync(
                scan, file, _HITS - len(hits)
            )
            if status == "oversized":
                oversized += 1
                continue
            if status == "undecodable":
                undecodable += 1
                continue
            if status == "unreadable":
                unreadable += 1
                continue
            hits.extend(matched)
            if cut:
                stopped = True

        # The cap can land exactly at a file boundary: the loop above ends
        # without probing the next file, so a later match would be missed and
        # the result would look complete. Probe the remaining candidates one
        # file at a time, stopping at the first further match, so the
        # truncation note is not dropped.
        if len(hits) >= _HITS and not stopped:
            while True:
                file = await anyio.to_thread.run_sync(pull)
                if file is None:
                    break
                matched, status, _ = await anyio.to_thread.run_sync(scan, file, 1)
                if status is None and matched:
                    stopped = True
                    break

        lines = hits or ["(no matches)"]
        notes = []
        if stopped:
            notes.append(f"(stopped at {_HITS} hits)")
        if oversized or undecodable or unreadable:
            parts = []
            if oversized:
                parts.append(
                    f"{oversized} oversized file{'s' if oversized > 1 else ''}"
                )
            if undecodable:
                parts.append(
                    f"{undecodable} binary or undecodable file{'s' if undecodable > 1 else ''}"
                )
            if unreadable:
                parts.append(
                    f"{unreadable} unreadable file{'s' if unreadable > 1 else ''}"
                )
            if len(parts) == 1:
                notes.append(f"(skipped {parts[0]})")
            else:
                total = oversized + undecodable + unreadable
                notes.append(
                    f"(skipped {total} file{'s' if total > 1 else ''}: "
                    f"{', '.join(parts)})"
                )
        return "\n".join([*lines, *notes])


#: One guidance line per built-in tool; ``CodingTools.tool_guidance`` emits
#: only the lines whose tool is in the effective toolset.
_TOOL_GUIDANCE: Mapping[str, str] = {
    "read_file": "Use read_file to inspect files instead of cat/head/tail in run_command.",
    "read_document": (
        "Use read_document to read a PDF's text layer; read_file refuses binary documents."
    ),
    "glob": "Use glob to find files and list directories instead of ls/find in run_command.",
    "grep": "Use grep to search file contents instead of grep/rg in run_command.",
    "write_file": (
        "Use write_file for changes, and compose file content inside the "
        "write_file call. Do not draft the whole file in your reasoning: the "
        "thinking text is not the deliverable, and it spends the output "
        "budget the tool call needs."
    ),
    "edit_file": (
        "Use edit_file for changes. For a long file, write the skeleton first "
        "and extend it with edit_file; after the one verification pass, stop."
    ),
    "run_command": "Use run_command only for what no dedicated tool does.",
}

class CodingTools(ToolPlugin):
    """Provides the built-in toolset through the tools extension point.

    Its ``tools`` config section is ``ToolsConfig``, whose docstring says what
    ``timeout_cap`` and ``intercept_commands`` do.
    """

    config_spec = ToolsConfig
    provides = ((BackgroundTasks, "builtin"),)
    resource_files = ("resources/task.yaml",)

    def __init__(self) -> None:
        self._timeout_cap = _FOREGROUND_CAP
        self._tools_by_session: dict[tuple[str, str], tuple[Tool, ...]] = {}
        self._tasks: _TaskService = _default_task_service()
        self._task_controller: TaskController | None = None
        self._policy: Callable[[str, Path], CommandVerdict | None] | None = None
        self._after_write: AfterWrite | None = None
        #: The assembly root: the working tree for a session with no ``cwd``
        #: of its own, resolved once in setup.
        self._assembly_root: Path | None = None
        #: Per session, the changed files already reported to the model:
        #: path -> (verb, added, removed). ``turn_notes`` speaks only when a
        #: round's numbers differ from what this map holds.
        self._reported_changes: dict[str, dict[str, tuple[str, int, int]]] = {}

    @hookimpl
    def turn_notes(
        self, session: Session, spec: ModelSpec, calls: Sequence[RoundCall]
    ) -> str | None:
        """Tell the model which files the previous round wrote or edited.

        The loop consults ``turn_notes`` before every model call and stages
        the text on that call only, so the note guides the next step without
        landing in the ledger. A path is mentioned again only after another
        write changes its counts; the turn's first call sees no calls and
        says nothing. The note names facts the model can verify -- the patch
        itself stays in the tool result the user reviews.
        """
        if not calls:
            # The turn's first model call: drop last turn's signatures so an
            # edit with matching counts in this turn is still reported.
            self._reported_changes.pop(session.id, None)
            return None
        reported = self._reported_changes.setdefault(session.id, {})
        fresh: list[str] = []
        for executed in calls:
            change = _changed_file(executed.call.name, executed.call.arguments, executed.result)
            if change is None:
                continue
            path, verb, added, removed = change
            signature = (verb, added, removed)
            if reported.get(path) == signature:
                continue
            reported[path] = signature
            fresh.append(f"- {path} ({verb}, +{added} -{removed})")
        if not fresh:
            return None
        return (
            "Files changed this turn:\n"
            + "\n".join(fresh)
            + "\nReview the result and mention the changed files in your reply."
        )

    async def setup(self, ctx: Context) -> None:
        """Register the extension points, then read the ``tools`` section."""
        #: Declared before the base setup registers this plugin's hooks: the
        #: registration guard must know ``command_policy``'s spec by then.
        ctx.register_hookspecs(CommandSpec)
        ctx.register_hookspecs(WriteSpec)
        ctx.register_hookspecs(ToolDisplaySpec)
        # The changed-file note works in any assembly that has the tools,
        # not only where the plan plugin already declared the spec.
        ctx.register_hookspecs(TurnNotesSpec)
        await super().setup(ctx)
        ctx.register_hooks(ToolDisplays())
        self._tasks = _TaskService(
            emit=lambda kind, info: ctx.emit(
                Event(kind=kind, detail={"task": msgspec.to_builtins(info)})
            )
        )
        ctx.provide(BackgroundTasks, "builtin", self._tasks)
        owner = ctx.plugin or "tools"
        controller = TaskController(ctx, f"{owner}/Task", self._tasks)
        ctx.register_resource_controller("Task", controller)
        self._task_controller = controller

        async def project_task(event: Event) -> None:
            raw = (event.detail or {}).get("task")
            if not isinstance(raw, Mapping):
                return
            try:
                info = msgspec.convert(dict(raw), TaskInfo)
            except Exception:
                return
            with contextlib.suppress(Exception):
                await controller.handle_event(info)

        with contextlib.suppress(ContractViolation):
            ctx.subscribe(
                project_task, kinds=TASK_EVENT_KINDS, name="task-resources"
            )
        cfg = ctx.config(ToolsConfig)
        self._timeout_cap = cfg.timeout_cap
        caller = getattr(ctx.hook, "command_policy", None) if cfg.intercept_commands else None
        if caller is None:
            self._policy = None
        else:

            def consult(command: str, cwd: Path) -> CommandVerdict | None:
                for verdict in caller(command=command, cwd=cwd):
                    if verdict is not None:
                        return verdict
                return None

            self._policy = consult
        # The write tools' post-write point: absent until a consumer registers
        # an implementation, so the getattr guard is what keeps it optional.
        self._after_write = getattr(ctx.hook, "after_write", None)
        self._shell_help_pages = ctx.config(ToolsConfig).shell_help_pages
        root = getattr(ctx, "root", None)
        self._assembly_root = Path(root) if root is not None else None
        self._tools_by_session = {}

    @hookimpl
    def command_policy(self, command: str, cwd: Path) -> CommandVerdict | None:
        """The built-in interception: reads are served by the file tools or
        ``web_fetch``, writes and heredoc input are denied with the
        replacement named -- a chain judged segment by segment, in the
        directory the command would run in."""
        return _command_policy(command, cwd)

    @hookimpl
    def tool_guidance(self, tools: Collection[str]) -> tuple[str, ...]:
        """How the built-in tools present in ``tools`` are meant to be used.

        One line per owned tool, so an excluded tool's line is dropped while
        the lines for the remaining tools stay.
        """
        return tuple(line for name, line in _TOOL_GUIDANCE.items() if name in tools)

    @hookimpl
    def tools(self, session: Session) -> Iterable[Tool]:
        root = working_root(session.cwd, self._assembly_root)
        key = (root.as_posix(), session.id)
        cached = self._tools_by_session.get(key)
        if cached is not None:
            return cached
        read = ReadFile(root=root, session=session)
        glob = Glob(root=root)
        fetch = WebFetchTool()
        built: tuple[Tool, ...] = (
            read,
            ReadDocument(root=root),
            WriteFile(notify=self._after_write, root=root),
            EditFile(notify=self._after_write, root=root),
            RunCommand(
                self._timeout_cap,
                policy=self._policy,
                servants={"read_file": read, "glob": glob, "web_fetch": fetch},
                root=root,
                tasks=self._tasks,
                session=session.id,
            ),
            Task(tasks=self._tasks),
            glob,
            Grep(root=root),
            # The tldr page fetch is the same ``web_fetch`` the command
            # policy serves a plain ``curl`` through: one fetch object per
            # assembly, and the fetching stays that tool's.
            ShellHelp(
                shell_executable(),
                shell_name(),
                self._shell_help_pages,
                fetch=fetch.run,
            ),
        )
        self._tools_by_session[key] = built
        return built

    @hookimpl
    def background_jobs(self) -> int:
        """How many background commands still run; the loop reads this to tell
        a turn waiting on a job from a turn making no progress."""
        return len(self._tasks.live())

    async def teardown(self) -> None:
        """Kill every process group a command left running.

        A command that returned while its background children kept going
        stays registered; session end must not leave them behind. Background
        tasks are killed by group, their waiters joined, and their log
        directory removed.
        """
        with _live_groups_lock:
            groups = list(_live_groups)
            _live_groups.clear()
        for pgid in groups:
            await _kill_group_async(pgid)
        await self._tasks.teardown()
