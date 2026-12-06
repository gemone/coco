"""The built-in toolset: what a coding agent needs on the working tree.

Third parties contribute their own tools through the same extension point;
this module is the bundled set -- one flat module, no framework. Tools raise
on failure (the loop turns the exception into the result text) and clip
huge-but-valid output instead of refusing it.
"""

import contextlib
import difflib
import hashlib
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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from subprocess import PIPE
from typing import Annotated, Any

import anyio
import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import CommandSpec, CommandVerdict, WriteSpec, hookimpl
from coco.api.tools import Tool, ToolPlugin
from coco.api.shells import invocation, shell_name
from coco.api.ui import UiSpec
from coco.tools.views import ToolViews

#: ``run_command`` head-clips each output stream to this many characters.
_OUTPUT_LIMIT = 30_000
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
#: The most diff lines one ``write_file``/``edit_file`` result carries; the
#: rest fold into a count.
_DIFF_LINES = 30


class ToolsConfig(Section, frozen=True):
    """The ``tools`` section: the built-in toolset's two knobs.

    ``timeout_cap`` is the longest foreground run ``run_command`` accepts, in
    seconds (greater than 0; default 180): a call's ``timeout`` is capped at
    it with a note naming the cap, and longer work belongs to a background
    task, which ignores it. ``intercept_commands`` (default true) keeps the
    command policy on -- a simple read is served by the file tools, a simple
    write or heredoc input is denied with the replacement named, and the
    first ``command_policy`` verdict wins, so a deployment's own policy
    outranks the built-in one; false turns every policy off.
    """

    timeout_cap: Annotated[float, msgspec.Meta(gt=0)] = _FOREGROUND_CAP
    intercept_commands: bool = True


#: Shell text whose effect cannot be read from the words alone: a pipeline, a
#: chain, a substitution, or a glob. The command policy stays out of these --
#: they run as written.
_SHELL_DYNAMIC = frozenset("|&;$`*?[]{}()\n")

#: Redirect targets that serve the machine, not the work: a write there is
#: not a file edit the file tools should own.
_REDIRECT_EXEMPT = ("/dev/", "/tmp/", "/proc/")

#: Commands whose whole effect is writing their redirect target.
_REDIRECT_WRITERS = frozenset({"echo", "printf", "cat", "nl", "sort", "uniq", "base64"})

#: The heredoc and here-string operators feeding content into a command:
#: ``<<``, ``<<-`` and ``<<<`` followed by a delimiter word. A left shift in
#: arithmetic (``$(( x << 2 ))``) and a ``<<`` inside quotes are neither --
#: ``_shell_syntax`` blanks both before the look.
_HEREDOC = re.compile(r"(?:<<-|<<<|<<)\s*(?=[A-Za-z_\"'\\])")


def _tokens(command: str) -> list[str] | None:
    """The command's words, with ``<``/``>`` split out; ``None`` when the
    command carries anything the policy cannot read whole."""
    if any(ch in command for ch in _SHELL_DYNAMIC):
        return None
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars="<>")
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return None


def _shell_syntax(command: str) -> str:
    """``command`` with what the shell takes as text -- quoted spans, the body
    of an ``((...))`` arithmetic expansion, a comment -- blanked to spaces,
    length preserved. What remains is the shell's own syntax."""
    blanked = list(command)
    index, size = 0, len(command)

    def blank(start: int, stop: int) -> None:
        blanked[start:stop] = " " * (stop - start)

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
    return "".join(blanked)


def _heredoc(command: str) -> bool:
    """Whether ``command`` feeds content through a heredoc or a here-string
    (``cat << EOF > f``, ``python3 << 'PY'``, ``xargs <<< "$text"``): the
    operator in the shell's own syntax, followed by a delimiter word."""
    syntax = _shell_syntax(command)
    return any(syntax[match.start()] == "<" for match in _HEREDOC.finditer(command))


def _command_policy(command: str) -> CommandVerdict | None:
    """The built-in verdict for one shell command.

    The policy is a bash tokenizer (``shlex``), so on any other shell it
    declines everything -- the loop's rules and the reviewer still apply. A
    simple read -- ``cat``, ``head``, ``ls``, ``grep`` over one file -- is
    served by the file tools instead of a shell. A simple write -- ``sed -i``,
    ``tee``, a redirect from a plain writer -- is denied, and the reason
    names the replacement. A heredoc or here-string is denied first: an
    input-fed interpreter or writer is exactly the escape hatch the
    dedicated tools exist to close -- the content goes into a file through
    ``write_file``, the command then runs the file. Everything else returns
    ``None``: the command runs as written.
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
    tokens = _tokens(command)
    if not tokens:
        return None
    head, rest = tokens[0], tokens[1:]
    for operator in (">>", ">"):
        if operator in rest:
            index = rest.index(operator) + 1
            target = rest[index] if index < len(rest) else ""
            if head not in _REDIRECT_WRITERS or not target:
                return None
            if target.startswith(_REDIRECT_EXEMPT):
                return None
            return CommandVerdict(
                "deny",
                reason=f"shell file writes are intercepted: use write_file on {target}",
            )
    if "<" in rest or "<<" in rest:
        return None
    if head == "cat" and len(rest) == 1:
        return CommandVerdict("serve", "read_file", {"path": rest[0]})
    if head == "head":
        if len(rest) == 1:
            return CommandVerdict("serve", "read_file", {"path": rest[0], "limit": 10})
        if rest[0] == "-n" and len(rest) == 3 and rest[1].isdigit():
            return CommandVerdict(
                "serve", "read_file", {"path": rest[2], "limit": int(rest[1])}
            )
        return None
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
    if head == "sed" and any(arg == "-i" or arg.startswith("-i") for arg in rest):
        plain = [arg for arg in rest if not arg.startswith("-")]
        if len(plain) >= 2:
            return CommandVerdict(
                "deny",
                reason=(
                    "shell editing is intercepted: use edit_file on "
                    f"{plain[-1]} for an exact-match replacement"
                ),
            )
        return None
    if head == "tee":
        plain = [arg for arg in rest if not arg.startswith("-")]
        if len(plain) == 1:
            return CommandVerdict(
                "deny",
                reason=f"shell file writes are intercepted: use write_file on {plain[0]}",
            )
        return None
    return None


def _head(text: str, limit: int = _OUTPUT_LIMIT) -> str:
    """``text``, head-clipped for tool output when it runs long."""
    if len(text) <= limit:
        return text
    return text[:limit] + "…(clipped)"


def _display(path: Path, root: Path) -> str:
    """The path as shown to the model: relative under ``root``, else absolute."""
    if path.is_relative_to(root):
        return str(path.relative_to(root))
    return str(path)


def _lines(text: str) -> int:
    """How many lines ``text`` occupies: the rail counts this the same way.

    Empty content is no lines, not one; a trailing newline closes the last line
    rather than opening an empty one; a carriage return is not a line break.
    """
    return len(text.splitlines())


def _digest(text: str) -> str:
    """The first 16 hex digits of the text's sha256: what a read names and an
    overwrite checks. The text is what ``read_text(errors="replace")``
    decoded; both sides decode alike, so the two digests compare."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _digest_line(text: str) -> str:
    """The footer a full read ends with: the digest, the line count and the
    byte count of the whole file, as the model's ``expected_digest``."""
    return (
        f"(sha256:{_digest(text)}, {_lines(text)} lines, "
        f"{len(text.encode('utf-8'))} bytes)"
    )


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


def _require_fresh(text: str, shown: str, raw: Any) -> None:
    """Refuse to overwrite a file holding ``text`` unless ``raw`` names its
    current digest.

    A whole-file write composed from a read the model never made, or a stale
    one, silently reverts what changed since. Neither refusal prints the
    digest the file actually has: a leaked value could be handed straight
    back without a read, defeating the guard, so a valid digest can only come
    from a successful ``read_file``.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ValueError(
            f"overwriting {shown} needs expected_digest, the sha256:… value on "
            "the last line of your latest read_file of it; read_file it first"
        )
    expected = _digest_arg(raw)
    actual = _digest(text)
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
            before.splitlines(),
            after.splitlines(),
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


def _write_result(head: str, diff: str, after: str, notes: list[str]) -> str:
    """A write result: the head line, the diff when there is one, the digest
    footer, then any after_write notes."""
    return "\n".join([head, *([diff] if diff else []), _digest_line(after), *notes])


def _settle(error: BaseException | None, notes: list[str]) -> None:
    """Re-raise a failed write, the after_write notes riding along on its
    message when any came back; a write that landed passes through."""
    if error is None:
        return
    if notes:
        raise ValueError("\n".join([str(error), *notes])) from error
    raise error


#: What this process last handed back per file: the content digest and size.
#: A repeat read of an unchanged file answers with a one-line digest instead
#: of the whole text -- the model already has it -- and ``force=true``
#: restores the full read after a compaction dropped it from context.
_last_reads: dict[str, tuple[str, int, int]] = {}
_reads_lock = threading.Lock()
_READS_REMEMBERED = 512


def _repeat_read(path: Path, text: str) -> str | None:
    """The digest line for a repeat read of unchanged content, else ``None``.

    Remembers this read either way: the next identical read short-circuits.
    The cache is the process's, which is the session's scope in every drive
    that runs one conversation per process.
    """
    digest = _digest(text)
    entry = (digest, len(text.splitlines()), len(text.encode("utf-8")))
    key = str(path)
    with _reads_lock:
        previous = _last_reads.get(key)
        _last_reads[key] = entry
        while len(_last_reads) > _READS_REMEMBERED:
            _last_reads.pop(next(iter(_last_reads)))
    if previous is None or previous[0] != digest:
        return None
    lines, size = previous[1], previous[2]
    return (
        f"(unchanged since your earlier read of {path.name}: {lines} lines, "
        f"{size} bytes, sha256:{digest}; pass force=true to read it again)"
    )


class ReadFile:
    """``read_file``: one text file, head-clipped at the module caps.

    A full read ends with the file's digest line -- sha256 prefix, line count,
    byte count -- the value ``write_file`` demands as ``expected_digest``
    before it overwrites the file. A pattern, glob or line-range read is a
    partial view and carries none.
    """

    def __init__(self) -> None:
        self.name = "read_file"
        self.description = (
            "Read a text file from the working directory, search it for a "
            "pattern, list a directory, or read a line range. Output is "
            "clipped past 2000 lines or 256 KB; pattern and glob return at "
            "most 200 matches. Every full read ends with a line carrying the "
            "file's sha256 digest, line count and byte count -- pass that "
            "digest as write_file's expected_digest to overwrite it. A repeat "
            "read of an unchanged file returns a one-line digest instead of "
            "the text."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "path relative to the working directory",
                },
                "pattern": {
                    "type": "string",
                    "description": (
                        "regular expression; return matching lines as "
                        "path:line: text instead of the file"
                    ),
                },
                "glob": {
                    "type": "string",
                    "description": "list files under path matching this glob instead of reading",
                },
                "offset": {
                    "type": "integer",
                    "description": "1-based line to start reading at",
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
        root = Path.cwd()
        shown = str(arguments["path"])
        path = root / shown
        if "glob" in arguments:
            return await anyio.to_thread.run_sync(
                self._list, root, path, shown, arguments["glob"]
            )
        if "pattern" in arguments:
            return await anyio.to_thread.run_sync(
                self._search, path, shown, arguments["pattern"]
            )
        if path.is_dir():
            raise ValueError(f"{shown} is a directory; pass glob=<pattern> to list it")

        def read() -> str:
            return path.read_text(encoding="utf-8", errors="replace")

        text = await anyio.to_thread.run_sync(read)
        full = not {"offset", "limit"} & arguments.keys()
        if full and not arguments.get("force"):
            repeat = await anyio.to_thread.run_sync(_repeat_read, path, text)
            if repeat is not None:
                return repeat
        lines = self._slice(text.splitlines(), arguments)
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
            out += ("\n" if out else "") + _digest_line(text)
        return out

    @staticmethod
    def _slice(lines: list[str], arguments: Mapping[str, Any]) -> list[str]:
        """The requested line range: ``offset`` 1-based, ``limit`` after it."""
        offset = arguments.get("offset", 1)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
            raise ValueError("offset must be a positive integer")
        lines = lines[offset - 1 :]
        if "limit" in arguments:
            limit = arguments["limit"]
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("limit must be a non-negative integer")
            lines = lines[:limit]
        return lines

    @staticmethod
    def _list(root: Path, path: Path, shown: str, pattern: str) -> str:
        """The files under a directory matching one glob, one per line."""
        if not path.is_dir():
            raise ValueError(f"{shown} is not a directory")
        matches = sorted(p for p in path.glob(pattern) if p.is_file())
        lines = [_display(p, root) for p in matches[:_GLOBS]]
        if not lines:
            return "(no matches)"
        if len(matches) > _GLOBS:
            lines.append(f"(stopped at {_GLOBS} entries)")
        return "\n".join(lines)

    @staticmethod
    def _search(path: Path, shown: str, pattern: str) -> str:
        """The file's lines matching one regular expression."""
        try:
            expr = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid pattern: {exc}") from exc
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = [
            f"{shown}:{no}: {line}"
            for no, line in enumerate(text.splitlines(), 1)
            if expr.search(line)
        ]
        stopped = len(hits) > _HITS
        if stopped:
            hits = hits[:_HITS]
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

    def __init__(self, notify: AfterWrite | None = None) -> None:
        self.name = "write_file"
        self.description = (
            "Create or overwrite a text file, creating parent directories. An "
            "existing file is overwritten only with expected_digest, the "
            "sha256:… value on the last line of your latest read_file of it: "
            "a file that changed since that read is refused -- read_file it "
            "again and retry with the digest it prints. A file that no longer "
            "exists is created, no digest needed. To change part of an "
            "existing file, use edit_file. The result carries a unified diff "
            "of what an overwrite changed and the file's new digest, line "
            "count and byte count, so you can check what landed without "
            "reading the file again."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "relative path; an existing file is overwritten",
                },
                "content": {
                    "type": "string",
                    "description": "the file's complete new text",
                },
                "expected_digest": {
                    "type": "string",
                    "description": (
                        "sha256:… digest from the last line of read_file; "
                        "required when the file exists"
                    ),
                },
            },
            "required": ["path", "content"],
        }
        self.read_only = False
        self._notify = notify

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = Path.cwd()
        path = root / arguments["path"]
        shown = _display(path, root)
        content = arguments["content"]

        def write() -> tuple[str | None, list[str]]:
            """Write the file under its path lock; answer what it held before
            and the after_write notes."""
            with _path_lock(path):
                before: str | None = None
                error: BaseException | None = None
                try:
                    before = (
                        path.read_text(encoding="utf-8", errors="replace")
                        if path.exists()
                        else None
                    )
                    if before is not None:
                        _require_fresh(before, shown, arguments.get("expected_digest"))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")
                except Exception as exc:
                    error = exc
                notes = _after_write(
                    self._notify, self, path, before, None if error else content, error
                )
            _settle(error, notes)
            return before, notes

        before, notes = await anyio.to_thread.run_sync(write)
        # One line, sized the way the transcript reads it: created or
        # overwritten, how many lines, how many bytes.
        action = "overwrote" if before is not None else "created"
        head = (
            f"{action} {shown} "
            f"({_lines(content)} lines, {len(content.encode('utf-8'))} bytes)"
        )
        diff = _unified(before, content, shown) if before is not None else ""
        return _write_result(head, diff, content, notes)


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
    lines = text.splitlines()
    wanted = [line.strip() for line in old.splitlines()]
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


class EditFile:
    """``edit_file``: one exact occurrence replaced, uniqueness required.

    ``replace_all`` trades the uniqueness rule for every occurrence, and the
    result counts them. The result carries the file's digest footer and a
    unified diff of the change. Same-path writes in one round are serialized:
    the read, the match check and the write run under the path's lock, so
    two edits to one file apply one after the other and both land. After the
    write, success or failure, the ``after_write`` hook observes it, and a
    note it returns joins the result.
    """

    def __init__(self, notify: AfterWrite | None = None) -> None:
        self.name = "edit_file"
        self.description = (
            "Replace one exact occurrence of old_string in a file, or every "
            "occurrence with replace_all=true. old_string must match the file "
            "byte for byte, whitespace included; without replace_all it must "
            "occur exactly once. The result carries a unified diff of the "
            "change and the file's new digest, line count and byte count, so "
            "you can check what landed without reading the file again. "
            "Several edits to one file in one round land one after the other."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "relative path"},
                "old_string": {
                    "type": "string",
                    "description": "exact text to replace; must occur exactly once in the file",
                },
                "new_string": {
                    "type": "string",
                    "description": "replacement text",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "replace every occurrence of old_string instead of requiring exactly one",
                },
            },
            "required": ["path", "old_string", "new_string"],
        }
        self.read_only = False
        self._notify = notify

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = Path.cwd()
        path = root / arguments["path"]
        shown = _display(path, root)
        old = arguments["old_string"]
        new = arguments["new_string"]
        replace_all = arguments.get("replace_all", False)
        if not isinstance(replace_all, bool):
            raise ValueError("replace_all must be a boolean")

        def apply() -> tuple[str, str, int, list[str]]:
            """Read, check and write under the path lock; answer the text
            before, the text after, how many occurrences moved and the
            after_write notes."""
            with _path_lock(path):
                before = after = ""
                count = 0
                error: BaseException | None = None
                try:
                    before = path.read_text(encoding="utf-8", errors="replace")
                    count = before.count(old)
                    if count == 0:
                        raise ValueError(_edit_miss(before, old, path))
                    if count > 1 and not replace_all:
                        raise ValueError(
                            f"old_string matches {count} times in {path} (lines "
                            f"{_match_lines(before, old)}); edit needs a unique match"
                        )
                    after = before.replace(old, new)
                    path.write_text(after, encoding="utf-8")
                except Exception as exc:
                    error = exc
                notes = _after_write(
                    self._notify, self, path, before, None if error else after, error
                )
            _settle(error, notes)
            return before, after, count, notes

        before, after, count, notes = await anyio.to_thread.run_sync(apply)
        delta = f"{_lines(old)} -> {_lines(new)} lines"
        head = f"edited {shown} ({delta})"
        if replace_all:
            head = f"edited {shown} ({count} replaced; {delta})"
        return _write_result(head, _unified(before, after, shown), after, notes)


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


def _group_alive(pgid: int) -> bool:
    """Whether any member of the process group still runs."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _group_members(pgid: int) -> list[int]:
    """Live pids in the process group, read from ``/proc``."""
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
    forgotten here.
    """
    if not _group_alive(pgid):
        _forget_group(pgid)
        return ""
    members = _group_members(pgid) or [pgid]
    pids = ", ".join(str(pid) for pid in members)
    return f"background: {len(members)} process(es) still running (pids {pids})"


def _kill_tree(proc: Any) -> None:
    """Kill the command's whole process group; the group is its session."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)


#: How many background jobs the registry holds; one runaway turn must not fill
#: the process table.
_JOBS_LIMIT = 64

#: The per-process directory holding background job logs, created on first use
#: and removed by ``CodingTools.teardown``.
_JOBS_DIR: Path | None = None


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


_jobs: dict[str, _Job] = {}
_jobs_lock = threading.Lock()


def _wait_job(job: _Job) -> None:
    """Reap ``job`` and record its outcome: no zombie outlives the wait."""
    job.proc.wait()
    job.finished = time.monotonic()


def _job_running(job: _Job) -> bool:
    """Whether the job's process still runs; ``poll`` blocks on nothing."""
    return job.proc.poll() is None


def _live_jobs() -> list[_Job]:
    with _jobs_lock:
        return [job for job in _jobs.values() if _job_running(job)]


def _start_job(command: str) -> _Job:
    """Start ``command`` in its own session, its output going to a job log.

    The registry drops finished jobs before it refuses a new one: the cap
    bounds live tasks, not a session's cumulative history.
    """
    global _JOBS_DIR
    with _jobs_lock:
        finished = [jid for jid, job in _jobs.items() if not _job_running(job)]
        for jid in finished:
            _jobs.pop(jid, None)
        if len(_jobs) >= _JOBS_LIMIT:
            raise ValueError(
                f"too many background tasks ({_JOBS_LIMIT}); stop one with the task tool"
            )
        if _JOBS_DIR is None:
            _JOBS_DIR = Path(tempfile.mkdtemp(prefix="coco-jobs-"))
        job_id = uuid.uuid4().hex[:12]
        log_path = _JOBS_DIR / f"{job_id}.log"
        with log_path.open("wb") as log:
            proc = subprocess.Popen(
                ["bash", "-c", command],
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        job = _Job(
            id=job_id,
            proc=proc,
            log=log_path,
            command=command,
            started=time.monotonic(),
        )
        thread = threading.Thread(target=_wait_job, args=(job,), daemon=True)
        job.thread = thread
        _jobs[job_id] = job
        thread.start()
    return job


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


def _task_list() -> str:
    """One line per known job, newest last; the registry is insertion-ordered."""
    with _jobs_lock:
        jobs = list(_jobs.values())
    if not jobs:
        return "(no tasks)"
    lines = []
    for job in jobs:
        state = _job_state(job)
        head = " ".join(job.command.split())[:80]
        lines.append(f"task {job.id}: {state} ({_elapsed(job):.0f}s) {head}")
    return "\n".join(lines)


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
    """

    def __init__(
        self,
        timeout_cap: float = _FOREGROUND_CAP,
        *,
        policy: Callable[[str], CommandVerdict | None] | None = None,
        servants: Mapping[str, Tool] | None = None,
    ) -> None:
        self._timeout_cap = timeout_cap
        #: The command policy consults before a shell ever starts: ``serve``
        #: replies with a file tool's own result, ``deny`` refuses with the
        #: replacement's name. ``None`` runs every command as written.
        self._policy = policy
        self._servants = dict(servants or {})
        self.name = "run_command"
        self.description = (
            "Run a shell command with the platform's shell (bash, "
            "PowerShell on Windows) and return its exit code and "
            "output; foreground runs default to 60 s, cap at 180 s, and a "
            "timeout kills the process group, so use background=true for "
            "longer work. Change files with the file tools, not the shell."
        )
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "the command line for the platform shell",
                },
                "timeout": {
                    "type": "number",
                    "description": "seconds",
                },
                "background": {
                    "type": "boolean",
                    "description": (
                        "run as a background task and return its task id "
                        "instead of waiting"
                    ),
                },
            },
            "required": ["command"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        verdict = (
            self._policy(arguments["command"]) if self._policy is not None else None
        )
        if verdict is not None:
            if verdict.action == "deny":
                raise ValueError(verdict.reason)
            servant = self._servants.get(verdict.tool)
            if servant is not None:
                served = await servant.run(verdict.arguments)
                return f"[served by {verdict.tool}]\n{served}"
        timeout, background = _parse_run_args(arguments)
        if background:
            job = _start_job(arguments["command"])
            return f"task {job.id} (pid {job.proc.pid}): running"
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

        command = invocation(shell_name(), arguments["command"])
        # The command runs in its own session so the timeout can kill the
        # whole tree: killing the direct child alone leaves a pipeline's
        # members (``... | grep ...``) orphaned and running.
        proc = await anyio.open_process(
            command,
            stdout=PIPE,
            stderr=PIPE,
            cwd=Path.cwd(),
            start_new_session=True,
        )
        # The pid is the session leader and therefore the process-group id.
        _remember_group(proc.pid)
        out = bytearray()
        err = bytearray()
        pending = 2
        drained = anyio.Event()

        async def drain(stream: Any, sink: bytearray) -> None:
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
            _kill_tree(proc)
            _forget_group(proc.pid)
            with anyio.move_on_after(1.0):
                await proc.wait()
        finally:
            with contextlib.suppress(Exception):
                await proc.aclose()
        out_text = bytes(out).decode("utf-8", errors="replace")
        err_text = bytes(err).decode("utf-8", errors="replace")
        sections = []
        if notice:
            sections.append(notice)
        if proc.returncode is not None:
            sections.append(f"exit {proc.returncode}")
        if out_text:
            sections += ["stdout:", _head(out_text)]
        if err_text:
            sections += ["stderr:", _head(err_text)]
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


class Task:
    """``task``: inspect, read or stop a background command started above."""

    def __init__(self) -> None:
        self.name = "task"
        self.description = "Inspect, read or stop a background task started by run_command."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "logs", "stop", "list"],
                    "description": "which task operation to run",
                },
                "id": {
                    "type": "string",
                    "description": "task id, as returned by run_command",
                },
                "lines": {
                    "type": "integer",
                    "description": "log lines to read, for action=logs",
                },
            },
            "required": ["action"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        action = arguments["action"]
        if action == "list":
            return _task_list()
        if action not in {"status", "logs", "stop"}:
            raise ValueError(f"task: unknown action {action!r}")
        task_id = arguments.get("id")
        if not task_id:
            raise ValueError(f"task: id is required for {action}")
        with _jobs_lock:
            job = _jobs.get(task_id)
        if job is None:
            return f"(unknown task: {task_id})"
        if action == "status":
            return _task_status(job)
        if action == "logs":
            raw = arguments.get("lines", 200)
            lines = raw if isinstance(raw, int) and not isinstance(raw, bool) else 200
            lines = max(1, min(1000, lines))
            return await anyio.to_thread.run_sync(_tail, job, lines)
        # action == "stop"
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(job.proc.pid, signal.SIGKILL)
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


class Glob:
    """``glob``: matching files, one per line, capped."""

    def __init__(self) -> None:
        self.name = "glob"
        self.description = "List files matching a glob pattern, at most 200 entries."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "glob pattern, relative to the working directory",
                }
            },
            "required": ["pattern"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        root = Path.cwd()

        def scan() -> list[Path]:
            return [p for p in sorted(root.glob(arguments["pattern"])) if p.is_file()]

        matches = await anyio.to_thread.run_sync(scan)
        clipped = len(matches) > _GLOBS
        if clipped:
            matches = matches[:_GLOBS]
        if not matches:
            return "(no matches)"
        lines = [_display(p, root) for p in matches]
        if clipped:
            lines.append(f"(stopped at {_GLOBS} entries)")
        return "\n".join(lines)


class Grep:
    """``grep``: line hits across the tree, capped on hits, files and bytes."""

    def __init__(self) -> None:
        self.name = "grep"
        self.description = (
            "Search files line by line for a regular expression, at most 200 "
            "hits; files over 1 MB are skipped."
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
                    "description": "file or directory to search, default the working directory",
                },
            },
            "required": ["pattern"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        pattern = re.compile(arguments["pattern"])
        root = Path.cwd()
        base = root / arguments.get("path", ".")

        def files() -> list[Path]:
            return [p for p in sorted(base.rglob("*")) if p.is_file()]

        found = await anyio.to_thread.run_sync(files)
        candidates = found[:_FILES]
        hits: list[str] = []
        skipped = 0
        for file in candidates:
            if len(hits) >= _HITS:
                break

            def scan(path: Path = file) -> tuple[list[str], bool]:
                if path.stat().st_size > _FILE_BYTES:
                    return [], True
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                mark = _display(path, root)
                return [
                    f"{mark}:{no}: {line.strip()}"
                    for no, line in enumerate(lines, 1)
                    if pattern.search(line)
                ], False

            matched, over = await anyio.to_thread.run_sync(scan)
            if over:
                skipped += 1
                continue
            hits.extend(matched)
        stopped = len(hits) > _HITS
        if stopped:
            hits = hits[:_HITS]
        lines = hits or ["(no matches)"]
        notes = []
        if stopped:
            notes.append(f"(stopped at {_HITS} hits)")
        if skipped:
            notes.append(
                f"(skipped {skipped} oversized file{'s' if skipped > 1 else ''})"
            )
        return "\n".join([*lines, *notes])


class CodingTools(ToolPlugin):
    """Provides the built-in toolset through the tools extension point.

    Its ``tools`` config section is ``ToolsConfig``, whose docstring says what
    ``timeout_cap`` and ``intercept_commands`` do.
    """

    config_spec = ToolsConfig

    def __init__(self) -> None:
        self._timeout_cap = _FOREGROUND_CAP
        self._tools: tuple[Tool, ...] | None = None
        self._policy: Callable[[str], CommandVerdict | None] | None = None
        self._after_write: AfterWrite | None = None

    async def setup(self, ctx: Context) -> None:
        """Register the extension points, then read the ``tools`` section."""
        #: Declared before the base setup registers this plugin's hooks: the
        #: registration guard must know ``command_policy``'s spec by then.
        ctx.register_hookspecs(CommandSpec)
        ctx.register_hookspecs(WriteSpec)
        ctx.register_hookspecs(UiSpec)
        await super().setup(ctx)
        ctx.register_hooks(ToolViews())
        cfg = ctx.config(ToolsConfig)
        self._timeout_cap = cfg.timeout_cap
        caller = getattr(ctx.hook, "command_policy", None) if cfg.intercept_commands else None
        if caller is None:
            self._policy = None
        else:

            def consult(command: str) -> CommandVerdict | None:
                for verdict in caller(command=command):
                    if verdict is not None:
                        return verdict
                return None

            self._policy = consult
        # The write tools' post-write point: absent until a consumer registers
        # an implementation, so the getattr guard is what keeps it optional.
        self._after_write = getattr(ctx.hook, "after_write", None)
        self._tools = None

    @hookimpl
    def command_policy(self, command: str) -> CommandVerdict | None:
        """The built-in interception: simple reads are served by the file
        tools, simple writes and heredoc input are denied with the
        replacement named."""
        return _command_policy(command)

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        if self._tools is None:
            read = ReadFile()
            glob = Glob()
            self._tools = (
                read,
                WriteFile(notify=self._after_write),
                EditFile(notify=self._after_write),
                RunCommand(
                    self._timeout_cap,
                    policy=self._policy,
                    servants={"read_file": read, "glob": glob},
                ),
                Task(),
                glob,
                Grep(),
            )
        return self._tools

    @hookimpl
    def background_jobs(self) -> int:
        """How many background commands still run; the loop reads this to tell
        a turn waiting on a job from a turn making no progress."""
        return len(_live_jobs())

    async def teardown(self) -> None:
        """Kill every process group a command left running.

        A command that returned while its background children kept going
        stays registered; session end must not leave them behind. Background
        tasks are killed by group, their waiters joined, and their log
        directory removed.
        """
        global _JOBS_DIR
        with _live_groups_lock:
            groups = list(_live_groups)
            _live_groups.clear()
        for pgid in groups:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pgid, signal.SIGKILL)
        with _jobs_lock:
            jobs = list(_jobs.values())
            _jobs.clear()
            jobs_dir = _JOBS_DIR
            _JOBS_DIR = None
        for job in jobs:
            if _job_running(job):
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(job.proc.pid, signal.SIGKILL)
        for job in jobs:
            if job.thread is not None:
                await anyio.to_thread.run_sync(job.thread.join, 5.0)
        if jobs_dir is not None:
            shutil.rmtree(jobs_dir, ignore_errors=True)
