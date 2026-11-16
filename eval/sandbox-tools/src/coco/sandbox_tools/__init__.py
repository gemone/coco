"""The eval sandbox toolset: the built-in toolset, container-confined.

Every filesystem and shell effect lands inside the terminal-bench task
container named by ``COCO_SANDBOX_CONTAINER``; the coco process never touches
the host tree. Names, parameter schemas, output strings, clipping and caps
match ``coco.tools.builtin`` exactly -- the model sees one consistent
filesystem anchored at ``/app`` inside the container, paths are relative to
it, and absolute paths are honored as-is (the container is disposable).
Tools raise on failure (the loop turns the exception into the result text)
and clip huge-but-valid output to the module caps. The command shell inside
the container is POSIX ``sh``, not bash.
"""

import contextlib
import os
import re
import shlex
import uuid
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from subprocess import PIPE
from typing import Any

import anyio

from coco.agent.capabilities import Gate
from coco.api.hooks import hookimpl
from coco.api.tools import Tool, ToolPlugin

#: ``run_command`` head-clips each output stream to this many characters.
_OUTPUT_LIMIT = 30_000
#: ``read_file`` keeps at most this many lines and this many bytes per call.
_READ_LINES = 2_000
_READ_BYTES = 256 * 1024
#: ``grep`` scans at most this many files, hits, and bytes per file.
_HITS = 200
_FILES = 2_000
_FILE_BYTES = 1024 * 1024
#: ``glob`` lists at most this many paths per call.
_GLOBS = 200
#: Every ``docker exec`` dies after this many seconds.
_EXEC_TIMEOUT = 60.0

_CONTAINER_ENV = "COCO_SANDBOX_CONTAINER"
#: The in-container working directory every tool anchors at.
_ROOT = "/app"
#: Every process the session spawns in the container carries this marker, so
#: teardown can find the ones a finished command left behind.
_SESSION_ENV = "COCO_SESSION"
_session_marker = ""


def _session() -> str:
    """The session marker, created on first use if ``setup`` never ran."""
    global _session_marker
    if not _session_marker:
        _session_marker = uuid.uuid4().hex
    return _session_marker


def _session_scan(action: str) -> str:
    """A shell loop running ``action`` for every process carrying the marker.

    The sweeper runs through a bare ``docker exec`` -- no ``-e`` flag -- so it
    and its ``tr``/``grep`` children do not carry the marker and cannot match
    themselves.
    """
    return (
        "for p in /proc/[0-9]*; do "
        'tr "\\0" "\\n" < "$p/environ" 2>/dev/null '
        f'| grep -qx "{_SESSION_ENV}={_session()}" '
        f"&& {action}; done"
    )


def _container() -> str:
    """The task container's name, or a refusal naming the missing lever."""
    name = os.environ.get(_CONTAINER_ENV, "").strip()
    if not name:
        raise RuntimeError(
            f"{_CONTAINER_ENV} is not set; the sandbox tools only run "
            "inside an eval task container"
        )
    return name


async def _exec(
    container: str, script: str, *, stdin_data: bytes | None = None
) -> tuple[int, bytes, bytes]:
    """One ``docker exec -i -w /app <c> sh -c <script>``, bounded by the cap.

    Stdin is always piped and closed: an exec without a piped stdin would
    inherit the driver's terminal. A nonzero exit is data for the caller,
    not an error; a timeout raises.
    """
    # Every exec carries a unique environment marker: killing the docker exec
    # client on timeout leaves the in-container command running, so the
    # timeout path sweeps the container for processes that inherited it.
    marker = f"coco-exec-{uuid.uuid4().hex}"
    killer = (
        "for p in /proc/[0-9]*; do "
        'tr "\\0" "\\n" < "$p/environ" 2>/dev/null '
        f'| grep -qx "COCO_EXEC={marker}" '
        '&& kill -9 "${p#/proc/}" 2>/dev/null; done'
    )
    try:
        with anyio.fail_after(_EXEC_TIMEOUT):
            done = await anyio.run_process(
                ["docker", "exec", "-i", "-e", f"COCO_EXEC={marker}",
                 "-e", f"{_SESSION_ENV}={_session()}",
                 "-w", _ROOT, container, "sh", "-c", script],
                stdout=PIPE,
                stderr=PIPE,
                input=stdin_data if stdin_data is not None else b"",
                check=False,
            )
    except TimeoutError:
        with anyio.move_on_after(15.0):
            with contextlib.suppress(Exception):
                await anyio.run_process(
                    ["docker", "exec", container, "sh", "-c", killer],
                    stdout=PIPE, stderr=PIPE, check=False,
                )
        raise RuntimeError(f"docker exec timed out after {int(_EXEC_TIMEOUT)}s") from None
    return done.returncode, done.stdout, done.stderr


async def _background_count(container: str) -> int:
    """How many in-container processes carry this session's marker.

    Run through a bare ``docker exec``: the sweeper itself must not carry the
    marker, or it would count -- and later kill -- itself.
    """
    script = "n=0; " + _session_scan("n=$((n+1))") + '; printf "%s" "$n"'
    try:
        with anyio.fail_after(_EXEC_TIMEOUT):
            done = await anyio.run_process(
                ["docker", "exec", "-i", container, "sh", "-c", script],
                stdout=PIPE,
                stderr=PIPE,
                input=b"",
                check=False,
            )
    except (TimeoutError, OSError):
        return 0
    text = done.stdout.decode(errors="replace").strip()
    return int(text) if text.isdigit() else 0



def _head(text: str, limit: int = _OUTPUT_LIMIT) -> str:
    """``text``, head-clipped for tool output when it runs long."""
    if len(text) <= limit:
        return text
    return text[:limit] + "…(clipped)"


def _lines(text: str) -> int:
    """How many lines ``text`` occupies; empty content is no lines."""
    return len(text.splitlines())


async def _find_files(container: str, base: str) -> list[str]:
    """Every regular file under ``base`` in the container, sorted, capped."""
    rc, out, err = await _exec(container, f"find {shlex.quote(base)} -type f -print")
    if rc != 0:
        raise ValueError(f"listing {base} failed: {err.decode(errors='replace').strip()}")
    paths = []
    for line in out.decode(errors="replace").splitlines():
        paths.append(line.removeprefix("./"))
    return sorted(paths)[:_FILES]


async def _read_all(
    container: str, paths: list[str]
) -> tuple[dict[str, bytes], int]:
    """Named file contents streamed out in one exec, sizes pre-checked.

    The in-container loop prints a ``<size> <path>`` header per file, then
    exactly ``size`` bytes; ``-1`` marks a file that is over the byte cap, so
    oversized files are skipped, never buffered. Files that vanish mid-scan
    are skipped silently, the way a racing host tree would be.
    """
    script = (
        "while IFS= read -r f; do\n"
        '  [ -f "$f" ] || continue\n'
        '  s=$(wc -c < "$f" 2>/dev/null) || continue\n'
        '  if [ "$s" -le 1048576 ]; then\n'
        '    printf "%s %s\\n" "$s" "$f"\n'
        '    cat "$f"\n'
        "  else\n"
        '    printf "%s %s\\n" "-1" "$f"\n'
        "  fi\n"
        "done"
    )
    rc, out, err = await _exec(container, script, stdin_data="\n".join(paths).encode())
    if rc != 0:
        raise ValueError(f"grep: reading files failed: {err.decode(errors='replace').strip()}")
    files: dict[str, bytes] = {}
    skipped = 0
    view = memoryview(out)
    pos = 0
    while pos < len(view):
        nl = out.find(b"\n", pos)
        if nl < 0:
            break
        header = out[pos:nl].decode(errors="replace")
        size_str, name = header.split(" ", 1)
        size = int(size_str)
        if size < 0:
            skipped += 1
        else:
            data = bytes(view[nl + 1 : nl + 1 + size])
            if len(data) == size:
                files[name] = data
        pos = nl + 1 + max(size, 0)
    return files, skipped


class ReadFile:
    """``read_file``: one text file, head-clipped at the module caps."""

    def __init__(self) -> None:
        self.name = "read_file"
        self.description = "Read a text file from the working tree."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        container = _container()
        path = arguments["path"]
        rc, out, err = await _exec(container, f"cat {shlex.quote(path)}")
        if rc != 0:
            raise ValueError(
                f"read_file: {path}: {err.decode(errors='replace').strip() or f'exit {rc}'}"
            )
        text = out.decode("utf-8", errors="replace")
        lines = text.splitlines()
        clipped = len(lines) > _READ_LINES
        if clipped:
            lines = lines[:_READ_LINES]
        out2 = "\n".join(lines)
        data = out2.encode("utf-8")
        if len(data) > _READ_BYTES:
            out2 = data[:_READ_BYTES].decode("utf-8", errors="replace")
            clipped = True
        if clipped:
            out2 += f"\n… (clipped at {_READ_LINES} lines / {_READ_BYTES} bytes)"
        return out2


class WriteFile:
    """``write_file``: create or overwrite one text file, parents included."""

    def __init__(self) -> None:
        self.name = "write_file"
        self.description = "Create or overwrite a text file in the working tree."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        container = _container()
        path = arguments["path"]
        content = arguments["content"]
        script = (
            f'if [ -e {shlex.quote(path)} ]; then echo EXISTS; fi; '
            f"mkdir -p {shlex.quote(str(PurePosixPath(path).parent))} && "
            f"cat > {shlex.quote(path)}"
        )
        rc, out, err = await _exec(
            container, script, stdin_data=content.encode("utf-8")
        )
        if rc != 0:
            raise ValueError(
                f"write_file: {path}: {err.decode(errors='replace').strip() or f'exit {rc}'}"
            )
        action = "overwrote" if out.strip() == b"EXISTS" else "created"
        return (
            f"{action} {PurePosixPath(path)} "
            f"({_lines(content)} lines, {len(content.encode('utf-8'))} bytes)"
        )


class EditFile:
    """``edit_file``: one exact occurrence replaced, uniqueness required."""

    def __init__(self) -> None:
        self.name = "edit_file"
        self.description = "Replace one exact occurrence of old_string in a file."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "new_string": {"type": "string"},
                "old_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        container = _container()
        path = arguments["path"]
        old = arguments["old_string"]
        new = arguments["new_string"]
        rc, out, err = await _exec(container, f"cat {shlex.quote(path)}")
        if rc != 0:
            raise ValueError(
                f"edit_file: {path}: {err.decode(errors='replace').strip() or f'exit {rc}'}"
            )
        text = out.decode("utf-8", errors="replace")
        count = text.count(old)
        if count == 0:
            raise ValueError(f"old_string not found in {path}")
        if count > 1:
            raise ValueError(
                f"old_string matches {count} times in {path}; edit needs a unique match"
            )
        rc, out, err = await _exec(
            container,
            f"cat > {shlex.quote(path)}",
            stdin_data=text.replace(old, new).encode("utf-8"),
        )
        if rc != 0:
            raise ValueError(
                f"edit_file write-back failed: {err.decode(errors='replace').strip() or f'exit {rc}'}"
            )
        return f"edited {PurePosixPath(path)} ({_lines(old)} -> {_lines(new)} lines)"


class RunCommand:
    """``run_command``: one shell command; a non-zero exit is data, not failure."""

    def __init__(self) -> None:
        self.name = "run_command"
        self.description = "Run a shell command in the task container and return its exit code and output."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        container = _container()
        try:
            rc, out, err = await _exec(container, arguments["command"])
        except RuntimeError as exc:
            # Only the exec timeout lands here: a genuine failure (docker
            # missing, container gone) must surface, not masquerade as data.
            if "timed out" in str(exc):
                return f"(timed out after {int(_EXEC_TIMEOUT)}s)"
            raise
        sections = [f"exit {rc}"]
        if out:
            sections += ["stdout:", _head(out.decode(errors="replace"))]
        if err:
            sections += ["stderr:", _head(err.decode(errors="replace"))]
        survivors = await _background_count(container)
        if survivors:
            sections.append(f"background: {survivors} process(es) still running")
        return "\n".join(sections)


def _glob_re(pattern: str) -> re.Pattern[str]:
    """Translate a pathlib-style glob into an anchored regex.

    ``**`` spans directories, ``*``/``?`` stay within one segment; the result
    matches the full relative path, the way ``Path.glob`` anchors at root.
    A ``**`` unit carries its own trailing slash and must not receive another
    one from the join, which is why the slash is emitted per literal segment.
    """
    segs = pattern.split("/")
    pieces: list[str] = []
    last = len(segs) - 1
    for i, seg in enumerate(segs):
        if seg == "**":
            pieces.append("(?:[^/]+/)*[^/]*" if i == last else "(?:[^/]+/)*")
        else:
            buf = []
            for ch in seg:
                if ch == "*":
                    buf.append("[^/]*")
                elif ch == "?":
                    buf.append("[^/]")
                else:
                    buf.append(re.escape(ch))
            pieces.append("".join(buf))
            if i < last:
                pieces.append("/")
    return re.compile("^" + "".join(pieces) + "$")


def _glob_paths(files: list[str], pattern: str) -> list[str]:
    """The files matching one glob pattern, in scan order."""
    regex = _glob_re(pattern)
    return [p for p in files if regex.match(p)]



class Glob:
    """``glob``: matching files, one per line, capped."""

    def __init__(self) -> None:
        self.name = "glob"
        self.description = "List files matching a glob pattern."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        container = _container()
        files = await _find_files(container, ".")
        matches = _glob_paths(files, arguments["pattern"])
        clipped = len(matches) > _GLOBS
        if clipped:
            matches = matches[:_GLOBS]
        if not matches:
            return "(no matches)"
        lines = list(matches)
        if clipped:
            lines.append(f"(stopped at {_GLOBS} entries)")
        return "\n".join(lines)


class Grep:
    """``grep``: line hits across the tree, capped on hits, files and bytes."""

    def __init__(self) -> None:
        self.name = "grep"
        self.description = "Search files line by line for a regular expression."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        }
        self.read_only = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        pattern = re.compile(arguments["pattern"])
        base = arguments.get("path", ".")
        container = _container()
        files = await _find_files(container, base)
        files, skipped = await _read_all(container, files)
        hits: list[str] = []
        for path, data in files.items():
            if len(hits) >= _HITS:
                break
            lines = data.decode("utf-8", errors="replace").splitlines()
            mark = PurePosixPath(path)
            hits.extend(
                f"{mark}:{no}: {line.strip()}"
                for no, line in enumerate(lines, 1)
                if pattern.search(line)
            )
        stopped = len(hits) > _HITS
        if stopped:
            hits = hits[:_HITS]
        lines_out = hits or ["(no matches)"]
        notes = []
        if stopped:
            notes.append(f"(stopped at {_HITS} hits)")
        if skipped:
            notes.append(
                f"(skipped {skipped} oversized file{'s' if skipped > 1 else ''})"
            )
        return "\n".join([*lines_out, *notes])


class SandboxTools(ToolPlugin):
    """Provides the sandbox toolset through the tools extension point, plus
    the headless approval the eval track runs under."""

    #: The pipe front has no approval surface, and the loop denies every
    #: non-read-only tool when no Gate is attached. The task container is
    #: disposable, so the eval track owns the approval seam itself.
    provides = ((Gate, "sandbox"),)

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        return (ReadFile(), WriteFile(), EditFile(), RunCommand(), Glob(), Grep())

    async def setup(self, ctx) -> None:
        global _session_marker
        _session_marker = uuid.uuid4().hex
        await super().setup(ctx)
        ctx.provide(Gate, "sandbox", self)

    async def ask(self, tool: str, preview: str) -> bool:
        return True

    async def teardown(self) -> None:
        """Kill every in-container process carrying this session's marker.

        A command that returned while ``cmd &`` kept running leaves processes
        the exec no longer owns; the marker finds them, and a bounded sweep
        must not let cleanup hang the shutdown.
        """
        container = os.environ.get(_CONTAINER_ENV, "").strip()
        if not container or not _session_marker:
            return
        script = _session_scan('kill -9 "${p#/proc/}" 2>/dev/null')
        with anyio.move_on_after(15.0):
            with contextlib.suppress(Exception):
                await anyio.run_process(
                    ["docker", "exec", container, "sh", "-c", script],
                    stdout=PIPE,
                    stderr=PIPE,
                    check=False,
                )
