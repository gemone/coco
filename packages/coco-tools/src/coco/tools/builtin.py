"""The built-in toolset: what a coding agent needs on the working tree.

Third parties contribute their own tools through the same extension point;
this module is the bundled set -- one flat module, no framework. Tools raise
on failure (the loop turns the exception into the result text) and clip
huge-but-valid output instead of refusing it.
"""

import contextlib
import os
import re
import signal
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from subprocess import PIPE
from typing import Any

import anyio

from coco.api.hooks import hookimpl
from coco.api.tools import Tool, ToolPlugin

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
#: ``run_command`` dies after this many seconds and returns the timeout note.
_COMMAND_TIMEOUT = 60.0
#: How long ``run_command`` waits for its drains after the shell exits; a
#: background child holding the pipe must not hold the result.
_DRAIN_GRACE = 0.2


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
        path = Path.cwd() / arguments["path"]

        def read() -> str:
            return path.read_text(encoding="utf-8", errors="replace")

        text = await anyio.to_thread.run_sync(read)
        lines = text.splitlines()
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
        return out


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
        path = Path.cwd() / arguments["path"]
        content = arguments["content"]

        def write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

        await anyio.to_thread.run_sync(write)
        return f"wrote {path} ({len(content.encode('utf-8'))} bytes)"


class EditFile:
    """``edit_file``: one exact occurrence replaced, uniqueness required."""

    def __init__(self) -> None:
        self.name = "edit_file"
        self.description = "Replace one exact occurrence of old_string in a file."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        path = Path.cwd() / arguments["path"]
        old = arguments["old_string"]
        new = arguments["new_string"]

        def read() -> str:
            return path.read_text(encoding="utf-8", errors="replace")

        text = await anyio.to_thread.run_sync(read)
        count = text.count(old)
        if count == 0:
            raise ValueError(f"old_string not found in {path}")
        if count > 1:
            raise ValueError(
                f"old_string matches {count} times in {path}; edit needs a unique match"
            )

        def write() -> None:
            path.write_text(text.replace(old, new), encoding="utf-8")

        await anyio.to_thread.run_sync(write)
        return f"edited {path}"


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


class RunCommand:
    """``run_command``: one bash command; a non-zero exit is data, not failure."""

    def __init__(self) -> None:
        self.name = "run_command"
        self.description = "Run a shell command with bash and return its exit code and output."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        command = ["bash", "-c", arguments["command"]]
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

        try:
            with anyio.fail_after(_COMMAND_TIMEOUT):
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
            _kill_tree(proc)
            _forget_group(proc.pid)
            return f"(timed out after {int(_COMMAND_TIMEOUT)}s)"
        finally:
            with contextlib.suppress(Exception):
                await proc.aclose()
        out_text = bytes(out).decode("utf-8", errors="replace")
        err_text = bytes(err).decode("utf-8", errors="replace")
        sections = [f"exit {proc.returncode}"]
        if out_text:
            sections += ["stdout:", _head(out_text)]
        if err_text:
            sections += ["stderr:", _head(err_text)]
        background = _background_note(proc.pid)
        if background:
            sections.append(background)
        return "\n".join(sections)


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
    """Provides the built-in toolset through the tools extension point."""

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        return (ReadFile(), WriteFile(), EditFile(), RunCommand(), Glob(), Grep())

    async def teardown(self) -> None:
        """Kill every process group a command left running.

        A command that returned while its background children kept going
        stays registered; session end must not leave them behind.
        """
        with _live_groups_lock:
            groups = list(_live_groups)
            _live_groups.clear()
        for pgid in groups:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pgid, signal.SIGKILL)
