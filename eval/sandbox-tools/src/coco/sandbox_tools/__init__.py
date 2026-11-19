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
import subprocess
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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
#: ``run_command``'s default foreground timeout, in seconds.
_DEFAULT_TIMEOUT = _EXEC_TIMEOUT
#: The longest foreground run ``run_command`` accepts; longer work belongs to
#: a background task, where no turn waits on it.
_FOREGROUND_CAP = 180.0
#: How long the streamed exec waits for its drains after the client exits; a
#: background child holding the pipe must not hold the result.
_DRAIN_GRACE = 0.2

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


def _marker_script(env: str, value: str, action: str) -> str:
    """A shell loop running ``action`` for every process carrying ``env=value``.

    The sweeper runs through a bare ``docker exec`` -- no ``-e`` flag -- so it
    and its ``tr``/``grep`` children do not carry the marker and cannot match
    themselves.
    """
    return (
        "for p in /proc/[0-9]*; do "
        'tr "\\0" "\\n" < "$p/environ" 2>/dev/null '
        f'| grep -qx "{env}={value}" '
        f"&& {action}; done"
    )


def _session_scan(action: str) -> str:
    """A shell loop running ``action`` for every session-marked process."""
    return _marker_script(_SESSION_ENV, _session(), action)


def _container() -> str:
    """The task container's name, or a refusal naming the missing lever."""
    name = os.environ.get(_CONTAINER_ENV, "").strip()
    if not name:
        raise RuntimeError(
            f"{_CONTAINER_ENV} is not set; the sandbox tools only run "
            "inside an eval task container"
        )
    return name


def _exec_marker() -> str:
    """A unique environment marker for one exec."""
    return f"coco-exec-{uuid.uuid4().hex}"


def _marker_killer(marker: str) -> str:
    """A shell loop killing every in-container process carrying ``marker``.

    Killing the docker exec client on timeout leaves the in-container command
    running; the marker finds it.
    """
    return _marker_script("COCO_EXEC", marker, 'kill -9 "${p#/proc/}" 2>/dev/null')


async def _sweep_marker(container: str, marker: str) -> None:
    """Kill the processes one exec spawned, bounded so cleanup cannot hang."""
    with anyio.move_on_after(15.0):
        with contextlib.suppress(Exception):
            await anyio.run_process(
                ["docker", "exec", container, "sh", "-c", _marker_killer(marker)],
                stdout=PIPE,
                stderr=PIPE,
                input=b"",
                check=False,
            )


def _exec_argv(container: str, script: str, marker: str) -> list[str]:
    """The argv for one marked, session-carrying exec inside ``container``."""
    return [
        "docker", "exec", "-i", "-e", f"COCO_EXEC={marker}",
        "-e", f"{_SESSION_ENV}={_session()}",
        "-w", _ROOT, container, "sh", "-c", script,
    ]


async def _exec(
    container: str,
    script: str,
    *,
    stdin_data: bytes | None = None,
    timeout: float = _EXEC_TIMEOUT,
) -> tuple[int, bytes, bytes]:
    """One ``docker exec -i -w /app <c> sh -c <script>``, bounded by ``timeout``.

    Stdin is always piped and closed: an exec without a piped stdin would
    inherit the driver's terminal. A nonzero exit is data for the caller,
    not an error; a timeout raises, naming the effective timeout.
    """
    # Every exec carries a unique environment marker: killing the docker exec
    # client on timeout leaves the in-container command running, so the
    # timeout path sweeps the container for processes that inherited it.
    marker = _exec_marker()
    try:
        with anyio.fail_after(timeout):
            done = await anyio.run_process(
                _exec_argv(container, script, marker),
                stdout=PIPE,
                stderr=PIPE,
                input=stdin_data if stdin_data is not None else b"",
                check=False,
            )
    except TimeoutError:
        await _sweep_marker(container, marker)
        raise RuntimeError(f"docker exec timed out after {timeout:g}s") from None
    return done.returncode, done.stdout, done.stderr


async def _exec_streamed(
    container: str, script: str, timeout: float
) -> tuple[int | None, bytes, bytes, bool]:
    """One exec whose output is drained while it runs, so a timeout keeps it.

    A foreground command can outlive the timeout's kill of the docker exec
    client; the unique marker is swept inside the container after the client
    goes down. The partial stdout/stderr already drained are returned with
    the timeout flag rather than thrown away.
    """
    marker = _exec_marker()
    proc = await anyio.open_process(
        _exec_argv(container, script, marker),
        stdin=subprocess.DEVNULL,
        stdout=PIPE,
        stderr=PIPE,
    )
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
        try:
            with anyio.fail_after(timeout):
                async with anyio.create_task_group() as group:
                    group.start_soon(drain, proc.stdout, out)
                    group.start_soon(drain, proc.stderr, err)
                    await proc.wait()
                    # The client is gone; a background child may still hold
                    # the pipe's write end, so take what was written, then
                    # stop the drains instead of waiting for EOF.
                    with anyio.move_on_after(_DRAIN_GRACE):
                        await drained.wait()
                    group.cancel_scope.cancel()
        except TimeoutError:
            # Kill the client, then the in-container tree; keep the partial
            # output the drains already hold.
            timed_out = True
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with anyio.move_on_after(1.0):
                await proc.wait()
            await _sweep_marker(container, marker)
    finally:
        with contextlib.suppress(Exception):
            await proc.aclose()
    return proc.returncode, bytes(out), bytes(err), timed_out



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


#: How many background jobs the registry holds; one runaway turn must not
#: fill the container with processes.
_JOBS_LIMIT = 64
#: The in-container directory holding job logs, exit codes, and wrapper pids.
_JOBS_DIR = "/tmp/coco-jobs"
#: The environment variable marking every process a background job spawns.
_JOB_ENV = "COCO_JOB"


@dataclass
class _Job:
    """One background command: what it runs and when it started."""

    id: str
    command: str
    started: float
    finished: float | None = None
    stopped: bool = False


_jobs: dict[str, _Job] = {}
_jobs_lock = threading.Lock()


def _job_marker_script(job_id: str, action: str) -> str:
    """A shell loop running ``action`` for every process carrying ``COCO_JOB``."""
    return _marker_script(_JOB_ENV, job_id, action)


def _elapsed(job: _Job) -> float:
    """Seconds since the job started: until it finished, else until now."""
    end = job.finished if job.finished is not None else time.monotonic()
    return end - job.started


def _mark_finished(job: _Job) -> None:
    """Pin the elapsed time the first time an exit code is observed."""
    if job.finished is None:
        job.finished = time.monotonic()


async def _job_exit(container: str, job_id: str) -> int | None:
    """The job's exit code, or ``None`` while its exit file is absent."""
    rc, out, _ = await _exec(container, f"cat {_JOBS_DIR}/{job_id}.exit 2>/dev/null")
    if rc != 0:
        return None
    text = out.decode(errors="replace").strip()
    if not text.lstrip("-").isdigit():
        return None
    return int(text)


async def _job_alive(container: str, job_id: str) -> bool:
    """Whether a process carrying this job's marker still runs.

    The sweep's exit status reflects only its last loop iteration, so the
    answer is the printed pid lines, not ``rc``.
    """
    _rc, out, _ = await _exec(
        container, _job_marker_script(job_id, 'echo "${p#/proc/}"')
    )
    return bool(out.strip())


async def _read_pid(container: str, path: str) -> str:
    """The wrapper pid the detached exec recorded, or ``?`` when it cannot.

    ``docker exec -d`` discards the command's stdout, so the pid is written
    to a file inside the container and read back; the write races the read
    by a few milliseconds, hence the short retry loop.
    """
    deadline = time.monotonic() + 1.0
    while True:
        rc, out, _ = await _exec(container, f"cat {path} 2>/dev/null")
        text = out.decode(errors="replace").strip()
        if rc == 0 and text.isdigit():
            return text
        if time.monotonic() >= deadline:
            return "?"
        await anyio.sleep(0.05)


async def _start_job(container: str, command: str) -> _Job:
    """Start ``command`` detached, its output and exit code going to files."""
    with _jobs_lock:
        if len(_jobs) >= _JOBS_LIMIT:
            raise ValueError(
                f"too many background tasks ({_JOBS_LIMIT}); stop one with the task tool"
            )
    job_id = uuid.uuid4().hex[:12]
    rc, _, err = await _exec(container, f"mkdir -p {_JOBS_DIR}")
    if rc != 0:
        raise ValueError(
            f"task: could not prepare {_JOBS_DIR}: "
            f"{err.decode(errors='replace').strip() or f'exit {rc}'}"
        )
    log = f"{_JOBS_DIR}/{job_id}.log"
    exit_path = f"{_JOBS_DIR}/{job_id}.exit"
    pid_path = f"{_JOBS_DIR}/{job_id}.pid"
    # The detached exec runs the wrapper itself; backgrounding inside it would
    # die with the exec's session. The whole command group carries the log
    # redirect, and the wrapper writes its own pid and the group's exit code.
    wrapper = (
        f"echo $$ > {pid_path}; "
        f"( {command} ) > {log} 2>&1; echo $? > {exit_path}"
    )
    done = await anyio.run_process(
        ["docker", "exec", "-d",
         "-e", f"{_JOB_ENV}={job_id}",
         "-e", f"{_SESSION_ENV}={_session()}",
         container, "sh", "-c", wrapper],
        stdout=PIPE,
        stderr=PIPE,
        input=b"",
        check=False,
    )
    if done.returncode != 0:
        raise ValueError(
            "task: could not start the background command: "
            f"{done.stderr.decode(errors='replace').strip() or f'exit {done.returncode}'}"
        )
    job = _Job(id=job_id, command=command, started=time.monotonic())
    with _jobs_lock:
        _jobs[job_id] = job
    return job


async def _job_state(container: str, job: _Job) -> tuple[str, int | None]:
    """The job's state -- ``running``, ``stopped`` or ``exited <code>`` -- and
    its exit code when one was recorded."""
    code = await _job_exit(container, job.id)
    if code is not None:
        _mark_finished(job)
        return f"exited {code}", code
    if job.stopped:
        return "stopped", None
    if await _job_alive(container, job.id):
        return "running", None
    _mark_finished(job)
    return "stopped", None


async def _task_status(container: str, job: _Job) -> str:
    state, _ = await _job_state(container, job)
    if state == "running":
        # The wrapper's pid is recorded in the job directory by the detached
        # exec, so a live task can name it rather than shrug.
        pid = await _read_pid(container, f"{_JOBS_DIR}/{job.id}.pid")
        return f"task {job.id}: running (pid {pid}, {_elapsed(job):.0f}s)"
    if state == "stopped":
        # Started in this session, but its processes are gone and it wrote no
        # exit code: the wrapper itself died before it could record one.
        return f"task {job.id}: stopped after {_elapsed(job):.0f}s"
    return f"task {job.id}: {state} after {_elapsed(job):.0f}s"


async def _task_list(container: str) -> str:
    """One line per known job, newest last; the registry is insertion-ordered."""
    with _jobs_lock:
        jobs = list(_jobs.values())
    if not jobs:
        return "(no tasks)"
    lines = []
    for job in jobs:
        state, _ = await _job_state(container, job)
        head = " ".join(job.command.split())[:80]
        lines.append(f"task {job.id}: {state} ({_elapsed(job):.0f}s) {head}")
    return "\n".join(lines)


async def _task_logs(container: str, job: _Job, lines: int) -> str:
    """The last ``lines`` lines of the job's log, head-clipped for the wire.

    The tool's parameter is line-based and the built-in tool's is too, so
    ``tail -n`` is the intentional parity here; ``tail -c`` would count a
    different unit than the caller asked for.
    """
    _rc, out, _ = await _exec(
        container, f"tail -n {lines} {_JOBS_DIR}/{job.id}.log 2>/dev/null"
    )
    text = out.decode("utf-8", errors="replace")
    if not text:
        return "(no output yet)"
    return _head("\n".join(text.splitlines()))


def _stop_killer(job_id: str, pid: str) -> str:
    """The sweep that kills a job's processes but spares its wrapper.

    The wrapper writes the killed group's exit code to the job's exit file;
    killing it too would lose the code the stop reports. Its pid comes from
    the job directory, and ``?`` means it could not be read, so the sweep
    falls back to killing everything carrying the marker.
    """
    action = 'kill -9 "${p#/proc/}" 2>/dev/null'
    if pid != "?":
        action = (
            f'[ "${{p#/proc/}}" != "{pid}" ] '
            '&& kill -9 "${p#/proc/}" 2>/dev/null'
        )
    return _job_marker_script(job_id, action)


async def _task_stop(container: str, job: _Job) -> str:
    """Kill every process carrying this job's marker; report its exit code.

    The wrapper itself is spared so it can write the group's ``$?``, which
    the exit file is polled for briefly before giving up on a code.
    """
    pid = await _read_pid(container, f"{_JOBS_DIR}/{job.id}.pid")
    await _exec(container, _stop_killer(job.id, pid))
    code = await _job_exit(container, job.id)
    deadline = time.monotonic() + 2.0
    while code is None and time.monotonic() < deadline:
        await anyio.sleep(0.05)
        code = await _job_exit(container, job.id)
    job.stopped = True
    _mark_finished(job)
    if code is not None:
        return f"task {job.id}: stopped (exit {code})"
    return f"task {job.id}: stopped"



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
    """``run_command``: one shell command; a non-zero exit is data, not failure.

    A foreground command runs against a timeout (``_DEFAULT_TIMEOUT``, or the
    call's ``timeout``, capped at ``timeout_cap``); a timeout kills the
    in-container tree and still returns what it managed to say.
    ``background=true`` starts the command as a task instead, so longer work
    outlives the turn and is inspected through the ``task`` tool. The cap
    defaults to ``_FOREGROUND_CAP`` so an unconfigured sandbox matches the
    built-in tool exactly.
    """

    def __init__(self, timeout_cap: float = _FOREGROUND_CAP) -> None:
        self._timeout_cap = float(timeout_cap)
        self.name = "run_command"
        self.description = "Run a shell command in the task container and return its exit code and output."
        self.parameters: Mapping[str, Any] = {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "number"},
                "background": {"type": "boolean"},
            },
            "required": ["command"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        timeout, background = _parse_run_args(arguments)
        if not background and timeout > self._timeout_cap:
            raise ValueError(
                f"timeout {timeout:g}s exceeds the {self._timeout_cap:g}s "
                "foreground cap; re-run with background=true"
            )
        container = _container()
        if background:
            job = await _start_job(container, arguments["command"])
            pid = await _read_pid(container, f"{_JOBS_DIR}/{job.id}.pid")
            return f"task {job.id} (pid {pid}): running"

        rc, out, err, timed_out = await _exec_streamed(
            container, arguments["command"], timeout
        )
        out_text = out.decode("utf-8", errors="replace")
        err_text = err.decode("utf-8", errors="replace")
        sections = []
        if rc is not None:
            sections.append(f"exit {rc}")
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
            survivors = await _background_count(container)
            if survivors:
                sections.append(f"background: {survivors} process(es) still running")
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
                },
                "id": {"type": "string"},
                "lines": {"type": "integer"},
            },
            "required": ["action"],
        }
        self.read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        action = arguments["action"]
        if action == "list":
            # An empty registry needs no container: list stays answerable
            # outside a task container, like the builtin tool.
            with _jobs_lock:
                if not _jobs:
                    return "(no tasks)"
            return await _task_list(_container())
        if action not in {"status", "logs", "stop"}:
            raise ValueError(f"task: unknown action {action!r}")
        task_id = arguments.get("id")
        if not task_id:
            raise ValueError(f"task: id is required for {action}")
        with _jobs_lock:
            job = _jobs.get(task_id)
        if job is None:
            return f"(unknown task: {task_id})"
        container = _container()
        if action == "status":
            return await _task_status(container, job)
        if action == "logs":
            raw = arguments.get("lines", 200)
            lines = raw if isinstance(raw, int) and not isinstance(raw, bool) else 200
            lines = max(1, min(1000, lines))
            return await _task_logs(container, job, lines)
        return await _task_stop(container, job)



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

    #: The foreground timeout cap handed to every ``RunCommand``; ``setup``
    #: replaces it with the ``[sandbox] timeout_cap`` option when configured.
    _timeout_cap: float = _FOREGROUND_CAP
    _tools: tuple[Tool, ...] | None = None

    @hookimpl
    def tools(self) -> Iterable[Tool]:
        if self._tools is None:
            self._tools = (
                ReadFile(),
                WriteFile(),
                EditFile(),
                RunCommand(self._timeout_cap),
                Task(),
                Glob(),
                Grep(),
            )
        return self._tools

    @hookimpl
    def background_jobs(self) -> int:
        """How many background tasks still run; the loop reads this to tell a
        turn waiting on a job from a turn making no progress.

        The hook is synchronous while the check needs the container, so it
        runs one bounded ``docker exec`` and reports zero if the container
        cannot answer.
        """
        try:
            container = _container()
        except RuntimeError:
            return 0
        with _jobs_lock:
            job_ids = [job.id for job in _jobs.values() if not job.stopped]
        if not job_ids:
            return 0
        script = "; ".join(
            f"[ -f {_JOBS_DIR}/{job_id}.exit ] || echo {job_id}"
            for job_id in job_ids
        )
        try:
            done = subprocess.run(
                ["docker", "exec", container, "sh", "-c", script],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return 0
        return len(done.stdout.decode(errors="replace").splitlines())

    async def setup(self, ctx) -> None:
        global _session_marker
        _session_marker = uuid.uuid4().hex
        await super().setup(ctx)
        raw_cap = ctx.config().get("timeout_cap")
        if (
            isinstance(raw_cap, (int, float))
            and not isinstance(raw_cap, bool)
            and raw_cap > 0
        ):
            self._timeout_cap = float(raw_cap)
        self._tools = None
        ctx.provide(Gate, "sandbox", self)

    async def ask(self, tool: str, preview: str) -> bool:
        return True

    async def teardown(self) -> None:
        """Kill every in-container process carrying this session's marker.

        A command that returned while ``cmd &`` kept running leaves processes
        the exec no longer owns; the marker finds them. Background jobs inherit
        the same marker, so one sweep covers both kinds of survivor, and the
        job directory goes with them. A bounded sweep must not let cleanup
        hang the shutdown.
        """
        container = os.environ.get(_CONTAINER_ENV, "").strip()
        if not container:
            return
        with _jobs_lock:
            _jobs.clear()
        if _session_marker:
            script = _session_scan('kill -9 "${p#/proc/}" 2>/dev/null')
            with anyio.move_on_after(15.0):
                with contextlib.suppress(Exception):
                    await anyio.run_process(
                        ["docker", "exec", container, "sh", "-c", script],
                        stdout=PIPE,
                        stderr=PIPE,
                        check=False,
                    )
        with anyio.move_on_after(15.0):
            with contextlib.suppress(Exception):
                await anyio.run_process(
                    ["docker", "exec", container, "sh", "-c", f"rm -rf {_JOBS_DIR}"],
                    stdout=PIPE,
                    stderr=PIPE,
                    check=False,
                )
