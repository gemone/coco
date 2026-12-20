"""Windows platform branches: process management and path/glob display.

The Windows branches are exercised on any host by patching the module's
``_WINDOWS`` flag, a fake process where the real OS API would differ, and a
recorded ``subprocess.run`` for ``taskkill``. The POSIX behavior stays pinned
by the existing tool tests.
"""

import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest
from coco.tools import builtin

pytestmark = pytest.mark.anyio

#: The Windows ``CREATE_NEW_PROCESS_GROUP`` value; Linux's subprocess module
#: does not expose the attribute, so tests compare against the same fallback
#: the implementation uses.
_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


async def _empty_stream() -> AsyncIterator[bytes]:
    if False:
        # Keeps this an async generator without yielding a chunk.
        yield b""


class _EmptyStream:
    def __aiter__(self) -> AsyncIterator[bytes]:
        return _empty_stream()


class _FakeOpenProcess:
    """The shape ``RunCommand`` drains from ``anyio.open_process``."""

    def __init__(self, pid: int = 4321) -> None:
        self.pid = pid
        self.returncode: int | None = 0
        self.stdout = _EmptyStream()
        self.stderr = _EmptyStream()

    async def wait(self) -> int:
        return 0

    async def aclose(self) -> None:
        return None


class _FakeKillProc:
    """A process whose only observable action is ``kill()``."""

    def __init__(self, pid: int = 5555) -> None:
        self.pid = pid
        self.killed = False

    def kill(self) -> None:
        self.killed = True


class _FakeJobProc(_FakeKillProc):
    """A background job's process: ``kill()`` ends it with exit -9."""

    def __init__(self, pid: int = 8888) -> None:
        super().__init__(pid)
        self.returncode: int | None = None

    def kill(self) -> None:
        super().kill()
        self.returncode = -9

    def poll(self) -> int | None:
        return self.returncode

    def wait(self) -> int | None:
        return self.returncode


def _record_run(calls: list[tuple[list[str], dict[str, Any]]]):
    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0)

    return run


async def test_windows_foreground_spawn_uses_creationflags(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    monkeypatch.chdir(tmp_path)
    captured: dict[str, Any] = {}

    async def fake_open_process(command: Any, **kwargs: Any) -> _FakeOpenProcess:
        captured.update(kwargs)
        return _FakeOpenProcess()

    monkeypatch.setattr(builtin.anyio, "open_process", fake_open_process)
    out = await builtin.RunCommand().run({"command": "echo hi"})

    assert out.startswith("exit 0")
    assert captured["creationflags"] == _CREATE_NEW_PROCESS_GROUP
    assert "start_new_session" not in captured


def test_windows_background_spawn_uses_creationflags(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    monkeypatch.chdir(tmp_path)
    captured: dict[str, Any] = {}

    class _FakePopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.pid = 4322
            self.returncode = None

        def wait(self) -> int:
            self.returncode = 0
            return 0

        def poll(self) -> int | None:
            return self.returncode

    monkeypatch.setattr(builtin.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(builtin, "_JOBS_DIR", None)
    job = builtin._start_job("echo hi", tmp_path)
    try:
        assert captured["creationflags"] == _CREATE_NEW_PROCESS_GROUP
        assert "start_new_session" not in captured
    finally:
        with builtin._jobs_lock:
            builtin._jobs.pop(job.id, None)
        if job.thread is not None:
            job.thread.join(5)
        jobs_dir = builtin._JOBS_DIR
        builtin._JOBS_DIR = None
        if jobs_dir is not None:
            shutil.rmtree(jobs_dir, ignore_errors=True)


def test_posix_spawn_keeps_start_new_session(monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", False)
    assert builtin._spawn_kwargs() == {"start_new_session": True}


def test_windows_kill_tree_calls_taskkill_and_proc_kill(monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(builtin.subprocess, "run", _record_run(calls))
    proc = _FakeKillProc(5555)

    builtin._kill_tree(proc)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ["taskkill", "/F", "/T", "/PID", "5555"]
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
    assert proc.killed


def test_windows_kill_tree_falls_back_to_proc_kill_when_taskkill_fails(monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)

    def missing_taskkill(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("taskkill")

    monkeypatch.setattr(builtin.subprocess, "run", missing_taskkill)
    proc = _FakeKillProc(6666)

    builtin._kill_tree(proc)

    assert proc.killed


def test_windows_group_queries_avoid_posix_calls(monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("POSIX process-group API called on Windows")

    monkeypatch.setattr(builtin.os, "killpg", forbidden, raising=False)
    monkeypatch.setattr(builtin.os, "getpgid", forbidden, raising=False)

    assert builtin._group_alive(1234) is False
    assert builtin._group_members(1234) == []
    assert builtin._background_note(1234) == ""


async def test_windows_task_stop_uses_taskkill(monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(builtin.subprocess, "run", _record_run(calls))
    proc = _FakeJobProc(9876)
    job = builtin._Job(
        id="winjob", proc=proc, log=Path("unused"), command="sleep 30", started=0.0
    )
    with builtin._jobs_lock:
        builtin._jobs[job.id] = job
    try:
        out = await builtin.Task().run({"action": "stop", "id": "winjob"})
    finally:
        with builtin._jobs_lock:
            builtin._jobs.pop("winjob", None)

    assert [args for args, _ in calls] == [["taskkill", "/F", "/T", "/PID", "9876"]]
    assert proc.killed
    assert out == "task winjob: stopped (exit -9)"


async def test_windows_teardown_does_not_need_os_killpg(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    calls: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(builtin.subprocess, "run", _record_run(calls))
    # Mimic Windows: the POSIX group APIs are absent from the os module.
    monkeypatch.delattr(builtin.os, "killpg", raising=False)
    monkeypatch.delattr(builtin.os, "getpgid", raising=False)
    groups = {9999}
    monkeypatch.setattr(builtin, "_live_groups", groups)
    proc = _FakeJobProc(8888)
    job = builtin._Job(
        id="teardown-win",
        proc=proc,
        log=tmp_path / "x.log",
        command="sleep 30",
        started=0.0,
    )
    monkeypatch.setattr(builtin, "_jobs", {"teardown-win": job})
    monkeypatch.setattr(builtin, "_JOBS_DIR", None)

    await builtin.CodingTools().teardown()

    assert groups == set()
    assert [args for args, _ in calls] == [
        ["taskkill", "/F", "/T", "/PID", "9999"],
        ["taskkill", "/F", "/T", "/PID", "8888"],
    ]
    assert proc.killed


def test_display_uses_posix_separators(tmp_path):
    root = tmp_path
    assert builtin._display(root / "src" / "file.py", root) == "src/file.py"
    outside = root.parent / "elsewhere" / "file.py"
    assert builtin._display(outside, root) == outside.as_posix()


def test_display_uses_posix_separators_for_windows_paths(monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    root: Any = PureWindowsPath(r"C:\repo")
    nested: Any = PureWindowsPath(r"C:\repo\src\file.py")
    other: Any = PureWindowsPath(r"D:\else\file.py")
    assert builtin._display(nested, root) == "src/file.py"
    assert builtin._display(other, root) == "D:/else/file.py"


async def test_windows_glob_accepts_backslash_input(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("alpha\n")

    assert await builtin.Glob().run({"pattern": r"src\*.py"}) == "src/a.py"
    assert await builtin.Glob().run({"pattern": r"**\*.py"}) == "src/a.py"
    assert await builtin.ReadFile().run({"path": r"src\a.py"}) == (
        f"alpha\n{footer('alpha\n')}"
    )
    assert await builtin.Grep().run({"pattern": "alpha", "include": r"**\*.py"}) == (
        "src/a.py:1: alpha"
    )


def footer(text: str) -> str:
    import hashlib

    raw = text.encode()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return f"(sha256:{digest}, {len(text.splitlines())} lines, {len(raw)} bytes)"


@pytest.mark.parametrize("pattern", [r"C:\repo\*.py", "C:/repo/*.py"])
async def test_windows_glob_refuses_drive_absolute_patterns(
    tmp_path, monkeypatch, pattern
):
    monkeypatch.setattr(builtin, "_WINDOWS", True)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(NotImplementedError, match="Non-relative patterns are unsupported"):
        await builtin.Glob().run({"pattern": pattern})
