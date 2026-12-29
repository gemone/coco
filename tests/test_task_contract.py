"""Structured background tasks: capability, state, logs, stop and lifecycle."""

from __future__ import annotations

import time

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.models import Session
from coco.api.provider import ModelSpec
from coco.api.tasks import BackgroundTasks
from coco.tools import builtin

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio

SPEC = ModelSpec(id="echo")


async def _service_with_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return AppConfig(plugin_config={"CodingTools": {}})


async def test_coding_tools_provide_structured_tasks(tmp_path, monkeypatch):
    config = await _service_with_tools(tmp_path, monkeypatch)
    async with assembly(plan_of(builtin.CodingTools, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        session = Session(id="task-session", cwd=str(tmp_path))
        service = ctx.select(BackgroundTasks)
        assert service.list() == ()
        tools = [
            tool
            for contributed in ctx.hook.tools(session=session, spec=SPEC)
            for tool in contributed
        ]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "echo task-hello", "background": True})
        task_id = out.split()[1]
        info = service.get(task_id)
        assert info is not None
        assert info.command == "echo task-hello"
        assert info.session == "task-session"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            info = service.get(task_id)
            if info is not None and info.state != "running":
                break
            await anyio.sleep(0.02)
        assert info is not None and info.state == "exited"
        assert "task-hello" in service.logs(task_id)

    # The task service is per assembly: a fresh setup starts empty.
    async with assembly(plan_of(builtin.CodingTools, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        assert ctx.select(BackgroundTasks).list() == ()


async def test_task_service_stops_a_live_job(tmp_path, monkeypatch):
    config = await _service_with_tools(tmp_path, monkeypatch)
    async with assembly(plan_of(builtin.CodingTools, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        session = Session(id="task-session", cwd=str(tmp_path))
        service = ctx.select(BackgroundTasks)
        tools = [
            tool
            for contributed in ctx.hook.tools(session=session, spec=SPEC)
            for tool in contributed
        ]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "sleep 30", "background": True})
        task_id = out.split()[1]
        assert service.stop(task_id) is True
        info = service.get(task_id)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            info = service.get(task_id)
            if info is not None and info.state != "running":
                break
            await anyio.sleep(0.02)
        assert info is not None and info.state in {"stopped", "exited"}


@pytest.mark.posix_only
async def test_task_service_stop_returns_promptly_and_kills_after_the_grace(
    tmp_path, monkeypatch
):
    """``stop`` is synchronous on the loop thread: it sends SIGTERM and returns
    at once, and a SIGTERM-ignoring group is SIGKILLed after the grace, with
    TASK_UPDATED posted after the escalation."""
    import shlex
    import sys

    monkeypatch.setattr(builtin, "_KILL_GRACE", 0.6)
    events: list[tuple[str, str]] = []
    service = builtin._TaskService(emit=lambda kind, info: events.append((kind, info.state)))
    ready = tmp_path / "ready"
    script = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(30)\n"
    )
    job = service.start_job(
        f"exec {shlex.quote(sys.executable)} -c {shlex.quote(script)}", tmp_path
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not ready.exists():
            await anyio.sleep(0.02)
        assert ready.exists(), "the child never installed its SIGTERM handler"
        started = time.monotonic()
        assert service.stop(job.id) is True
        assert time.monotonic() - started < 0.2
        assert job.proc.poll() is None, "SIGKILL must wait out the grace window"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and job.proc.poll() is None:
            await anyio.sleep(0.02)
        assert job.proc.poll() == -9
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not any(
            kind == "tools.task.updated" for kind, _ in events
        ):
            await anyio.sleep(0.02)
        kinds = [kind for kind, _ in events]
        assert "tools.task.updated" in kinds
        assert kinds.index("tools.task.updated") < (
            kinds.index("tools.task.finished") if "tools.task.finished" in kinds else len(kinds)
        )
        updated_state = next(state for kind, state in events if kind == "tools.task.updated")
        assert updated_state == "stopped"
    finally:
        await service.teardown()


@pytest.mark.posix_only
async def test_start_job_does_not_hold_the_registry_lock_across_the_spawn(
    tmp_path, monkeypatch
):
    """While ``start_job`` waits on the spawn, ``list``, ``get`` and ``stop``
    on the service stay answerable from another thread."""
    import threading

    monkeypatch.chdir(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    original = builtin.subprocess.Popen

    def slow_popen(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(builtin.subprocess, "Popen", slow_popen)
    service = builtin._TaskService()
    result: list[builtin._Job] = []
    worker = threading.Thread(
        target=lambda: result.append(service.start_job("echo hi", tmp_path))
    )
    worker.start()
    try:
        assert entered.wait(5)
        # The spawn is parked; the registry lock is free.
        probe = threading.Thread(target=lambda: service.list())
        probe.start()
        probe.join(2)
        assert not probe.is_alive(), "list() waited on the spawn"
        assert service.get("missing") is None
        assert service.stop("missing") is False
    finally:
        release.set()
        worker.join(5)
    assert len(result) == 1
    assert result[0].proc.poll() is not None or result[0].id
    await service.teardown()


async def test_task_service_reports_nonzero_exit_as_failed(tmp_path, monkeypatch):
    config = await _service_with_tools(tmp_path, monkeypatch)
    async with assembly(plan_of(builtin.CodingTools, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        session = Session(id="task-session", cwd=str(tmp_path))
        service = ctx.select(BackgroundTasks)
        tools = [
            tool
            for contributed in ctx.hook.tools(session=session, spec=SPEC)
            for tool in contributed
        ]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "false", "background": True})
        task_id = out.split()[1]
        info = service.get(task_id)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            info = service.get(task_id)
            if info is not None and info.state != "running":
                break
            await anyio.sleep(0.02)
        assert info is not None
        assert info.state == "failed"
        assert info.exit_code not in (None, 0)


async def test_task_session_identity_follows_the_calling_session(tmp_path, monkeypatch):
    config = await _service_with_tools(tmp_path, monkeypatch)
    async with assembly(plan_of(builtin.CodingTools, config=config), config=config) as (ctx, asm):
        await asm.setup_all()
        service = ctx.select(BackgroundTasks)
        first = Session(id="session-one", cwd=str(tmp_path))
        second = Session(id="session-two", cwd=str(tmp_path))
        tools = [
            tool
            for contributed in ctx.hook.tools(session=first, spec=SPEC)
            for tool in contributed
        ]
        assert next(tool for tool in tools if tool.name == "run_command") is not None
        tools = [
            tool
            for contributed in ctx.hook.tools(session=second, spec=SPEC)
            for tool in contributed
        ]
        command = next(tool for tool in tools if tool.name == "run_command")
        out = await command.run({"command": "echo second", "background": True})
        task_id = out.split()[1]
        info = service.get(task_id)
        assert info is not None
        assert info.session == "session-two"


@pytest.mark.parametrize("bound", [True, False], ids=["service", "module"])
async def test_finished_task_stays_readable_after_a_new_task_starts(
    tmp_path, monkeypatch, bound
):
    """Starting a new background task keeps finished records readable through
    ``task``; only the live-task cap refuses new jobs."""
    monkeypatch.chdir(tmp_path)
    service = builtin._TaskService() if bound else None
    run_command = builtin.RunCommand(tasks=service) if bound else builtin.RunCommand()
    task = builtin.Task(tasks=service) if bound else builtin.Task()
    try:
        out = await run_command.run({"command": "echo A-RESULT", "background": True})
        first = out.split()[1]
        deadline = time.monotonic() + 5
        status = ""
        while time.monotonic() < deadline:
            status = await task.run({"action": "status", "id": first})
            if status.startswith(f"task {first}: exited"):
                break
            await anyio.sleep(0.02)
        assert status.startswith(f"task {first}: exited 0 after ")

        out = await run_command.run({"command": "sleep 30", "background": True})
        assert out.split()[1] != first

        status = await task.run({"action": "status", "id": first})
        assert status.startswith(f"task {first}: exited 0 after ")
        assert "A-RESULT" in await task.run({"action": "logs", "id": first})

        monkeypatch.setattr(builtin, "_JOBS_LIMIT", 1)
        with pytest.raises(ValueError, match="too many background tasks"):
            await run_command.run({"command": "true", "background": True})
    finally:
        if service is not None:
            await service.teardown()
        else:
            await builtin.CodingTools().teardown()


@pytest.mark.posix_only
async def test_task_stop_and_teardown_kill_a_group_whose_leader_exited(
    tmp_path, monkeypatch
):
    """A launcher whose SIGTERM-ignoring child outlives the leader stays
    stoppable and killable: ``stop`` reports True and kills the group, and
    ``teardown`` kills it even though the leader already exited (#147)."""
    import shlex
    import sys
    from pathlib import Path

    monkeypatch.setattr(builtin, "_KILL_GRACE", 0.6)
    events: list[tuple[str, str]] = []
    service = builtin._TaskService(
        emit=lambda kind, info: events.append((kind, info.state))
    )
    child_script = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(60)"
    )

    def launcher(pid_file: Path) -> str:
        return (
            "import subprocess, sys\n"
            f"child = subprocess.Popen([sys.executable, '-c', "
            f"{shlex.quote(child_script)}])\n"
            f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        )

    async def start_exiting_leader(tag: str) -> tuple[builtin._Job, Path]:
        pid_file = tmp_path / f"{tag}.pid"
        job = service.start_job(
            f"exec {shlex.quote(sys.executable)} -c "
            f"{shlex.quote(launcher(pid_file))}",
            tmp_path,
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if pid_file.exists() and job.proc.poll() is not None:
                break
            await anyio.sleep(0.02)
        assert pid_file.exists(), "the launcher never spawned its child"
        assert job.proc.poll() is not None, "the leader must have exited"
        assert builtin._group_alive(job.proc.pid), "the group must survive"
        return job, pid_file

    def child_killed(pid: int) -> bool:
        """True once the survivor is gone or a zombie (no longer running)."""
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except OSError:
            return True
        return state == "Z"

    # stop: the leader is gone but the group lives, so stop must report True
    # and escalate the group to SIGKILL instead of refusing the stop.
    job, pid_file = await start_exiting_leader("stop")
    child_pid = int(pid_file.read_text())
    assert service.stop(job.id) is True
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not child_killed(child_pid):
        await anyio.sleep(0.02)
    assert child_killed(child_pid), "the group survivor was still running after stop"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not any(
        kind == "tools.task.updated" for kind, _ in events
    ):
        await anyio.sleep(0.02)
    assert any(kind == "tools.task.updated" for kind, _ in events)

    # teardown: the same shape must be killed even with the leader gone.
    _job2, pid_file2 = await start_exiting_leader("teardown")
    child_pid2 = int(pid_file2.read_text())
    await service.teardown()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not child_killed(child_pid2):
        await anyio.sleep(0.02)
    assert child_killed(child_pid2), "the group survivor was still running after teardown"
    assert service.list() == ()
