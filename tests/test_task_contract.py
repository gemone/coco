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
