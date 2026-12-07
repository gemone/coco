"""The eval sandbox toolset: parity with the built-in tools' wire contract.

Docker-dependent behavior is exercised by the eval node smoke, not here.
These tests pin what the model sees -- the schemas, the validation strings,
and the task action strings. ``pytest.importorskip`` below keeps the
eval-only distribution out of the default gate: where it is not installed
(workspace ``uv sync`` does not install it), this module skips instead of
failing.
"""

import re
import time

import pytest
from coco.tools import builtin

sandbox = pytest.importorskip("coco.sandbox_tools")

pytestmark = pytest.mark.anyio


def test_run_command_schema_matches_the_builtin():
    ours = sandbox.RunCommand()
    theirs = builtin.RunCommand()
    assert ours.name == theirs.name
    assert ours.read_only == theirs.read_only
    assert dict(ours.parameters) == dict(theirs.parameters)
    assert ours.parameters["properties"].keys() == {
        "command",
        "timeout",
        "background",
        "work_path",
    }
    assert ours.parameters["required"] == ["command"]
    assert ours._timeout_cap == builtin._FOREGROUND_CAP


def test_task_schema_matches_the_builtin():
    ours = sandbox.Task()
    theirs = builtin.Task()
    assert ours.name == theirs.name
    assert ours.read_only == theirs.read_only
    assert dict(ours.parameters) == dict(theirs.parameters)
    assert ours.parameters["properties"].keys() == {"action", "id", "lines"}
    assert ours.parameters["required"] == ["action"]


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (sandbox.ReadFile, builtin.ReadFile),
        (sandbox.WriteFile, builtin.WriteFile),
        (sandbox.EditFile, builtin.EditFile),
    ],
    ids=["read_file", "write_file", "edit_file"],
)
def test_file_tool_wire_contracts_match_the_builtin(ours, theirs):
    """The three file tools are the same offer in both tool sets: same
    description, same schema -- only where commands run differs."""
    mine = ours()
    yours = theirs()
    assert mine.name == yours.name
    assert mine.read_only == yours.read_only
    assert mine.description == yours.description
    assert dict(mine.parameters) == dict(yours.parameters)


def test_the_toolset_includes_the_task_tool():
    tools = {tool.name for tool in sandbox.SandboxTools().tools()}
    assert "task" in tools


@pytest.mark.parametrize("bad", [0, -1, "abc", True])
async def test_run_command_rejects_an_invalid_timeout(bad):
    with pytest.raises(ValueError, match="positive number of seconds"):
        await sandbox.RunCommand().run({"command": "true", "timeout": bad})


async def test_run_command_clamps_a_foreground_timeout_over_the_cap(monkeypatch):
    async def fake_exec(container, command, timeout):
        return (0, b"", b"", False)

    monkeypatch.setattr(sandbox, "_exec_streamed", fake_exec)
    out = await sandbox.RunCommand().run({"command": "true", "timeout": 300})
    assert out.startswith("(timeout capped at 180s of the requested 300s")
    assert "exit 0" in out


async def test_run_command_uses_the_configured_cap(monkeypatch):
    async def fake_exec(container, command, timeout):
        return (0, b"", b"", False)

    monkeypatch.setattr(sandbox, "_exec_streamed", fake_exec)
    out = await sandbox.RunCommand(timeout_cap=200).run(
        {"command": "true", "timeout": 300000}
    )
    assert out.startswith("(timeout capped at 200s of the requested 300s")
    assert "exit 0" in out, "300000 ms reads as 300 s, which still clamps to the cap"


async def test_background_ignores_the_timeout_cap(monkeypatch):
    monkeypatch.setenv("COCO_SANDBOX_CONTAINER", "task-container")
    seen: list[str] = []

    async def start_job(container, command):
        seen.append(command)
        return sandbox._Job(id="job1", command=command, started=time.monotonic())

    async def read_pid(container, path, *, timeout=1.0):
        return "4242"

    monkeypatch.setattr(sandbox, "_start_job", start_job)
    monkeypatch.setattr(sandbox, "_read_pid", read_pid)
    text = await sandbox.RunCommand(timeout_cap=10).run(
        {"command": "sleep 600", "timeout": 300, "background": True}
    )
    assert text == "task job1 (pid 4242): running"
    assert seen == ["sleep 600"]


class _Hooks:
    """The hook relay slice ``setup`` reads: the built-in policy answers."""

    def command_policy(self, command):
        return [sandbox._command_policy(command=command)]


class _Ctx:
    """The slice of the plugin context ``setup`` touches."""

    def __init__(self, section):
        self._section = section
        self.provided = None
        self.hook = _Hooks()

    def register_hookspecs(self, spec):
        pass

    def register_hooks(self, plugin):
        pass

    def provide(self, kind, name, impl):
        self.provided = (kind, name, impl)

    def config(self):
        return self._section


def _run_command(plugin):
    return next(tool for tool in plugin.tools() if tool.name == "run_command")


async def test_setup_reads_the_timeout_cap_config():
    plugin = sandbox.SandboxTools()
    await plugin.setup(_Ctx({"timeout_cap": 240}))
    assert plugin._timeout_cap == 240.0
    assert _run_command(plugin)._timeout_cap == 240.0


@pytest.mark.parametrize("bad", [True, False, 0, -5, "300", None])
async def test_setup_falls_back_for_an_invalid_timeout_cap(bad):
    plugin = sandbox.SandboxTools()
    await plugin.setup(_Ctx({"timeout_cap": bad}))
    assert plugin._timeout_cap == sandbox._FOREGROUND_CAP
    assert _run_command(plugin)._timeout_cap == sandbox._FOREGROUND_CAP


async def test_task_status_names_the_wrapper_pid(monkeypatch):
    job = sandbox._Job(id="job1", command="sleep 60", started=time.monotonic() - 3)

    async def no_exit(container, job_id):
        return None

    async def alive(container, job_id):
        return True

    async def read_pid(container, path, *, timeout=1.0):
        assert path == f"{sandbox._JOBS_DIR}/job1.pid"
        return "4242"

    monkeypatch.setattr(sandbox, "_job_exit", no_exit)
    monkeypatch.setattr(sandbox, "_job_alive", alive)
    monkeypatch.setattr(sandbox, "_read_pid", read_pid)
    text = await sandbox._task_status("task-container", job)
    assert re.fullmatch(r"task job1: running \(pid 4242, \d+s\)", text)


async def test_task_status_falls_back_when_the_pid_is_unreadable(monkeypatch):
    job = sandbox._Job(id="job1", command="sleep 60", started=time.monotonic())

    async def no_exit(container, job_id):
        return None

    async def alive(container, job_id):
        return True

    async def read_pid(container, path, *, timeout=1.0):
        return "?"

    monkeypatch.setattr(sandbox, "_job_exit", no_exit)
    monkeypatch.setattr(sandbox, "_job_alive", alive)
    monkeypatch.setattr(sandbox, "_read_pid", read_pid)
    text = await sandbox._task_status("task-container", job)
    assert re.fullmatch(r"task job1: running \(pid \?, \d+s\)", text)


async def test_task_stop_spares_the_wrapper_and_reports_the_exit_code(monkeypatch):
    job = sandbox._Job(id="job1", command="sleep 60", started=time.monotonic())
    scripts: list[str] = []
    codes = iter([None, 137])

    async def read_pid(container, path, *, timeout=1.0):
        return "4242"

    async def fake_exec(container, script, **kwargs):
        scripts.append(script)
        return 0, b"", b""

    async def job_exit(container, job_id):
        return next(codes, 137)

    monkeypatch.setattr(sandbox, "_read_pid", read_pid)
    monkeypatch.setattr(sandbox, "_exec", fake_exec)
    monkeypatch.setattr(sandbox, "_job_exit", job_exit)
    text = await sandbox._task_stop("task-container", job)
    assert re.fullmatch(r"task job1: stopped \(exit 137\)", text)
    assert len(scripts) == 1
    assert '!= "4242"' in scripts[0]
    assert job.stopped is True
    assert job.finished is not None


@pytest.mark.parametrize("action", ["status", "logs", "stop"])
async def test_task_requires_an_id(action):
    with pytest.raises(ValueError, match=f"id is required for {action}"):
        await sandbox.Task().run({"action": action})


async def test_task_rejects_an_unknown_action():
    with pytest.raises(ValueError, match="unknown action"):
        await sandbox.Task().run({"action": "bogus"})


async def test_task_reports_an_unknown_id():
    assert await sandbox.Task().run({"action": "status", "id": "deadbeef"}) == (
        "(unknown task: deadbeef)"
    )


async def test_task_list_without_jobs_says_so():
    with sandbox._jobs_lock:
        sandbox._jobs.clear()
    assert await sandbox.Task().run({"action": "list"}) == "(no tasks)"


def test_background_jobs_is_zero_without_a_container(monkeypatch):
    monkeypatch.delenv("COCO_SANDBOX_CONTAINER", raising=False)
    assert sandbox.SandboxTools().background_jobs() == 0


@pytest.mark.parametrize(
    "command",
    [
        "cat notes.txt",
        "head -n 5 notes.txt",
        "ls src",
        "grep -n TODO notes.txt",
        "sed -i 's/x/y/' notes.txt",
        "tee out.txt",
        "echo hi > out.txt",
        "cat a | head",
        "make test",
    ],
)
def test_the_command_policy_matches_the_builtin(command):
    """One policy in two tool sets: the same command gets the same verdict."""
    assert sandbox._command_policy(command) == builtin._command_policy(command)


async def test_the_sandbox_run_command_serves_through_the_named_tool(monkeypatch):
    monkeypatch.setenv("COCO_SANDBOX_CONTAINER", "task-container")

    async def fake_exec(container, script, **kwargs):
        return 0, b"alpha\nbeta\n", b""

    monkeypatch.setattr(sandbox, "_exec", fake_exec)
    tool = sandbox.RunCommand(
        servants={"read_file": sandbox.ReadFile()}, policy=sandbox._command_policy
    )

    out = await tool.run({"command": "cat notes.txt"})

    assert out == "[served by read_file]\nalpha\nbeta", "the container shell never ran"


async def test_the_sandbox_run_command_refuses_an_intercepted_write():
    tool = sandbox.RunCommand(policy=sandbox._command_policy)

    with pytest.raises(ValueError, match=r"use edit_file on notes\.txt"):
        await tool.run({"command": "sed -i 's/x/y/' notes.txt"})
