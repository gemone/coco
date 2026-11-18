"""The eval sandbox toolset: parity with the built-in tools' wire contract.

Docker-dependent behavior is exercised by the eval node smoke, not here.
These tests pin what the model sees -- the schemas, the validation strings,
and the task action strings -- and skip on hosts where the eval-only
distribution is absent (workspace ``uv sync`` does not install it).
"""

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
    }
    assert ours.parameters["required"] == ["command"]


def test_task_schema_matches_the_builtin():
    ours = sandbox.Task()
    theirs = builtin.Task()
    assert ours.name == theirs.name
    assert ours.read_only == theirs.read_only
    assert dict(ours.parameters) == dict(theirs.parameters)
    assert ours.parameters["properties"].keys() == {"action", "id", "lines"}
    assert ours.parameters["required"] == ["action"]


def test_the_toolset_includes_the_task_tool():
    tools = {tool.name for tool in sandbox.SandboxTools().tools()}
    assert "task" in tools


@pytest.mark.parametrize("bad", [0, -1, "abc", True])
async def test_run_command_rejects_an_invalid_timeout(bad):
    with pytest.raises(ValueError, match="positive number of seconds"):
        await sandbox.RunCommand().run({"command": "true", "timeout": bad})


async def test_run_command_rejects_a_foreground_timeout_over_the_cap():
    with pytest.raises(ValueError, match="180s foreground cap"):
        await sandbox.RunCommand().run({"command": "true", "timeout": 300})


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
