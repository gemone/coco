"""Profile projection and the restart it asks the drive for."""

from __future__ import annotations

import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from coco.agent import cli
from coco.agent.front_kernel import FrontKernel
from coco.agent.loop import AgentLoop
from coco.agent.tui_render import TUI_CAPABILITIES, list_rows
from coco.api.assembly import PluginSource
from coco.api.front import DefinitionFrame, ResourceSnapshotFrame
from coco.api.resources import ObjectMeta, Resource
from coco.core.resources.definitions import load_plugin_resources

pytestmark = pytest.mark.anyio


def test_profile_resources_project_visible_profiles_marking_the_current():
    definitions = load_plugin_resources(
        PluginSource(key="agent-loop", cls=AgentLoop, version="0.1.0")
    ).definitions
    profile = next(item for item in definitions if item.kind == "Profile")
    kernel = FrontKernel(TUI_CAPABILITIES)
    kernel.apply_definitions(DefinitionFrame(runtime="r1", definitions=definitions))
    kernel.apply_snapshot(
        ResourceSnapshotFrame(
            runtime="r1",
            resources=(
                Resource(
                    kind=profile.type,
                    metadata=ObjectMeta(name="code", resource_version=1),
                    spec=MappingProxyType({"name": "code", "summary": "tools"}),
                    status=MappingProxyType({"current": False}),
                ),
                Resource(
                    kind=profile.type,
                    metadata=ObjectMeta(name="agent", resource_version=1),
                    spec=MappingProxyType({"name": "agent", "summary": "agent-loop"}),
                    status=MappingProxyType({"current": True}),
                ),
            ),
            resource_version=2,
        )
    )
    view = kernel.views(runtime="r1", surface="overlay", kind=profile.type)[0]
    rows = list_rows(view.view)
    assert [row.name for row in rows] == ["agent", "code"]
    assert {row.name: row.current for row in rows} == {
        "agent": True,
        "code": False,
    }
    intent = kernel.intent_for(
        runtime="r1", kind=profile.type, action="select", name="code"
    )
    assert (intent.op, intent.action, intent.name) == ("action", "select", "code")


def test_the_restart_drops_the_old_profile_and_resumes_the_current_session(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["/usr/bin/coco", "agent", "--profile", "agent", "--model", "glm/fast", "--new"],
    )

    argv = cli._restart_argv("code", "s-42")

    assert argv[:2] == ["/usr/bin/coco", "agent"]
    assert argv[2:] == ["--model", "glm/fast", "-p", "code", "--resume", "s-42"]


def test_remembering_a_profile_preserves_the_rest_of_the_configuration(monkeypatch, tmp_path):
    path = tmp_path / "config.yaml"
    monkeypatch.setattr(cli, "config_file", lambda: path)
    path.write_text("core:\n  profile: agent\n  journal:\n    enabled: true\nprovider:\n  glm:\n    type: openai\n")

    cli._remember_profile("code")

    assert path.read_text() == (
        "core:\n  profile: code\n  journal:\n    enabled: true\nprovider:\n  glm:\n    type: openai\n"
    )


def test_restart_argv_leaves_a_plain_command_line_alone(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/usr/bin/coco", "chat", "--final-only"])

    assert cli._restart_argv("agent", None) == [
        "/usr/bin/coco",
        "chat",
        "--final-only",
        "-p",
        "agent",
    ]


def test_the_restart_does_not_resume_an_ephemeral_run(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/usr/bin/coco", "chat", "--ephemeral"])

    assert cli._restart_argv("code", "s-42") == [
        "/usr/bin/coco",
        "chat",
        "--ephemeral",
        "-p",
        "code",
    ]


def test_a_failed_exec_falls_back_to_running_the_restart_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/usr/bin/coco", "chat"])

    def failed_exec(_file: str, _args: list[str]) -> None:
        raise OSError(2, "not executable")

    monkeypatch.setattr(cli.os, "execvp", failed_exec)
    calls: list[list[str]] = []

    def fake_run(argv: list[str]) -> SimpleNamespace:
        calls.append(argv)
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    with pytest.raises(SystemExit) as exc:
        cli._restart("code", "s-42")

    assert exc.value.code == 7
    assert calls == [["/usr/bin/coco", "chat", "-p", "code", "--resume", "s-42"]]


def test_a_failed_restart_fallback_is_reported(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/usr/bin/coco", "chat"])

    def failed_exec(_file: str, _args: list[str]) -> None:
        raise OSError(2, "not executable")

    monkeypatch.setattr(cli.os, "execvp", failed_exec)

    def broken_run(_argv: list[str]) -> SimpleNamespace:
        raise OSError(2, "child launch failed")

    monkeypatch.setattr(cli.subprocess, "run", broken_run)
    reported: list[Any] = []

    def fake_fail(exc):
        reported.append(exc)
        raise SystemExit(2)

    monkeypatch.setattr(cli, "_fail", fake_fail)

    with pytest.raises(SystemExit) as exc:
        cli._restart("code", None)

    assert exc.value.code == 2
    assert len(reported) == 1
    assert "cannot restart with profile 'code'" in str(reported[0])
    assert "child launch failed" in str(reported[0])
