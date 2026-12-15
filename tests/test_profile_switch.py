"""The profile picker and the restart it asks the drive for."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest

from coco.agent import cli, panels
from coco.agent.panels import ProfilePanel

pytestmark = pytest.mark.anyio


class Host:
    """The panel host's seam: only ``send`` is used by the profile picker."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, line: str) -> None:
        self.sent.append(line)

    def answer(self, ok: bool) -> None:
        raise AssertionError("the profile picker never answers an approval")

    def always(self) -> None:
        raise AssertionError("the profile picker never answers an approval")


def test_the_profile_panel_lists_visible_profiles_and_marks_the_active(monkeypatch, tmp_path):
    """Every profile the registry sees is a row, sorted, with the active one
    marked so the picker reads at a glance."""
    monkeypatch.setattr(
        panels.registry,
        "profile_files",
        lambda config=None: {"code": tmp_path / "code.yaml", "agent": tmp_path / "agent.yaml"},
    )
    monkeypatch.setattr(panels, "load", lambda: SimpleNamespace(core=SimpleNamespace(profile="agent")))

    view = ProfilePanel().open(cast(Any, None))

    assert view.kind == "options"
    assert view.title == panels.PROFILE
    assert [(row.label, row.value, row.current) for row in view.options] == [
        ("agent", "agent", True),
        ("code", "code", False),
    ]


async def test_choosing_a_profile_sends_the_drive_the_same_line_a_typed_switch_takes():
    host = Host()

    result = await ProfilePanel().submit(cast(Any, None), "code", host)

    assert result is None
    assert host.sent == ["/profile code"]


def test_the_restart_drops_the_old_profile_and_resumes_the_current_session(monkeypatch):
    """The command line keeps every non-profile flag; the chosen profile
    replaces the old override and the current session is resumed."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["/usr/bin/coco", "agent", "--profile", "agent", "--model", "glm/fast", "--new"],
    )

    argv = cli._restart_argv("code", "s-42")

    assert argv[:2] == ["/usr/bin/coco", "agent"]
    assert argv[2:] == ["--model", "glm/fast", "-p", "code", "--resume", "s-42"]


def test_remembering_a_profile_preserves_the_rest_of_the_configuration(monkeypatch, tmp_path):
    """The write is whole-file: unrelated core keys and plugin sections stay."""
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


def test_the_profile_panel_reports_an_unreadable_profile_directory(monkeypatch):
    from coco.api.errors import CocoError

    def broken(config: Any = None) -> dict[str, Any]:
        raise CocoError("profiles: cannot read")

    monkeypatch.setattr(panels.registry, "profile_files", broken)

    view = ProfilePanel().open(cast(Any, None))

    assert view.kind == "info"
    assert "cannot list profiles" in view.body


def test_the_drive_opens_the_picker_by_the_panel_address():
    """The CLI's own ``PROFILE`` is a Typer option, not the panel's address;
    the drive must open the picker by the latter."""
    assert cli.PROFILE_PANEL == panels.PROFILE == "profile"


def test_the_restart_does_not_resume_an_ephemeral_run(monkeypatch):
    """``--ephemeral`` and ``--resume`` exclude each other: an ephemeral run
    has nothing on disk, so the restart keeps the flag and drops the resume."""
    monkeypatch.setattr(sys, "argv", ["/usr/bin/coco", "chat", "--ephemeral"])

    assert cli._restart_argv("code", "s-42") == [
        "/usr/bin/coco",
        "chat",
        "--ephemeral",
        "-p",
        "code",
    ]
