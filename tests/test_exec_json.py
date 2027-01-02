"""``coco exec --json``: one prompt, one turn, NDJSON envelopes on stdout."""

import json
from collections.abc import Sequence
from typing import Any, ClassVar

import pytest
import typer
from coco.agent import cli as agent_cli
from coco.agent.cli import register
from coco.api.errors import RATE_LIMITED, ProviderError
from coco.api.models import Message, ToolCall
from coco.api.provider import Delta, DeltaKind, DeltaSink, FacadePlugin, Model, ModelSpec
from coco.api.tools import Tool
from coco.core.paths import config_file
from coco.core.yaml import write_yaml
from typer.testing import CliRunner

pytestmark = pytest.mark.anyio

runner = CliRunner()


def _config(model_type: str = "echo", *, loop: dict[str, Any] | None = None) -> dict[str, Any]:
    config: dict[str, Any] = {
        "provider": {
            "local": {
                "type": model_type,
                "model": {"fast": {"id": "wire-fast", "params": {"max_tokens": 64}}},
            }
        }
    }
    if loop is not None:
        config["agent-loop"] = loop
    return config


def _run(coco_home, monkeypatch, *args: str, input: str = ""):
    monkeypatch.setenv("COCO_DATA_HOME", str(coco_home / "data"))
    app = typer.Typer()
    register(app)
    return runner.invoke(app, ["exec", *args], input=input)


def _lines(result) -> list[dict[str, Any]]:
    """Every stdout line parses as one JSON object carrying the envelope version."""
    parsed = [json.loads(line) for line in result.stdout.splitlines()]
    assert all(isinstance(line, dict) and line["v"] == 1 for line in parsed)
    return parsed


def test_exec_json_streams_envelopes_and_ends_with_result(coco_home, monkeypatch):
    """One prompt -> one turn -> exit: every stdout line is a JSON envelope in
    delivery order, the streamed reply reaches `assistant.delta` and
    `assistant.finished`, and the final `exec.result` reports ok and the session."""
    write_yaml(config_file(), _config())
    result = _run(
        coco_home, monkeypatch, "--json", "-p", "echo", "--model", "local/fast", "say hi"
    )

    assert result.exit_code == 0, result.stderr
    lines = _lines(result)
    events, final = lines[:-1], lines[-1]
    assert [line["type"] for line in events] == [
        "turn.started",
        "assistant.delta",
        "assistant.finished",
        "turn.finished",
    ]
    assert [line["kind"] for line in events] == [line["type"] for line in events]
    assert [line["seq"] for line in events] == sorted(line["seq"] for line in events)
    assert events[1]["data"] == {"text": "echo: say hi"}
    assert events[2]["data"]["reply"] == "echo: say hi"
    assert events[3]["data"] == {"reply": "echo: say hi"}

    assert final["type"] == "exec.result"
    assert final["ok"] is True
    assert final["exit_code"] == 0
    assert final["reply"] == "echo: say hi"
    assert final["session"]
    assert events[0]["data"]["session"] == final["session"]
    assert list((coco_home / "data" / "sessions" / "sessions").glob(f"{final['session']}.jsonl"))


class _ToolModel(FacadePlugin, Model):
    """Calls the read-only `glob` tool once, then answers."""

    provides = ((Model, "exec-tool-model"),)
    calls: ClassVar[int] = 0

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        type(self).calls += 1
        if type(self).calls == 1:
            if on_delta is not None:
                on_delta(Delta(kind=DeltaKind.TEXT, text="looking"))
            return Message.agent(
                "", tool_calls=(ToolCall(id="t1", name="glob", arguments='{"pattern": "*.yaml"}'),)
            )
        if on_delta is not None:
            on_delta(Delta(kind=DeltaKind.TEXT, text="done"))
        return Message.agent("done")


def test_exec_json_emits_tool_started_and_finished(coco_home, monkeypatch):
    """A tool call round emits `tool.started` then `tool.finished` between the
    model calls, each carrying the call's id and tool name."""
    _ToolModel.calls = 0
    installed = dict(agent_cli.discovery.plugins())
    installed["exec-tool-model"] = agent_cli.Discovered(
        key="exec-tool-model", cls=_ToolModel, dist="test"
    )
    monkeypatch.setattr(agent_cli.discovery, "plugins", lambda: installed)
    write_yaml(config_file(), _config("exec-tool-model"))
    result = _run(
        coco_home, monkeypatch, "--json", "-p", "echo", "--model", "local/fast", "list files"
    )

    assert result.exit_code == 0, result.stderr
    lines = _lines(result)
    types = [line["type"] for line in lines[:-1]]
    assert types.index("tool.started") < types.index("tool.finished")
    started = next(line for line in lines if line["type"] == "tool.started")
    finished = next(line for line in lines if line["type"] == "tool.finished")
    assert started["data"]["tool"] == "glob"
    assert started["data"]["call"] == "t1"
    assert finished["data"]["tool"] == "glob"
    assert finished["data"]["call"] == "t1"
    assert lines[-1]["type"] == "exec.result"
    assert lines[-1]["ok"] is True
    assert lines[-1]["reply"] == "done"


class _QuotaModel(FacadePlugin, Model):
    """Every call refuses for quota."""

    provides = ((Model, "exec-quota-model"),)

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        raise ProviderError("local: 429 quota exhausted", status=429, reason=RATE_LIMITED)


def test_exec_json_quota_failure_exits_75_with_failed_result(coco_home, monkeypatch):
    """A provider quota refusal exits 75; the stream's `turn.finished` carries
    the existing `rate_limited` error category and `exec.result` is not ok."""
    installed = dict(agent_cli.discovery.plugins())
    installed["exec-quota-model"] = agent_cli.Discovered(
        key="exec-quota-model", cls=_QuotaModel, dist="test"
    )
    monkeypatch.setattr(agent_cli.discovery, "plugins", lambda: installed)
    write_yaml(config_file(), _config("exec-quota-model", loop={"rate_limit_retries": 0}))
    result = _run(
        coco_home, monkeypatch, "--json", "-p", "echo", "--model", "local/fast", "say hi"
    )

    assert result.exit_code == 75
    lines = _lines(result)
    turn_finished = next(line for line in lines if line["type"] == "turn.finished")
    assert turn_finished["data"] == {"reply": "", "error": "rate_limited"}
    final = lines[-1]
    assert final["type"] == "exec.result"
    assert final["ok"] is False
    assert final["exit_code"] == 75
    assert final["error"]["category"] == "rate_limited"
    assert "quota exhausted" in final["error"]["text"]


def test_exec_json_ephemeral_writes_no_session_file(coco_home, monkeypatch):
    """`--ephemeral` keeps the session in memory: the turn runs, the result
    reports the placeholder session id, and nothing lands on disk."""
    write_yaml(config_file(), _config())
    result = _run(
        coco_home,
        monkeypatch,
        "--json",
        "--ephemeral",
        "-p",
        "echo",
        "--model",
        "local/fast",
        "say hi",
    )

    assert result.exit_code == 0, result.stderr
    final = _lines(result)[-1]
    assert final["ok"] is True
    assert final["session"] == "cli"
    assert not list((coco_home / "data" / "sessions" / "sessions").glob("*.jsonl"))


def test_exec_refuses_without_json(coco_home, monkeypatch):
    """The first cut is `--json` only: without it the command fails with a
    usage error and runs no turn."""
    write_yaml(config_file(), _config())
    result = _run(coco_home, monkeypatch, "-p", "echo", "--model", "local/fast", "say hi")

    assert result.exit_code == 2
    assert "--json" in result.stderr
    assert result.stdout == ""
