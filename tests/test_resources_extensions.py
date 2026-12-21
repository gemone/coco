"""Extension plugins on the resource layer: Skill resources and Notice/StatusItem.

Covers the declaration and controller of the ``Skill`` kind in ``coco-skill``
and the status/report migration of the workflow extensions: each plugin
contributes generic ``core/StatusItem`` / ``core/Notice`` resources through
the resource API, keeps its own domain storage authoritative, and projects the
same views for every front.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.errors import ActionRejected
from coco.api.hooks import TurnSnapshot
from coco.api.models import EventKind, Message, Session, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import Model, ModelSpec
from coco.api.resources import (
    ProjectionContext,
    ResourceIntent,
    project,
)
from coco.api.ui import UiCapabilities
from coco.core.bus import EventBus
from coco.core.discovery import PluginSource
from coco.core.resolve import solve
from coco.core.resources.definitions import load_plugin_resources
from coco.auto_learning import AutoLearning
from coco.auto_learning.records import Record
from coco.auto_review import AutoReview
from coco.instruction import Instructions
from coco.monitor import MonitorModel
from coco.skill import Skills
from coco.trace import Trace
from coco.work_guard import WorkGuard

from conftest import TEST_PROFILE, assembly, entry

pytestmark = pytest.mark.anyio


def skill_md(description: str = "USEFUL", body: str = "BODY") -> str:
    return f"---\ndescription: {description}\n---\n{body}\n"


def write_skill(root: Path, name: str, text: str) -> Path:
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def project_skills(tmp_path: Path) -> Path:
    return tmp_path / ".agents" / "skills"


def resource_of(ctx: Any, kind: str, name: str) -> Any:
    items, _ = ctx.list_resources(kind=kind)
    return next((item for item in items if item.metadata.name == name), None)


async def wait_for(predicate: Any, *, timeout: float = 1.5) -> Any:
    for _ in range(int(timeout / 0.01)):
        value = predicate()
        if value:
            return value
        await anyio.sleep(0.01)
    raise AssertionError("condition did not become true in time")


@asynccontextmanager
async def plugin_context(
    cls: type[Plugin], key: str, *, config: AppConfig | None = None, bus: EventBus | None = None
) -> AsyncIterator[Any]:
    found = {key: entry(key, cls, dist=f"coco-{key}", version="0.1.0")}
    app = config or AppConfig(plugin_config={key: {}})
    plan = solve(list(found), found, app, TEST_PROFILE)
    async with assembly(plan, config=app, bus=bus) as (ctx, asm):
        await asm.setup_all()
        yield ctx


def status_item(ctx: Any, name: str) -> Any:
    return resource_of(ctx, "core/StatusItem", name)


def notices_from(ctx: Any, source: str) -> list[Any]:
    items, _ = ctx.list_resources(kind="core/Notice")
    return [
        item
        for item in items
        if item.spec.get("source") == source and not item.spec.get("dismissed")
    ]


# --- Skill definition and controller ---------------------------------------


def test_skill_definition_declares_the_catalog_kind() -> None:
    """The shipped package declares ``Skill``: assembly/ephemeral, the six
    projection fields, an overlay list view and the load/check actions."""
    dist_version = distribution_version("coco-skill")
    pyproject = tomllib.loads(
        Path("packages/coco-skill/pyproject.toml").read_text(encoding="utf-8")
    )
    assert dist_version == pyproject["project"]["version"]
    loaded = load_plugin_resources(
        PluginSource(
            key="skill",
            cls=Skills,
            dist="coco-skill",
            version=dist_version,
        )
    )
    definition = next(item for item in loaded.definitions if item.kind == "Skill")

    assert definition.type == "skill/Skill"
    assert definition.version == dist_version
    assert (definition.scope, definition.retention) == ("assembly", "ephemeral")
    assert [field.name for field in definition.schema.spec] == [
        "name",
        "description",
        "path",
        "source_dir",
        "warnings",
        "unchecked",
    ]
    assert [field.name for field in definition.schema.status] == [
        "name",
        "description",
        "path",
        "source_dir",
        "warnings",
        "unchecked",
    ]
    view = definition.view("list")
    assert view is not None
    assert (view.surface, view.component) == ("overlay", "list")
    assert view.config["row_action"] == "load"
    assert view.config["kind_actions"] == ("check",)
    load = definition.action("load")
    check = definition.action("check")
    assert load is not None and check is not None
    assert load.kind_level is False
    assert check.kind_level is True
    assert [field.name for field in load.input] == ["arguments"]
    assert load.input[0].type == "text"


@asynccontextmanager
async def skill_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **section: object
) -> AsyncIterator[Any]:
    monkeypatch.chdir(tmp_path)
    found = {"skill": entry("skill", Skills, dist="coco-skill", version="0.1.0")}
    app = AppConfig(plugin_config={"skill": dict(section)})
    plan = solve(list(found), found, app, TEST_PROFILE)
    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        yield ctx


async def command(ctx: Any, name: str, arguments: str = "") -> str | None:
    commands = {item.name: item for batch in ctx.hook.commands() for item in batch}
    return await commands[name].run(ctx, arguments)


async def test_skill_plugin_projects_catalog_and_serves_resource_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coco_home: Path
) -> None:
    path = write_skill(
        project_skills(tmp_path), "pdf", skill_md("PDF THINGS", "Use $ARGUMENTS.")
    )

    async with skill_context(tmp_path, monkeypatch) as ctx:
        definition = ctx.resource_definition("skill/Skill")
        assert definition is not None
        created = await wait_for(lambda: resource_of(ctx, "skill/Skill", "pdf"))
        assert created.spec["name"] == "pdf"
        assert created.spec["description"] == "PDF THINGS"
        assert created.metadata.schema_version == "0.1.0"
        assert created.metadata.schema_hash == definition.schema_hash
        assert created.spec["path"] == str(path)
        assert created.spec["source_dir"] == str(path.parent)
        assert list(created.spec["warnings"]) == []
        assert created.spec["unchecked"] is True
        settled = await wait_for(
            lambda: (
                item
                if (item := resource_of(ctx, "skill/Skill", "pdf")) is not None
                and dict(item.status) == dict(item.spec)
                else None
            )
        )
        assert settled.metadata.name == "pdf"

        caps = UiCapabilities(front="tui", nodes=frozenset({"text"}))
        views = project(definition, [settled], caps, ProjectionContext())
        list_view = next(view for view in views if view.view == "list")
        assert (list_view.kind, list_view.surface, list_view.component) == (
            "skill/Skill",
            "overlay",
            "list",
        )
        row = list_view.data["rows"][0]
        assert row["values"]["name"] == "pdf"
        assert row["values"]["description"] == "PDF THINGS"
        assert row["values"]["source"] == str(path.parent)
        assert list_view.data["row_action"]["name"] == "load"
        assert [item["name"] for item in list_view.data["kind_actions"]] == ["check"]

        loaded = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="skill/Skill",
                action="load",
                name="pdf",
                args={"arguments": "topics"},
            )
        )
        assert loaded.ok is True
        assert "pdf" in loaded.notice
        fragments = ctx.hook.system_context(
            root=tmp_path, session=Session(id="s"), spec=ModelSpec(id="wire")
        )
        fragment = "\n".join(fragments)
        assert "[skill pdf]" in fragment
        assert "Use topics." in fragment

        checked = await ctx.apply_resource_intent(
            ResourceIntent(op="action", kind="skill/Skill", action="check")
        )
        assert checked.ok is True
        assert "not judged" in checked.notice

        rejected = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="skill/Skill",
                action="load",
                name="pdf",
                args={"arguments": 3},
            )
        )
        assert rejected.ok is False
        assert "arguments" in rejected.error
        unknown = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action", kind="skill/Skill", action="nope", name="pdf"
            )
        )
        assert unknown.ok is False
        assert "unknown action" in unknown.error


async def test_skill_warnings_and_unchecked_follow_the_rubric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coco_home: Path
) -> None:
    body = "A calm process with words and nothing else. " * 8
    write_skill(project_skills(tmp_path), "thin", skill_md("THIN", body))

    async with skill_context(tmp_path, monkeypatch) as ctx:
        created = await wait_for(lambda: resource_of(ctx, "skill/Skill", "thin"))
        assert created.spec["unchecked"] is False
        assert list(created.spec["warnings"])
        assert any("remedy" in warning for warning in created.spec["warnings"])


async def test_skill_catalog_refreshes_when_a_new_skill_appears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coco_home: Path
) -> None:
    write_skill(project_skills(tmp_path), "pdf", skill_md("PDF THINGS"))

    async with skill_context(tmp_path, monkeypatch) as ctx:
        await wait_for(lambda: resource_of(ctx, "skill/Skill", "pdf"))
        write_skill(project_skills(tmp_path), "tdd", skill_md("TESTS FIRST"))
        await command(ctx, "skills")
        added = await wait_for(lambda: resource_of(ctx, "skill/Skill", "tdd"))
        assert added.spec["description"] == "TESTS FIRST"
        assert added.spec["unchecked"] is True


# --- generic surface projection --------------------------------------------


def test_status_item_and_notice_project_identically_in_every_front() -> None:
    """StatusItem and Notice views are data: TUI and GUI capabilities project
    the same labels, values and surfaces."""
    from coco.core.resources.definitions import builtin_definitions
    from coco.api.resources import ObjectMeta, Resource

    tui = UiCapabilities(front="tui", nodes=frozenset({"text"}))
    gui = UiCapabilities(
        front="gui",
        nodes=frozenset({"text", "markdown", "code", "diff", "image"}),
        mouse=True,
        modal=True,
    )
    definitions = {item.kind: item for item in builtin_definitions()}
    item = Resource(
        kind="core/StatusItem",
        metadata=ObjectMeta(namespace="", name="auto-review"),
        spec={
            "id": "auto-review",
            "label": "auto-review",
            "value": "on",
            "tone": "accent",
            "slot": "badge",
            "order": 10,
        },
        status={
            "id": "auto-review",
            "label": "auto-review",
            "value": "on",
            "tone": "accent",
            "slot": "badge",
            "order": 10,
        },
    )
    status_tui = project(definitions["StatusItem"], [item], tui, ProjectionContext())
    status_gui = project(definitions["StatusItem"], [item], gui, ProjectionContext())
    assert [(v.view, v.surface, v.component, dict(v.data)) for v in status_tui] == [
        (v.view, v.surface, v.component, dict(v.data)) for v in status_gui
    ]
    status = next(view for view in status_tui if view.view == "status")
    assert status.surface == "status"
    assert status.data["label"] == "auto-review"
    assert status.data["value"] == "on"
    assert status.data["tone"] == "accent"
    assert status.data["slot"] == "badge"
    assert status.data["order"] == 10

    notice = Resource(
        kind="core/Notice",
        metadata=ObjectMeta(namespace="", name="n1"),
        spec={
            "tone": "error",
            "text": "auto-review deny run_command: nope",
            "source": "auto-review",
            "session": None,
            "placement": "inline",
            "dismissed": False,
        },
        status={
            "tone": "error",
            "text": "auto-review deny run_command: nope",
            "source": "auto-review",
            "session": None,
            "placement": "inline",
            "dismissed": False,
        },
    )
    notice_tui = project(definitions["Notice"], [notice], tui, ProjectionContext())
    notice_gui = project(definitions["Notice"], [notice], gui, ProjectionContext())
    assert [(v.view, v.surface, dict(v.data)) for v in notice_tui] == [
        (v.view, v.surface, dict(v.data)) for v in notice_gui
    ]
    inline = next(view for view in notice_tui if view.view == "inline")
    assert inline.surface == "inline"
    assert inline.data["headline"] == notice.spec["text"]
    assert inline.data["meta"] == "auto-review"
    inbox = next(view for view in notice_tui if view.view == "inbox")
    assert inbox.surface == "inbox"
    assert inbox.data["title"] == notice.spec["text"]


# --- auto-review: StatusItem badge and deny/ask Notices ---------------------


class _StubTool:
    name = "run_command"
    description = "runs a command"
    read_only = False
    parameters: Mapping[str, Any] = {}

    async def run(self, arguments: Mapping[str, Any]) -> str:
        return ""


async def test_auto_review_publishes_its_badge_and_deny_notice(
    coco_home: Path,
) -> None:
    async with plugin_context(
        AutoReview,
        "auto-review",
        config=AppConfig(plugin_config={"auto-review": {}}),
    ) as ctx:
        badge = await wait_for(lambda: status_item(ctx, "auto-review"))
        assert badge.spec["value"] == "on"
        assert badge.spec["tone"] == "accent"
        assert badge.spec["slot"] == "badge"

        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="run_command", arguments='{"command": "rm -rf /"}'),
            tool=_StubTool(),
            arguments={"command": "git push --force origin main"},
            model=object(),
            spec=ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]
        assert verdict.verdict == "deny"
        notice = await wait_for(
            lambda: next(iter(notices_from(ctx, "auto-review")), None)
        )
        assert notice.spec["tone"] == "error"
        assert "deny" in notice.spec["text"]
        assert "run_command" in notice.spec["text"]
        assert notice.spec["placement"] == "inline"

        definition = ctx.resource_definition("core/Notice")
        views = project(
            definition,
            [notice],
            UiCapabilities(front="tui"),
            ProjectionContext(),
        )
        inline = next(view for view in views if view.view == "inline")
        assert inline.data["headline"] == notice.spec["text"]


async def test_a_disabled_auto_review_reports_off(coco_home: Path) -> None:
    async with plugin_context(
        AutoReview,
        "auto-review",
        config=AppConfig(plugin_config={"auto-review": {"enabled": False}}),
    ) as ctx:
        badge = await wait_for(lambda: status_item(ctx, "auto-review"))
        assert badge.spec["value"] == "off"
        assert badge.spec["tone"] == "muted"


# --- work-guard: StatusItem; instruction: StatusItem ------------------------


async def test_work_guard_publishes_its_status_item(coco_home: Path) -> None:
    async with plugin_context(WorkGuard, "work-guard") as ctx:
        badge = await wait_for(lambda: status_item(ctx, "work-guard"))
        assert badge.spec["label"] == "work-guard"
        assert badge.spec["value"] == "on"
        assert badge.spec["tone"] == "accent"
        snapshot = TurnSnapshot(
            rounds=1,
            model_calls=2,
            tool_calls=1,
            max_rounds=100,
            elapsed_seconds=0.0,
            nudged=False,
            no_progress_streak=2,
            max_repeat=1,
            background_running=0,
            observations=(),
        )
        results = ctx.hook.turn_guard(snapshot=snapshot)
        assert results and results[0].action == "nudge"


async def test_instruction_publishes_its_status_item(coco_home: Path) -> None:
    async with plugin_context(Instructions, "instruction", bus=EventBus()) as ctx:
        badge = await wait_for(lambda: status_item(ctx, "instruction"))
        assert badge.spec["label"] == "instruction"
        assert badge.spec["value"] == "on"
        assert badge.spec["slot"] == "badge"


# --- auto-learning: StatusItem, failure Notice, domain storage authority ----


class _ScriptedModel(Plugin):
    provides = ((Model, "fake"),)

    def __init__(self, *steps: Message | BaseException) -> None:
        self._steps = list(steps)
        self.calls = 0

    async def setup(self, ctx: Any) -> None:
        ctx.provide(Model, "fake", self)

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        self.calls += 1
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


async def test_auto_learning_publishes_status_and_failure_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coco_home: Path
) -> None:
    monkeypatch.delenv("COCO_AUTO_LEARNING", raising=False)
    root = tmp_path / ".agents" / "coco"
    app = AppConfig(
        plugin_config={
            "auto-learning": {
                "root": str(root),
                "capture_session": False,
                "startup_delay_seconds": 0,
                "summarize": {
                    "on_start": False,
                    "model": "fake-1",
                    "type": "fake",
                    "min_interval_seconds": 0,
                },
            },
            "fake-model": {},
        }
    )
    found = {
        "auto-learning": entry("auto-learning", AutoLearning),
        "fake-model": entry("fake-model", _ScriptedModel),
    }
    plan = solve(list(found), found, app, TEST_PROFILE)
    async with assembly(plan, config=app) as (ctx, _asm):
        inner = _ScriptedModel(RuntimeError("boom"))
        with ctx.installing("fake-model"):
            await inner.setup(ctx)
        plugin = AutoLearning()
        with ctx.installing("auto-learning"):
            await plugin.setup(ctx)

        badge = await wait_for(lambda: status_item(ctx, "auto-learning"))
        assert badge.spec["value"] == "on"
        assert badge.spec["tone"] == "accent"

        assert plugin._store is not None
        plugin._store.append(
            [Record(source="session", session="s", role="user", text="use uv", ts=1.0)]
        )
        report = await plugin._guarded("startup", force=True)
        assert "boom" in str(report["problem"])
        notice = await wait_for(
            lambda: next(iter(notices_from(ctx, "auto-learning")), None)
        )
        assert notice.spec["tone"] == "error"
        assert "startup failed" in notice.spec["text"]
        assert "boom" in notice.spec["text"]
        # Memory stays in its own store: the resource layer carries no body.
        items, _ = ctx.list_resources(kind=None)
        assert items and all(item.kind.startswith("core/") for item in items)


# --- monitor: StatusItem and direction Notice -------------------------------


async def test_monitor_publishes_status_and_direction_notice(coco_home: Path) -> None:
    give_up = Message.agent("The task is not complete: nothing written.")
    app = AppConfig(
        plugin_config={"monitor": {"inner": "fake"}, "fake-inner": {}}
    )
    found = {
        "monitor": entry("monitor", MonitorModel),
        "fake-inner": entry("fake-inner", _ScriptedModel),
    }
    plan = solve(list(found), found, app, TEST_PROFILE)
    async with assembly(plan, config=app) as (ctx, _asm):
        inner = _ScriptedModel(
            give_up,
            Message.agent("CONTINUE: write /app/out.json"),
            Message.agent("done"),
        )
        with ctx.installing("fake-inner"):
            await inner.setup(ctx)
        monitor = MonitorModel()
        with ctx.installing("monitor"):
            await monitor.setup(ctx)

        badge = await wait_for(lambda: status_item(ctx, "monitor"))
        assert badge.spec["value"] == "on"
        assert badge.spec["tone"] == "accent"

        reply = await monitor.complete(
            [Message.human("build the file")],
            spec=ModelSpec(id="wire"),
            tools=(object(),),
        )
        assert reply.text == "done"
        notice = await wait_for(lambda: next(iter(notices_from(ctx, "monitor")), None))
        assert notice.spec["tone"] == "info"
        assert "write /app/out.json" in notice.spec["text"]
        assert notice.spec["source"] == "monitor"


async def test_monitor_failure_publishes_a_warning_notice(coco_home: Path) -> None:
    give_up = Message.agent("The task is not complete: nothing written.")
    app = AppConfig(
        plugin_config={"monitor": {"inner": "fake"}, "fake-inner": {}}
    )
    found = {
        "monitor": entry("monitor", MonitorModel),
        "fake-inner": entry("fake-inner", _ScriptedModel),
    }
    plan = solve(list(found), found, app, TEST_PROFILE)
    async with assembly(plan, config=app) as (ctx, _asm):
        inner = _ScriptedModel(give_up, RuntimeError("gateway down"))
        with ctx.installing("fake-inner"):
            await inner.setup(ctx)
        monitor = MonitorModel()
        with ctx.installing("monitor"):
            await monitor.setup(ctx)
        reply = await monitor.complete(
            [Message.human("build the file")],
            spec=ModelSpec(id="wire"),
            tools=(object(),),
        )
        assert reply is give_up
        notice = await wait_for(lambda: next(iter(notices_from(ctx, "monitor")), None))
        assert notice.spec["tone"] == "warning"
        assert "failed" in notice.spec["text"]


# --- trace: resource events reach the JSONL trace ---------------------------


async def test_trace_records_resource_events(coco_home: Path) -> None:
    path = coco_home / "events.jsonl"
    bus = EventBus()
    config = AppConfig(plugin_config={"Trace": {"path": str(path)}})
    async with plugin_context(Trace, "Trace", config=config, bus=bus) as ctx:
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="create",
                kind="core/Notice",
                name="n1",
                spec={
                    "tone": "info",
                    "text": "hello",
                    "source": "test",
                    "session": None,
                    "placement": "inline",
                    "dismissed": False,
                },
            )
        )
        assert reply.ok is True
        await bus.drain()
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    kinds = [item["kind"] for item in records]
    assert EventKind.RESOURCE_ADDED.value in kinds
    assert EventKind.RESOURCE_MODIFIED.value in kinds
    assert all(
        item["detail"]["kind"] == "core/Notice"
        for item in records
        if item["detail"] and "kind" in item["detail"]
    )
