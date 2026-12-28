"""Catalog resources: Model, Provider, Profile and Command definitions, actions and projection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import anyio
import pytest
from conftest import TEST_PROFILE, assembly, entry

from coco.agent import state
from coco.agent.capabilities import ResourceFront
from coco.agent.commands import RUNTIME_COMMANDS
from coco.agent.loop import AgentLoop
from coco.agent.resources.catalog import (
    COMMAND_INVOKE,
    MODEL_SELECTED,
    PROFILE_SELECTED,
)
from coco.api.assembly import PluginSource
from coco.api.commands import CommandPlugin
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.api.models import Event
from coco.api.plugin import Plugin
from coco.agent.presentation import ProjectionContext, project
from coco.agent.tui_presentation import TUI_MANIFEST
from coco.api.resources import (
    ObjectMeta,
    Resource,
    ResourceDefinition,
    ResourceEvent,
    ResourceIntent,
)
from coco.core.bus import EventBus
from coco.core.config import load, plugin_tables
from coco.core import registry
from coco.core.paths import config_file
from coco.core.resolve import solve
from coco.core.resources.definitions import load_plugin_resources
from coco.core.yaml import read_yaml, write_yaml

pytestmark = pytest.mark.anyio


@pytest.fixture
def homes(tmp_path, monkeypatch):
    for name, key in (
        ("config", "COCO_CONFIG_HOME"),
        ("state", "COCO_STATE_HOME"),
        ("data", "COCO_DATA_HOME"),
    ):
        path = tmp_path / name
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    return tmp_path


async def wait_until(predicate: Any, *, timeout: float = 3.0) -> Any:
    with anyio.fail_after(timeout):
        while True:
            value = predicate()
            if value:
                return value
            await anyio.sleep(0.01)


def write_provider_config(
    *,
    provider: str = "local",
    type_name: str = "echo",
    model: str = "fast",
    model_id: str = "echo-1",
    params: Mapping[str, Any] | None = None,
    secret: str = "",
) -> None:
    table: dict[str, Any] = {
        "type": type_name,
        "model": {
            model: {
                "id": model_id,
                **({"params": dict(params)} if params else {}),
            }
        },
    }
    if secret:
        table["secret"] = secret
    path = config_file()
    raw = read_yaml(path, what="configuration")
    raw.setdefault("provider", {})[provider] = table
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(path, raw)


def catalog_definitions() -> dict[str, ResourceDefinition]:
    loaded = load_plugin_resources(
        PluginSource(key="agent-loop", cls=AgentLoop, version="0.1.0")
    )
    return {definition.kind: definition for definition in loaded.definitions}


def test_catalog_definitions_match_the_prd_table():
    defs = catalog_definitions()
    for kind in ("Model", "Provider", "Profile", "Command"):
        definition = defs[kind]
        assert (definition.scope, definition.retention) == ("assembly", "ephemeral")
        assert not hasattr(definition, "views")
        assert any(
            view.surface == "overlay"
            for view in TUI_MANIFEST.views_for(definition.type)
        )
    model = defs["Model"]
    assert {
        "provider",
        "name",
        "wire_id",
        "type",
        "params",
        "meta",
    } <= {field.name for field in model.schema.spec}
    assert any(
        view.surface == "status"
        for view in TUI_MANIFEST.views_for(model.type)
    )
    assert {action.name for action in model.actions} == {"select", "set-effort"}
    select = model.action("select")
    assert select is not None
    assert [field.name for field in select.input] == ["session"]
    effort = model.action("set-effort")
    assert effort is not None
    assert [field.name for field in effort.input] == ["level"]
    assert effort.input[0].required
    provider = defs["Provider"]
    assert {
        "name",
        "type",
        "url",
        "secret_name",
        "timeout",
        "extra_body",
        "models",
        "layer",
    } <= {field.name for field in provider.schema.spec}
    assert "secret" not in {field.name for field in provider.schema.spec}
    assert {action.name for action in provider.actions} == {
        "add-model",
        "add-provider",
    }
    add_provider = provider.action("add-provider")
    assert add_provider is not None and add_provider.kind_level
    assert {field.name for field in add_provider.input} == {
        "provider",
        "type",
        "url",
        "secret",
        "name",
        "model",
        "params",
    }
    profile = defs["Profile"]
    assert {"name", "summary"} <= {
        field.name for field in profile.schema.spec
    }
    assert [field.name for field in profile.schema.status] == ["current"]
    assert {action.name for action in profile.actions} == {"select"}
    command = defs["Command"]
    assert {"name", "summary", "source"} <= {
        field.name for field in command.schema.spec
    }
    invoke = command.action("invoke")
    assert invoke is not None and [field.name for field in invoke.input] == [
        "arguments"
    ]


def test_catalog_views_project_deterministically():
    defs = catalog_definitions()
    model = Resource(
        kind=defs["Model"].type,
        metadata=ObjectMeta(namespace="", name="local/fast", resource_version=3),
        spec={
            "provider": "local",
            "name": "fast",
            "wire_id": "echo-1",
            "label": "local / fast (echo-1)",
            "type": "echo",
            "params": {"max_tokens": 64},
            "meta": {},
        },
    )
    context = ProjectionContext(session="s1", model="local/fast", profile="default")
    tui = project(TUI_MANIFEST, defs["Model"], [model], context)
    by_surface = {view.surface: view for view in tui}
    assert by_surface["overlay"].component == "list"
    row = by_surface["overlay"].data["rows"][0]
    assert row["values"]["model"] == "local / fast (echo-1)"
    assert row["values"]["provider"] == "local"
    assert by_surface["status"].data["value"] == "local / fast (echo-1)"

    profiles = [
        Resource(
            kind=defs["Profile"].type,
            metadata=ObjectMeta(name="default", resource_version=1),
            spec={"name": "default", "summary": "tools, agent-loop"},
            status={"current": False},
        ),
        Resource(
            kind=defs["Profile"].type,
            metadata=ObjectMeta(name="code", resource_version=1),
            spec={"name": "code", "summary": "tools"},
            status={"current": True},
        ),
    ]
    projected = project(
        TUI_MANIFEST,
        defs["Profile"],
        profiles,
        ProjectionContext(profile="code"),
    )[0]
    rows = projected.data["rows"]
    assert [row["name"] for row in rows] == ["code", "default"]
    assert {row["name"]: row["current"] for row in rows} == {
        "code": True,
        "default": False,
    }




class ExtraCommand:
    name = "demo"
    summary = "run the demo command"

    async def run(self, ctx: Context, arguments: str) -> str:
        del ctx
        return f"demo:{arguments}"


class ExtraCommands(CommandPlugin):
    provides = ()

    @hookimpl
    def commands(self) -> tuple[ExtraCommand, ...]:
        return (ExtraCommand(),)


class ResourceFrontMarker(Plugin):
    provides = ((ResourceFront, "ui"),)

    async def setup(self, ctx: Context) -> None:
        ctx.provide(ResourceFront, "ui", self)


def audit_plugin(seen: list[Event]) -> type[Plugin]:
    class Audit(Plugin):
        provides = ()

        async def setup(self, ctx: Context) -> None:
            async def handler(event: Event) -> None:
                seen.append(event)

            ctx.subscribe(handler, name="audit")

    return Audit


def _solved(
    profile: str = TEST_PROFILE,
    *,
    found: Mapping[str, Any] | None = None,
):
    """The loaded config and the plan for ``profile`` with its merged tables."""
    if found is None:
        found = {
            "extra-commands": entry("extra-commands", ExtraCommands),
            "resource-front": entry("resource-front", ResourceFrontMarker),
            "agent-loop": entry("agent-loop", AgentLoop),
        }
    app = load()
    carried = registry.profile(profile, registry.profile_files(app)).carried
    plan = solve(
        list(found),
        found,
        app,
        profile,
        plugin_config=plugin_tables(app, carried, profile),
    )
    return plan, app


async def _catalog_assembly(
    *,
    extra: tuple[tuple[str, type], ...] = (),
    bus: EventBus | None = None,
):
    found = {
        "extra-commands": entry("extra-commands", ExtraCommands),
        "resource-front": entry("resource-front", ResourceFrontMarker),
        "agent-loop": entry("agent-loop", AgentLoop),
        **{key: entry(key, cls) for key, cls in extra},
    }
    plan, app = _solved(found=found)
    return plan, app, bus


async def test_catalog_resources_project_config_and_commands(homes):
    write_provider_config(secret="my_key")
    write_yaml(homes / "config" / "credentials.yaml", {"my_key": "super-secret"})
    plan, app, _ = await _catalog_assembly()
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()

        models = await wait_until(
            lambda: list(ctx.list_resources("agent-loop/Model")[0]) or None
        )
        assert [resource.metadata.name for resource in models] == ["local/fast"]
        model = models[0]
        assert model.spec["provider"] == "local"
        assert model.spec["name"] == "fast"
        assert model.spec["wire_id"] == "echo-1"
        assert model.spec["type"] == "echo"
        assert model.spec["params"] == {}
        assert model.spec["meta"] == {}

        providers = ctx.list_resources("agent-loop/Provider")[0]
        assert [resource.metadata.name for resource in providers] == ["local"]
        provider = providers[0]
        assert provider.spec["name"] == "local"
        assert provider.spec["type"] == "echo"
        assert provider.spec["secret_name"] == "my_key"
        assert provider.spec["layer"] == "user"
        assert provider.spec["models"] == [
            {"name": "fast", "id": "echo-1", "params": {}, "meta": {}}
        ]
        assert "super-secret" not in str(dict(provider.spec))
        assert "super-secret" not in str(dict(model.spec))

        profiles = await wait_until(
            lambda: list(ctx.list_resources("agent-loop/Profile")[0]) or None
        )
        by_name = {resource.metadata.name: resource for resource in profiles}
        assert "default" in by_name
        await wait_until(
            lambda: ctx.resources.get(
                "agent-loop/Profile",
                by_name["default"].metadata.namespace,
                "default",
            ).status["current"]
            is True
        )
        assert ctx.list_resources("agent-loop/Profile")[0][0].status.keys() == {
            "current"
        }

        commands = {
            resource.metadata.name: resource.spec
            for resource in ctx.list_resources("agent-loop/Command")[0]
        }
        for name, summary in RUNTIME_COMMANDS:
            assert commands[name]["source"] == "runtime"
            assert commands[name]["summary"] == summary
        assert commands["demo"] == {
            "name": "demo",
            "summary": "run the demo command",
            "source": "plugin",
        }


async def test_model_select_and_set_effort_write_state_and_config(homes):
    write_provider_config()
    bus = EventBus()
    seen: list[Event] = []
    plan, app = _solved(
        found={
            "extra-commands": entry("extra-commands", ExtraCommands),
            "resource-front": entry("resource-front", ResourceFrontMarker),
            "agent-loop": entry("agent-loop", AgentLoop),
            "audit": entry("audit", audit_plugin(seen)),
        }
    )
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        model = await wait_until(
            lambda: (
                lambda items: items[0] if items else None
            )(ctx.list_resources("agent-loop/Model")[0])
        )
        namespace = model.metadata.namespace

        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Model",
                namespace=namespace,
                name="local/fast",
                action="select",
                args={"session": "s1"},
            )
        )
        assert reply.ok and reply.result == {"model": "local/fast", "selected": True}
        assert state.read_selection() == "local/fast"
        await bus.drain()
        events = [event for event in seen if event.kind == MODEL_SELECTED]
        assert events and events[-1].detail == {
            "selection": "local/fast",
            "session": "s1",
        }

        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Model",
                namespace=namespace,
                name="local/fast",
                action="set-effort",
                args={"level": "high"},
            )
        )
        assert reply.ok and reply.result == {"model": "local/fast", "reasoning_effort": "high"}
        raw = read_yaml(config_file(), what="configuration")
        assert raw["provider"]["local"]["model"]["fast"]["params"] == {
            "reasoning_effort": "high"
        }
        await wait_until(
            lambda: ctx.list_resources("agent-loop/Model")[0][0].spec["params"]
            == {"reasoning_effort": "high"}
        )
        clear = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Model",
                namespace=namespace,
                name="local/fast",
                action="set-effort",
                args={"level": "-"},
            )
        )
        assert clear.ok and clear.result["reasoning_effort"] == "unset"
        raw = read_yaml(config_file(), what="configuration")
        assert "params" not in raw["provider"]["local"]["model"]["fast"]
        # Schema rejects an empty level before the controller runs.
        bad = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Model",
                namespace=namespace,
                name="local/fast",
                action="set-effort",
                args={"level": ""},
            )
        )
        assert not bad.ok and "level" in bad.error
        unknown = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Model",
                namespace=namespace,
                name="local/fast",
                action="explode",
            )
        )
        assert not unknown.ok and "unknown action" in unknown.error


async def test_provider_add_model_and_add_provider_write_config(homes):
    write_provider_config()
    plan, app, _ = await _catalog_assembly()
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        provider = await wait_until(
            lambda: (
                lambda items: items[0] if items else None
            )(ctx.list_resources("agent-loop/Provider")[0])
        )
        namespace = provider.metadata.namespace

        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                namespace=namespace,
                name="local",
                action="add-model",
                args={
                    "name": "slow",
                    "model": "echo-2",
                    "params": "max_tokens=128, temperature=0.5",
                },
            )
        )
        assert reply.ok and reply.result["model"] == "local/slow"
        raw = read_yaml(config_file(), what="configuration")
        assert raw["provider"]["local"]["model"]["slow"] == {
            "id": "echo-2",
            "params": {"max_tokens": 128, "temperature": 0.5},
        }
        assert state.read_selection() == "local/slow"
        await wait_until(
            lambda: {resource.metadata.name for resource in ctx.list_resources("agent-loop/Model")[0]}
            == {"local/fast", "local/slow"}
        )
        await wait_until(
            lambda: len(ctx.list_resources("agent-loop/Provider")[0][0].spec["models"])
            == 2
        )

        # Invalid params, duplicates and unknown actions are readable errors.
        bad_params = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                namespace=namespace,
                name="local",
                action="add-model",
                args={"name": "third", "model": "echo-3", "params": "oops"},
            )
        )
        assert not bad_params.ok and "params:" in bad_params.error
        duplicate = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                namespace=namespace,
                name="local",
                action="add-model",
                args={"name": "fast", "model": "echo-9"},
            )
        )
        assert not duplicate.ok and "already exists" in duplicate.error
        missing_field = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                namespace=namespace,
                name="local",
                action="add-model",
                args={"name": "onlyname"},
            )
        )
        assert not missing_field.ok and "model" in missing_field.error

        # add-provider is kind-level and builds the whole user provider table.
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                action="add-provider",
                args={
                    "provider": "extra",
                    "type": "openai",
                    "url": "https://example.test/v1",
                    "secret": "extra_key",
                    "name": "m1",
                    "model": "gpt-x",
                    "params": "max_tokens=10",
                },
            )
        )
        assert reply.ok and reply.result["model"] == "extra/m1"
        raw = read_yaml(config_file(), what="configuration")
        assert raw["provider"]["extra"] == {
            "type": "openai",
            "url": "https://example.test/v1",
            "secret": "extra_key",
            "model": {
                "m1": {"id": "gpt-x", "params": {"max_tokens": 10}}
            },
        }
        await wait_until(
            lambda: any(
                resource.metadata.name == "extra"
                for resource in ctx.list_resources("agent-loop/Provider")[0]
            )
        )
        extra = next(
            resource
            for resource in ctx.list_resources("agent-loop/Provider")[0]
            if resource.metadata.name == "extra"
        )
        assert extra.spec["secret_name"] == "extra_key"
        assert "extra_key" in extra.spec["secret_name"]

        unknown_type = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                action="add-provider",
                args={
                    "provider": "bad",
                    "type": "nope",
                    "name": "m",
                    "model": "id",
                },
            )
        )
        assert not unknown_type.ok and "unknown adapter" in unknown_type.error
        exists = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Provider",
                action="add-provider",
                args={
                    "provider": "extra",
                    "type": "openai",
                    "name": "m2",
                    "model": "gpt-y",
                },
            )
        )
        assert not exists.ok and "already exists" in exists.error


async def test_profile_select_updates_current_and_config(homes):
    bus = EventBus()
    seen: list[Event] = []
    plan, app = _solved(
        found={
            "extra-commands": entry("extra-commands", ExtraCommands),
            "resource-front": entry("resource-front", ResourceFrontMarker),
            "agent-loop": entry("agent-loop", AgentLoop),
            "audit": entry("audit", audit_plugin(seen)),
        }
    )
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        profiles = await wait_until(
            lambda: list(ctx.list_resources("agent-loop/Profile")[0]) or None
        )
        names = {resource.metadata.name for resource in profiles}
        assert {"default", "code"} <= names
        target = names - {"default"}
        selected = "code" if "code" in names else min(target)
        namespace = profiles[0].metadata.namespace
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Profile",
                namespace=namespace,
                name=selected,
                action="select",
            )
        )
        assert reply.ok and reply.result["profile"] == selected
        raw = read_yaml(config_file(), what="configuration")
        assert raw["core"]["profile"] == selected
        await wait_until(
            lambda: ctx.resources.get(
                "agent-loop/Profile", namespace, selected
            ).status["current"]
            is True
        )
        await wait_until(
            lambda: ctx.resources.get(
                "agent-loop/Profile", namespace, "default"
            ).status["current"]
            is False
        )
        await bus.drain()
        events = [event for event in seen if event.kind == PROFILE_SELECTED]
        assert events and events[-1].detail == {"profile": selected}

        missing = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Profile",
                namespace=namespace,
                name="no-such-profile",
                action="select",
            )
        )
        assert not missing.ok and "not found" in missing.error


async def test_command_invoke_runs_plugin_and_forwards_runtime_commands(homes):
    bus = EventBus()
    seen: list[Event] = []
    plan, app = _solved(
        found={
            "extra-commands": entry("extra-commands", ExtraCommands),
            "resource-front": entry("resource-front", ResourceFrontMarker),
            "agent-loop": entry("agent-loop", AgentLoop),
            "audit": entry("audit", audit_plugin(seen)),
        }
    )
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        commands = await wait_until(
            lambda: {
                resource.metadata.name: resource
                for resource in ctx.list_resources("agent-loop/Command")[0]
            }
            or None
        )
        namespace = commands["demo"].metadata.namespace
        reply = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Command",
                namespace=namespace,
                name="demo",
                action="invoke",
                args={"arguments": "hello world"},
            )
        )
        assert reply.ok and reply.result.text == "demo:hello world"

        runtime = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Command",
                namespace=namespace,
                name="model",
                action="invoke",
                args={"arguments": "local/fast"},
            )
        )
        assert runtime.ok
        await bus.drain()
        events = [event for event in seen if event.kind == COMMAND_INVOKE]
        assert events and events[-1].detail == {
            "name": "model",
            "arguments": "local/fast",
        }
        unknown = await ctx.apply_resource_intent(
            ResourceIntent(
                op="action",
                kind="agent-loop/Command",
                namespace=namespace,
                name="demo",
                action="explode",
            )
        )
        assert not unknown.ok and "unknown action" in unknown.error


async def test_reload_rebuilds_catalog_keeping_unchanged_instances_and_cursors(homes):
    write_provider_config(model="fast", model_id="echo-1")
    plan, app, _ = await _catalog_assembly()
    bus = EventBus()
    async with assembly(plan, bus=bus, config=app) as (ctx, asm):
        await asm.setup_all()
        model = await wait_until(
            lambda: (
                lambda items: items[0] if items else None
            )(ctx.list_resources("agent-loop/Model")[0])
        )
        provider = ctx.list_resources("agent-loop/Provider")[0][0]
        provider_uid = provider.metadata.uid
        provider_version = provider.metadata.resource_version
        assert model.metadata.name == "local/fast"

        events: list[ResourceEvent] = []
        watch = ctx.watch_resources(
            events.append,
            kind="agent-loop/Model",
            since=0,
        )
        # Replace the configuration externally and reload: reload_sync
        # reconciles the active catalog, rebuilding Model resources in place.
        raw = read_yaml(config_file(), what="configuration")
        raw["provider"]["local"]["model"] = {
            "slow": {"id": "echo-2"},
            "fast": {"id": "echo-1", "params": {"max_tokens": 8}},
        }
        write_yaml(config_file(), raw)
        ctx.reload()
        await wait_until(
            lambda: {
                resource.metadata.name
                for resource in ctx.list_resources("agent-loop/Model")[0]
            }
            == {"local/fast", "local/slow"}
        )
        by_name = {
            resource.metadata.name: resource
            for resource in ctx.list_resources("agent-loop/Model")[0]
        }
        assert by_name["local/fast"].spec["params"] == {"max_tokens": 8}
        assert by_name["local/fast"].metadata.uid == model.metadata.uid
        assert by_name["local/fast"].metadata.resource_version > model.metadata.resource_version
        assert by_name["local/slow"].spec["wire_id"] == "echo-2"
        [provider_now] = ctx.list_resources("agent-loop/Provider")[0]
        assert provider_now.metadata.uid == provider_uid
        assert provider_now.metadata.resource_version >= provider_version

        # A stale cursor resumes the watch from its previous version: the
        # unchanged provider yields nothing, the rebuilt models are replayed.
        with anyio.fail_after(2.0):
            while not any(event.resource.metadata.name == "local/slow" for event in events):
                await anyio.sleep(0.01)
        assert all(event.op in ("added", "modified", "deleted") for event in events)
        watch.cancel()
        assert watch.cancelled

        # Removing a model deletes its resource on reload.
        raw = read_yaml(config_file(), what="configuration")
        raw["provider"]["local"]["model"].pop("slow")
        write_yaml(config_file(), raw)
        ctx.reload()
        await wait_until(
            lambda: {
                resource.metadata.name
                for resource in ctx.list_resources("agent-loop/Model")[0]
            }
            == {"local/fast"}
        )


async def test_carried_and_overridden_tables_project_from_the_merged_tables(homes):
    """A profile file's carried provider table and a ``profiles.<name>``
    override are merged into the assembly's tables: the catalog projects the
    carried provider and the catalogue resolves its selection."""
    from coco.agent.catalogue import resolve
    from coco.agent.commands import ConfigCommand

    (homes / "config" / "profiles").mkdir()
    (homes / "config" / "profiles" / "mine.yaml").write_text(
        "plugins: [agent-loop]\n"
        "provider:\n"
        "  carried:\n"
        "    type: echo\n"
        "    model: {c1: {id: c1}}\n"
    )
    write_yaml(
        homes / "config" / "config.yaml",
        {
            "core": {"profile": "mine"},
            "provider": {"base": {"type": "echo", "model": {"b1": {"id": "b1"}}}},
            "profiles": {"mine": {"agent-loop": {"max_rounds": 3}}},
        },
    )
    plan, app = _solved(
        "mine",
        found={
            "resource-front": entry("resource-front", ResourceFrontMarker),
            "agent-loop": entry("agent-loop", AgentLoop),
        },
    )
    merged = plan.plugin_config
    assert set(merged["provider"]) == {"base", "carried"}
    assert resolve(merged, "carried/c1").spec.id == "c1"
    assert merged["agent-loop"] == {"max_rounds": 3}

    async with assembly(plan, bus=EventBus(), config=app) as (ctx, asm):
        await asm.setup_all()
        assert ctx.plugin_tables()["agent-loop"] == {"max_rounds": 3}
        await wait_until(
            lambda: {
                resource.metadata.name
                for resource in ctx.list_resources("agent-loop/Model")[0]
            }
            >= {"base/b1", "carried/c1"}
            or None
        )
        providers = {
            resource.metadata.name
            for resource in ctx.list_resources("agent-loop/Provider")[0]
        }
        assert providers == {"base", "carried"}

        rendered = await ConfigCommand().run(ctx, "")
        assert rendered is not None
        assert "  profile: mine" in rendered
        assert "carried:" in rendered
        assert "agent-loop:" in rendered and "max_rounds: 3" in rendered
