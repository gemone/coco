"""Shared test scaffolding.

The runtime tests all need the same three things — a task group, a RealContext
built against a plan, and an Assembler — and then the same teardown (cancel the
scope so plugin background tasks do not keep the group alive). That shape is a
fixture, not seventeen copies: a change to RealContext's signature should be one
edit, not seventeen.
"""

from collections.abc import Mapping
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Protocol

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.models import Message
from coco.api.plugin import Plugin
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.resolve import Plan, solve
from coco.runtime.assembly import Assembler


@pytest.fixture
def anyio_backend():
    return "trio"


def entry(key: str, cls: type, dist: str = "?", version: str = "?") -> Discovered:
    """A discovered plugin. Both test modules build plans and listings out of these."""
    return Discovered(key=key, cls=cls, dist=dist, version=version)


def discovered(**plugins: type) -> dict[str, Discovered]:
    """A discovery result from keyword pairs: ``discovered(p=Transport)``."""
    return {key: entry(key, cls) for key, cls in plugins.items()}


def plan_from(
    found: Mapping[str, Discovered], *, select: Mapping[str, str] | None = None, profile: str = "p"
) -> Plan:
    """A plan over a discovery result the caller built; its keys are the listing."""
    return solve(list(found), found, AppConfig(select=dict(select or {})), profile)


def plan_of(*classes: type, select: Mapping[str, str] | None = None, profile: str = "test") -> Plan:
    """A plan for these plugin classes, keyed by class name."""
    return plan_from(discovered(**{c.__name__: c for c in classes}), select=select, profile=profile)


def real_ctx(*classes: type, config: AppConfig | None = None) -> RealContext:
    """A RealContext over the plan for these plugin classes."""
    return RealContext(plan=plan_of(*classes), config=config or AppConfig())


@pytest.fixture
def coco_home(tmp_path, monkeypatch):
    """A relocated user config root: config.toml, profiles/ and credentials.toml
    land here, never in the developer's real home."""
    home = tmp_path / "coco"
    home.mkdir()
    monkeypatch.setenv("COCO_CONFIG_HOME", str(home))
    return home


#: The capability protocols the tests use. They live here, not in ``coco.api``,
#: because the core ships no capability of its own: any Protocol class a layer
#: defines is a capability, and ``provides``/``requires`` are what register it.
class ChatTransport(Protocol):
    async def chat(self, messages): ...


class Loop(Protocol):
    async def run(self, ctx, session) -> None: ...


class Transport(Plugin):
    """Declares ``ChatTransport`` as "t" and nothing more -- the static resolver
    reads only the declaration. The runtime tests subclass it to add a traced
    setup and teardown, so the declaration itself exists exactly once."""

    provides = ((ChatTransport, "t"),)


class NeedsTransport(Plugin):
    provides = ((Loop, "l"),)
    requires = (ChatTransport,)


@asynccontextmanager
async def assembly(plan, *, bus=None, config=None):
    """A live task group, context and assembler, yielded as ``(ctx, asm)``;
    cancelled on the way out.

    The cancel is the point: several plugins here register background tasks that
    never finish, and without it the task group would hang on exit. Assertions
    belong inside the block, where the fixtures are still alive.

    Pass ``bus`` to run one alongside; a test that subscribes needs it, and this
    is the only place the wiring lives. Pass ``config`` to hand the plugins a
    snapshot other than the empty default -- the same one the plan was solved
    with.
    """
    async with anyio.create_task_group() as tg:
        ctx = RealContext(plan=plan, config=config or AppConfig(), bus=bus, task_group=tg)
        asm = Assembler(ctx, plan)
        try:
            if bus is None:
                yield ctx, asm
            else:
                async with bus:
                    yield ctx, asm
        finally:
            tg.cancel_scope.cancel()


def capture_client(monkeypatch, plugin_cls, response: dict[str, Any] | None = None) -> dict[str, Any]:
    """Replace the plugin's client hook (``_client_for``) with a fake: it
    hands out one scripted client whose ``create`` records every call's
    kwargs, and whose reply's ``model_dump`` is ``response`` -- or a canned
    shape all three mappers accept when no script is given.

    The captured dict carries ``calls`` (the create kwargs, last call last)
    and ``names`` (the model configs the hook was asked for, in order).
    """
    captured: dict[str, Any] = {"calls": [], "names": []}
    scripted = response if response is not None else {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "content": [{"type": "text", "text": "ok"}],
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
    }

    def create(**kwargs: Any) -> Any:
        captured["calls"].append(kwargs)
        return SimpleNamespace(model_dump=lambda: dict(scripted))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=create),
        messages=SimpleNamespace(create=create),
    )

    def fake_client_for(self, name: str) -> Any:
        captured["names"].append(name)
        return client

    monkeypatch.setattr(plugin_cls, "_client_for", fake_client_for)
    return captured


def write_credentials(coco_home, **pairs: str) -> None:
    """Write credentials.toml with the given name/value pairs."""
    (coco_home / "credentials.toml").write_text(
        "\n".join(f'{k} = "{v}"' for k, v in pairs.items()) + "\n"
    )
