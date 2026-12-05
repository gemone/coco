"""The display contracts: the tool-view relay, the panel registry.

These pin the pluggy mechanics the contracts lean on: a contributor declares
the spec it implements, the relay keeps registration order, ``None`` declines,
the sync/async guard refuses a wrong-shaped view hook, and the views are
frozen data. The plugins here are invented by the tests; the shipped
contributors -- the tool views, the agent's panels -- have their own tests.
"""

import inspect
from dataclasses import FrozenInstanceError

import pytest
from coco.api import (
    Panel,
    PanelAction,
    PanelField,
    PanelOption,
    PanelPlugin,
    PanelSpec,
    PanelView,
    ToolView,
    UiPlugin,
    UiSpec,
)
from coco.api.errors import ContractViolation, PluginSetupError
from coco.api.hooks import hookimpl
from coco.api.plugin import Plugin
from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio


def view_plugin(name: str, headline: str | None) -> type[UiPlugin]:
    """A tool-view contributor: one headline per call, ``None`` declines.

    A distinct class per call, so two contributors can share one plan.
    """

    class P(UiPlugin):
        @hookimpl
        def tool_view(self, tool, arguments, result, duration):
            return None if headline is None else ToolView(headline=headline)

    P.__name__ = name
    return P


class StubPanel:
    """A minimal panel double: ``name`` is the address, ``open`` renders an
    info view, ``submit`` is async -- the shape a real panel carries -- and
    closes silently."""

    def __init__(self, name: str) -> None:
        self.name = name

    def open(self, ctx, payload=None):
        return PanelView(kind="info", title=self.name)

    async def submit(self, ctx, value, host):
        return None


def panel_plugin(name: str, *panels: Panel) -> type[PanelPlugin]:
    """A panel contributor carrying the panels it ships.

    A distinct class per call, so two contributors can share one plan.
    """

    class P(PanelPlugin):
        @hookimpl
        def panels(self):
            return panels

    P.__name__ = name
    return P


class AsyncViewPlugin(UiPlugin):
    """The wrong shape: an async view against the synchronous spec."""

    @hookimpl
    async def tool_view(self, tool, arguments, result, duration):
        return None  # pragma: no cover - never called


class Front(Plugin):
    """The consuming side: declares the specs it resolves and renders, with
    no contributors yet."""

    async def setup(self, ctx):
        ctx.register_hookspecs(UiSpec)
        ctx.register_hookspecs(PanelSpec)


async def test_the_relay_gathers_every_view_in_delivery_order():
    """Two contributors each declare the spec they implement: the relay list
    reflects both, in the order pluggy delivers them -- latest registered
    first -- and the caller's first-non-``None`` walk picks one view from
    this list."""
    plan = plan_of(view_plugin("first", "first"), view_plugin("second", "second"))
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        views = ctx.hook.tool_view(tool="read_file", arguments={}, result="the result", duration=None)
        assert [v.headline for v in views] == ["second", "first"]


async def test_none_declines_and_the_relay_skips_it():
    """``None`` is a decline, not a view: it never rides the relay list, and
    the caller's walk reaches the next contributor's view -- a decline never
    renders as an empty view."""
    plan = plan_of(view_plugin("first", None), view_plugin("second", "second"))
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        views = ctx.hook.tool_view(tool="read_file", arguments={}, result="the result", duration=None)
        assert views == [ToolView(headline="second")]


async def test_a_spec_without_contributors_leaves_the_front_its_fallbacks():
    """The front declares the specs it consumes and may have no contributors
    yet: the tool relay returns an empty list -- render the generic rail --
    and the panel registry is empty -- the front has no panels."""
    plan = plan_of(Front)
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        assert ctx.hook.tool_view(tool="read_file", arguments={}, result="x", duration=None) == []
        assert ctx.hook.panels() == []


async def test_panels_gathers_every_contributor_and_accepts_an_async_submit():
    """The ``panels`` hook is synchronous and its ``@hookimpl`` must be too;
    the panels it hands back are plain objects, so a panel whose ``submit``
    is async registers against the synchronous spec without a complaint --
    the guard shapes hook implementations, not what a hook returns."""
    approval = StubPanel("approval")
    sessions = StubPanel("sessions")
    plan = plan_of(panel_plugin("first", approval), panel_plugin("second", sessions))
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        gathered = [p for group in ctx.hook.panels() for p in group]
        assert [p.name for p in gathered] == ["sessions", "approval"]
        assert inspect.iscoroutinefunction(StubPanel.submit)


async def test_an_async_view_hook_is_refused_at_registration():
    """The guard's direction: an ``async def tool_view`` against the
    synchronous spec would hand the renderer an awaitable nobody awaits, so
    registration refuses it -- the surface error is the assembler's wrap, the
    ContractViolation its cause."""
    plan = plan_of(view_plugin("first", "first"), AsyncViewPlugin)
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()
        assert "sync/async shape" in str(exc.value)
        assert "tool_view" in str(exc.value)
        assert isinstance(exc.value.__cause__, ContractViolation)


def test_the_views_are_frozen():
    """Views are data the host renders; mutating one is a programming error
    the dataclass contract makes loud. Pyright rejects the assignment
    statically -- reaching the runtime check takes ``setattr`` under a name."""
    view = ToolView(headline="read_file")
    name = "headline"
    with pytest.raises(FrozenInstanceError):
        setattr(view, name, "other")
    panel = PanelView(
        kind="form",
        title="add a model",
        options=(PanelOption(label="p/m", value="p/m", hint="the current one", current=True),),
        fields=(
            PanelField(name="api_key", label="api key", placeholder="sk-...", secret=True),
        ),
        question="keep this approval?",
        actions=(PanelAction(value="allow", label="allow (y)", key="y"),),
        body="provider notes",
        error="bad key format",
    )
    name = "title"
    with pytest.raises(FrozenInstanceError):
        setattr(panel, name, "other")
