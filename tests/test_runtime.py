"""Runtime: the assembly sequence, rollback and shutdown.

These test the things core cannot: what order plugins are set up in, and what
happens when one of them fails partway. Core has no opinion about any of that.
The plugins here are invented by the tests; the tree ships none.
"""

from typing import Any

import anyio
import pytest
from coco.api.assembly import AssemblyRequest
from coco.api.config import AppConfig
from coco.api.errors import ContractViolation, DiscoveryError, PluginSetupError
from coco.api.hooks import hookimpl, hookspec
from coco.api.models import Event, EventKind
from coco.api.plugin import Plugin
from coco.core.bus import EventBus
from coco.core.resolve import solve
from coco.runtime import assembly as assembly_module
from coco.runtime.app import run_session
from conftest import (
    ChatTransport,
    Loop,
    NeedsTransport,
    assembly,
    discovered,
    entry,
    plan_from,
    plan_of,
)
from conftest import (
    Transport as BaseTransport,
)

pytestmark = pytest.mark.anyio

TRACE: list[str] = []


class Transport(BaseTransport):
    """The conftest declaration, made live: a setup and teardown TRACE can watch."""

    async def setup(self, ctx):
        TRACE.append("setup:transport")
        ctx.provide(ChatTransport, "t", object())

    async def teardown(self):
        TRACE.append("teardown:transport")


class LoopP(NeedsTransport):
    """Same deal for the declared consumer of the transport."""

    async def setup(self, ctx):
        TRACE.append("setup:loop")
        ctx.provide(Loop, "l", object())

    async def teardown(self):
        TRACE.append("teardown:loop")


class Explodes(Plugin):
    async def setup(self, ctx):
        TRACE.append("setup:boom")
        raise RuntimeError("nope")


#: Set by the background task's `finally`: the only observable proof that
#: disposal actually cancelled it, rather than merely dropping the bookkeeping.
TASK_STOPPED = anyio.Event()


class Supervised(Plugin):
    """A plugin with a background task and a shutdown callback."""

    async def setup(self, ctx):
        ctx.task(self._forever())
        ctx.on_shutdown(lambda: TRACE.append("callback"))

    async def _forever(self):
        try:
            await anyio.sleep_forever()
        finally:
            TASK_STOPPED.set()


@pytest.fixture(autouse=True)
def _clean_trace():
    TRACE.clear()
    yield
    TRACE.clear()


# --- the assembly sequence ---------------------------------------------------


async def test_setup_follows_the_resolved_order():
    """Providers come up before the plugins that require them -- that is the
    whole point of resolving the order before running anything."""
    plan = plan_of(LoopP, Transport)
    async with assembly(plan) as (_, asm):
        await asm.setup_all()

        assert TRACE == ["setup:transport", "setup:loop"]


async def test_a_failing_setup_rolls_back_what_already_came_up():
    plan = plan_of(Transport, Explodes)
    async with assembly(plan) as (ctx, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()

        assert "Explodes" in str(exc.value), "the error must name the plugin that broke"
        assert TRACE == ["setup:transport", "setup:boom", "teardown:transport"], (
            "the plugin that did come up must have been torn down again"
        )
        assert ctx.try_select(ChatTransport, "t") is None


async def test_shutdown_tears_down_in_reverse_order():
    plan = plan_of(Transport, LoopP)
    async with assembly(plan) as (_, asm):
        await asm.setup_all()
        TRACE.clear()
        problems = await asm.rollback()

        assert problems == []
        assert TRACE == ["teardown:loop", "teardown:transport"]


async def test_shutdown_cancels_a_plugins_background_task():
    """The scope belongs to the plugin, so its tasks go when it does -- the
    plugin never has to manage that itself. Asserted on the task's own exit, not
    on the context's bookkeeping: dropping the bookkeeping would also drop the
    assert, but the task would keep running."""
    plan = plan_of(Supervised)
    async with assembly(plan) as (_, asm):
        await asm.setup_all()
        await asm.rollback()
        with anyio.fail_after(1):
            await TASK_STOPPED.wait()
        assert "callback" in TRACE


async def test_a_plugin_may_start_more_than_one_background_task():
    """Each task needs its own cancel scope: a scope may be entered once, so a
    shared one fails on the second task -- setup_all itself would be the crash."""

    class Chatty(Plugin):
        async def setup(self, ctx):
            ctx.task(self._forever())
            ctx.task(self._forever())

        async def _forever(self):
            await anyio.sleep_forever()

    plan = plan_of(Chatty)
    async with assembly(plan) as (_, asm):
        await asm.setup_all()
        assert await asm.rollback() == []


async def test_a_failing_background_task_reaches_the_task_group_not_the_sink():
    """`task()` failures are not bus errors: the bus's error sink is for
    handler exceptions. The crash surfaces through the driver's task group as
    the driver closes it, which is why a task that can fail must catch."""
    reported = []

    class Bad(Plugin):
        async def setup(self, ctx):
            async def boom() -> None:
                raise RuntimeError("task died")

            ctx.task(boom())

    bus = EventBus(on_error=lambda event, exc: reported.append(exc))
    with pytest.raises(ExceptionGroup) as group:
        async with assembly(plan_of(Bad), bus=bus) as (_, asm):
            await asm.setup_all()

    causes = group.value.exceptions
    assert any(isinstance(exc, RuntimeError) and "task died" in str(exc) for exc in causes)
    assert reported == [], "the crash must not be routed to the bus's error sink"


async def test_rollback_is_idempotent():
    plan = plan_of(Transport)
    async with assembly(plan) as (_, asm):
        await asm.setup_all()
        first = await asm.rollback()
        TRACE.clear()
        second = await asm.rollback()

        assert first == [] and second == []
    assert TRACE == [], "a second rollback must not tear anything down again"


# --- extension points: the core ships the mechanism, not any hook -------------


class GreetingSpec:
    """A hook spec invented by "the upper layer" -- here, the tests."""

    @hookspec
    def greeting(self) -> str: ...


class Greeter:
    @hookimpl
    def greeting(self) -> str:
        return "hello"


def extension_plugin(*, with_spec: bool) -> type[Plugin]:
    """An "upper layer" plugin that declares a hook spec and implements it.

    ``with_spec=False`` skips the declaration to show what the core does about an
    implementation nobody declared.
    """

    class P(Plugin):
        async def setup(self, ctx):
            if with_spec:
                ctx.register_hookspecs(GreetingSpec)
            ctx.register_hooks(Greeter())

    return P


async def test_a_layer_can_declare_its_own_extension_point():
    """The core knows nothing about tools or any other hook: a layer registers a
    spec, contributors register implementations, and pluggy gathers them."""
    plan = plan_of(extension_plugin(with_spec=True))
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        assert ctx.hook.greeting() == ["hello"]


def named_extension_plugin(name: str) -> type[Plugin]:
    """A distinct class per call, so two contributors can share one plan."""

    class P(Plugin):
        async def setup(self, ctx):
            ctx.register_hookspecs(GreetingSpec)
            ctx.register_hooks(Greeter())

    P.__name__ = name
    return P


async def test_a_spec_declared_by_several_contributors_is_one_contract():
    """A contract may ship several contributors: each declares the spec it
    implements, and the duplicate declaration is a no-op -- setup order is
    nobody's problem."""
    plan = plan_of(named_extension_plugin("first"), named_extension_plugin("second"))
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()

        assert ctx.hook.greeting() == ["hello", "hello"]


async def test_a_different_spec_reusing_a_hook_name_is_still_refused():
    """Idempotence covers the same class only: two competing contracts under
    one hook name stay a loud setup failure."""

    class OtherGreetingSpec:
        @hookspec
        def greeting(self) -> str: ...

    class Other(Plugin):
        async def setup(self, ctx):
            ctx.register_hookspecs(OtherGreetingSpec)
            ctx.register_hooks(Greeter())

    plan = plan_of(named_extension_plugin("first"), Other)
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()
        assert "greeting" in str(exc.value)


async def test_an_implementation_without_its_spec_is_refused():
    """pluggy would record the contribution against a spec-less caller and it
    would never fire. A setup-order mistake has to be loud instead."""
    plan = plan_of(extension_plugin(with_spec=False))
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()
        assert "undeclared hook" in str(exc.value)
        assert "greeting" in str(exc.value)


async def test_an_async_hook_implementation_is_refused():
    """The registration guard pairs the spec's shape with the implementation's
    both ways: an async implementation against a synchronous spec would hand
    the caller a coroutine nobody awaits, so it is rejected at registration."""

    class AsyncGreeter:
        @hookimpl
        async def greeting(self) -> str:
            return "hello"  # pragma: no cover - never called

    class P(Plugin):
        async def setup(self, ctx):
            ctx.register_hookspecs(GreetingSpec)
            ctx.register_hooks(AsyncGreeter())

    plan = plan_of(P)
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()
        assert "sync/async shape" in str(exc.value)
        assert "greeting" in str(exc.value)


async def test_a_sync_hook_implementation_against_an_async_spec_is_refused():
    """The guard's other direction: a plain return against an awaitable spec
    would reach the caller as a value the ``await`` cannot consume, so it is
    rejected at registration."""

    class FoldSpec:
        @hookspec
        async def greeting(self) -> str:
            ...

    class SyncGreeter:
        @hookimpl
        def greeting(self) -> str:
            return "hello"  # pragma: no cover - never called

    class P(Plugin):
        async def setup(self, ctx):
            ctx.register_hookspecs(FoldSpec)
            ctx.register_hooks(SyncGreeter())

    plan = plan_of(P)
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()
        assert "sync/async shape" in str(exc.value)
        assert "greeting" in str(exc.value)


async def test_disposal_unregisters_its_hooks_but_keeps_the_spec():
    """A disposed plugin must stop contributing; the spec it declared stays,
    because it is a contract other plugins may still implement."""
    plan = plan_of(extension_plugin(with_spec=True))
    async with assembly(plan) as (ctx, asm):
        await asm.setup_all()
        assert ctx.hook.greeting() == ["hello"]

        assert await asm.rollback() == []

        assert ctx.hook.greeting() == [], "a disposed hookimpl must not fire"
        assert ctx.hook.greeting.has_spec(), "the spec survives its declaring plugin"


async def test_empty_profile_still_assembles():
    """An assembly with no plugins is a valid one: the core needs no content of
    its own to start and stop."""
    plan = plan_of()
    async with assembly(plan) as (_, asm):
        await asm.setup_all()

        assert await asm.rollback() == []


# --- dynamic profile switching ----------------------------------------------


async def test_switching_plan_keeps_shared_plugins_and_swaps_the_rest():
    log: list[str] = []
    seen: list[tuple[str, str]] = []

    class Shared(Plugin):
        provides = ((ChatTransport, "shared"),)

        async def setup(self, ctx):
            log.append("setup:shared")

            async def handler(event: Event) -> None:
                seen.append(("shared", str(event.kind)))

            ctx.subscribe(handler, name="audit")
            ctx.provide(ChatTransport, "shared", object())

        async def teardown(self):
            log.append("teardown:shared")

    class Old(Plugin):
        provides = ((ChatTransport, "old"),)

        async def setup(self, ctx):
            log.append("setup:old")
            ctx.provide(ChatTransport, "old", object())

        async def teardown(self):
            log.append("teardown:old")

    class New(Plugin):
        provides = ((ChatTransport, "new"),)

        async def setup(self, ctx):
            log.append("setup:new")
            ctx.provide(ChatTransport, "new", object())

        async def teardown(self):
            log.append("teardown:new")

    first = plan_of(Shared, Old)
    second = plan_of(Shared, New)
    bus = EventBus()
    async with assembly(first, bus=bus) as (ctx, asm):
        await asm.setup_all()
        shared = ctx.select(ChatTransport, "shared")
        assert ctx.select(ChatTransport, "old") is not None
        ctx.emit(Event(kind=EventKind.TURN_STARTED))
        await bus.drain()
        assert seen == [("shared", str(EventKind.TURN_STARTED))]

        problems = await asm.switch_plan(second, AppConfig())

        assert problems == []
        assert ctx.select(ChatTransport, "shared") is shared
        assert ctx.try_select(ChatTransport, "old") is None
        assert ctx.try_select(ChatTransport, "new") is not None
        assert log == ["setup:shared", "setup:old", "teardown:old", "setup:new"]
        seen.clear()
        ctx.emit(Event(kind=EventKind.TURN_FINISHED))
        await bus.drain()
        assert seen == [("shared", str(EventKind.TURN_FINISHED))], "kept subscriptions stay live"
        assert await asm.rollback() == []
        assert log == [
            "setup:shared",
            "setup:old",
            "teardown:old",
            "setup:new",
            "teardown:new",
            "teardown:shared",
        ]


async def test_switching_plan_replaces_a_shared_plugin_when_its_config_changes():
    instances: list[Any] = []
    teardowns: list[Any] = []

    class Configured(Plugin):
        label: object = None

        async def setup(self, ctx):
            self.label = ctx.config().get("label")
            instances.append(self)

        async def teardown(self):
            teardowns.append(self)

    old_config = AppConfig(plugin_config={"Configured": {"label": "first"}})
    new_config = AppConfig(plugin_config={"Configured": {"label": "second"}})
    first = plan_from(discovered(Configured=Configured), config=old_config)
    second = plan_from(discovered(Configured=Configured), config=new_config)
    async with assembly(first, config=old_config) as (ctx, asm):
        await asm.setup_all()
        first_instance = instances[0]
        assert first_instance.label == "first"
        assert ctx.plugin_tables() == {"Configured": {"label": "first"}}

        assert await asm.switch_plan(second, new_config) == []

        assert ctx.plugin_tables() == {"Configured": {"label": "second"}}
        assert teardowns == [first_instance]
        assert len(instances) == 2
        assert instances[1] is not first_instance
        assert instances[1].label == "second"


async def test_switching_plan_reorders_kept_hook_contributors():
    class GreetingSpec:
        @hookspec
        def greeting(self) -> str: ...

    def contributor(label: str) -> type[Plugin]:
        class P(Plugin):
            async def setup(self, ctx):
                ctx.register_hookspecs(GreetingSpec)

                class Greeter:
                    @hookimpl
                    def greeting(self) -> str:
                        return label

                ctx.register_hooks(Greeter())

        P.__name__ = label
        return P

    a = contributor("A")
    b = contributor("B")
    first = plan_from({"A": entry("A", a), "B": entry("B", b)})
    second = plan_from({"B": entry("B", b), "A": entry("A", a)})
    async with assembly(first) as (ctx, asm):
        await asm.setup_all()
        assert ctx.hook.greeting() == ["B", "A"]

        assert await asm.switch_plan(second, AppConfig()) == []

        assert ctx.hook.greeting() == ["A", "B"]


async def test_ctx_switch_profile_replans_and_restores_on_setup_failure(tmp_path):
    log: list[str] = []
    shared_instances: list[Any] = []

    class Shared(Plugin):
        async def setup(self, ctx):
            log.append("setup:shared")
            shared_instances.append(self)

        async def teardown(self):
            log.append("teardown:shared")

    class Old(Plugin):
        provides = ((ChatTransport, "old"),)

        async def setup(self, ctx):
            log.append("setup:old")
            ctx.provide(ChatTransport, "old", object())

        async def teardown(self):
            log.append("teardown:old")

    class New(Plugin):
        provides = ((ChatTransport, "new"),)

        async def setup(self, ctx):
            log.append("setup:new")
            ctx.provide(ChatTransport, "new", object())

        async def teardown(self):
            log.append("teardown:new")

    class Boom(Plugin):
        async def setup(self, ctx):
            log.append("setup:boom")
            raise RuntimeError("boom")

    profiles = {}
    for name, plugins in {
        "one": ["Shared", "Old"],
        "two": ["Shared", "New"],
        "bad": ["Shared", "Missing"],
        "boom": ["Shared", "Boom"],
    }.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(f"plugins: [{', '.join(plugins)}]\n", encoding="utf-8")
        profiles[name] = path
    sources = {
        "Shared": entry("Shared", Shared),
        "Old": entry("Old", Old),
        "New": entry("New", New),
        "Boom": entry("Boom", Boom),
    }
    request = AssemblyRequest(
        profile="one",
        config=AppConfig(),
        sources=sources,
        profile_files=profiles,
    )

    async def drive(ctx):
        shared = shared_instances[0]
        with pytest.raises(DiscoveryError):
            await ctx.switch_profile("bad")
        assert ctx.profile == "one"
        assert shared_instances == [shared]
        assert ctx.try_select(ChatTransport, "old") is not None

        with pytest.raises(PluginSetupError, match="Boom"):
            await ctx.switch_profile("boom")
        assert ctx.profile == "one"
        assert shared_instances == [shared]
        assert ctx.try_select(ChatTransport, "old") is not None
        assert ctx.try_select(ChatTransport, "new") is None

        plan = await ctx.switch_profile("two")
        assert plan.profile == "two" and ctx.profile == "two"
        assert shared_instances == [shared]
        assert ctx.try_select(ChatTransport, "old") is None
        assert ctx.try_select(ChatTransport, "new") is not None

    await run_session(request=request, drive=drive)
    assert log == [
        "setup:shared",
        "setup:old",
        "teardown:old",
        "setup:boom",
        "setup:old",
        "teardown:old",
        "setup:new",
        "teardown:new",
        "teardown:shared",
    ]


async def test_run_session_can_run_without_in_place_profile_switching():
    """The terminal CLI disables the in-place switcher so a profile choice
    keeps its own restart path."""
    seen: list[bool] = []

    async def drive(ctx):
        seen.append(ctx.can_switch_profile())
        with pytest.raises(ContractViolation, match="not hosted by a runtime"):
            await ctx.switch_profile("default")

    await run_session(AppConfig(), drive=drive, switch_profiles=False)
    assert seen == [False]


# --- bounds that must not be defeatable --------------------------------------


async def test_a_blocking_teardown_still_hits_the_shutdown_budget(monkeypatch):
    """The shield exists to stop an *outer* cancellation truncating cleanup. It
    must not also stop our own deadline: with the nesting the other way round,
    this test hangs instead of failing, which is how the bug hid the first time.
    """

    class Stuck(Plugin):
        async def teardown(self):
            await anyio.sleep_forever()

    plan = plan_of(Stuck)
    async with assembly(plan) as (_, asm):
        await asm.setup_all()

        # Shrink the budget instead of waiting it out: what is under test is that
        # the deadline fires at all, not that it is ten seconds long. At the real
        # value this single test was most of the suite's wall time.
        with monkeypatch.context() as m:
            m.setattr(assembly_module, "SHUTDOWN_GRACE", 0.05)
            with anyio.fail_after(5):
                problems = await asm.rollback()

        assert any("exceeded its budget" in p for p in problems), problems


async def test_switch_plan_teardown_hits_the_shutdown_budget(monkeypatch):
    """Removed plugins take the same teardown path as rollback, so a wedged
    teardown cannot hang the switch. The shield sits outside the budget: with
    the nesting the other way round, this test hangs instead of failing.
    """

    class Stuck(Plugin):
        async def teardown(self):
            await anyio.sleep(3600)

    class Other(Plugin):
        pass

    first = plan_of(Stuck)
    second = plan_of(Other)
    async with assembly(first) as (_, asm):
        await asm.setup_all()
        with monkeypatch.context() as m:
            m.setattr(assembly_module, "SHUTDOWN_GRACE", 0.05)
            with anyio.fail_after(5):
                problems = await asm.switch_plan(second, AppConfig())

        assert any("exceeded its budget" in p for p in problems), problems


async def test_switch_plan_setup_failure_rollback_hits_the_shutdown_budget(monkeypatch):
    """A failed added-plugin setup rolls back behind a shield; the shield must
    not also stop our own deadline. A wedged teardown inside that scope has to
    surface as a budget problem, not hang forever.
    """

    class Hang(Plugin):
        async def teardown(self):
            await anyio.sleep(3600)

    class Boom(Plugin):
        async def setup(self, ctx):
            raise RuntimeError("nope")

    first = plan_of()
    second = plan_of(Hang, Boom)
    async with assembly(first) as (_, asm):
        await asm.setup_all()
        with monkeypatch.context() as m:
            m.setattr(assembly_module, "SHUTDOWN_GRACE", 0.05)
            with anyio.fail_after(5):
                with pytest.raises(PluginSetupError) as exc:
                    await asm.switch_plan(second, AppConfig())

        assert "exceeded its budget" in str(exc.value)


async def test_rollback_problems_are_reported_not_discarded():
    """A failed setup whose cleanup also fails is a different situation from a
    clean failure, and the report has to say so."""

    class BadTeardown(Plugin):
        provides = ((ChatTransport, "t"),)

        async def setup(self, ctx):
            ctx.provide(ChatTransport, "t", object())

        async def teardown(self):
            raise RuntimeError("cleanup exploded")

    class Boom(Plugin):
        async def setup(self, ctx):
            raise RuntimeError("nope")

    plan = plan_of(BadTeardown, Boom)
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()

        message = str(exc.value)
        assert "failed during setup" in message
        assert "cleanup exploded" in message, "the cleanup failure was dropped"


def test_listing_the_same_plugin_twice_says_so():
    """The duplicate-implementation error must not fire here: the mistake is the
    profile listing a plugin twice, and "claimed by both 'a' and 'a'" is nonsense."""
    found = {"a": entry("a", Transport)}
    with pytest.raises(ContractViolation) as exc:
        solve(["a", "a"], found, AppConfig(), "p")
    assert "listed more than once" in str(exc.value)


# --- subscriptions: plugin-scoped streams -----------------------------------


def subscriber_plugin() -> tuple[type[Plugin], list[Event], list]:
    """A plugin class that subscribes one stream during setup.

    Returns the class, its mailbox, and a list that receives the subscription --
    the instances are created by the assembler, so the test needs the handles
    the setup produces.
    """
    seen: list[Event] = []
    subs: list = []

    class Subscriber(Plugin):
        async def setup(self, ctx):
            async def handler(event):
                seen.append(event)

            subs.append(ctx.subscribe(handler, name="audit"))

    return Subscriber, seen, subs


async def test_a_plugin_subscription_carries_its_plugin_trace():
    """The stream id names both the plugin and the subscriber, so a log line can
    be attributed without extra plumbing."""
    Subscriber, seen, subs = subscriber_plugin()
    bus = EventBus()
    async with assembly(plan_of(Subscriber), bus=bus) as (ctx, asm):
        await asm.setup_all()
        assert subs[0].stream == "Subscriber:audit"

        ctx.emit(Event(kind=EventKind.TURN_STARTED))
        await bus.drain()

    assert len(seen) == 1


async def test_disposal_cancels_a_plugins_subscriptions():
    """A disposed plugin must stop receiving events; the subscription is part of
    what it registered."""
    Subscriber, _, subs = subscriber_plugin()
    async with assembly(plan_of(Subscriber), bus=EventBus()) as (_, asm):
        await asm.setup_all()
        assert await asm.rollback() == []

        assert subs[0].cancelled, "disposal must cancel the plugin's subscription"


async def test_a_failed_setup_leaks_no_working_subscription():
    """A plugin that subscribes and then fails setup leaves nothing that can
    receive: its disposal happens as part of the failure report."""
    received = []

    class Leaky(Plugin):
        provides = ((ChatTransport, "t"),)

        async def setup(self, ctx):
            async def handler(event):
                received.append(event)

            ctx.subscribe(handler, name="leak")
            raise RuntimeError("boom")

    bus = EventBus()
    async with assembly(plan_of(Leaky), bus=bus) as (ctx, asm):
        with pytest.raises(PluginSetupError):
            await asm.setup_all()

        ctx.emit(Event(kind=EventKind.TURN_STARTED))
        await bus.drain()

    assert received == [], "a failed plugin must not keep a live subscription"


async def test_an_emit_from_a_shutdown_callback_reaches_no_one():
    """Disposal cancels a plugin's subscriptions before its shutdown callbacks
    run, so an event emitted from your own callback reaches no one -- work that
    must be observed belongs before teardown returns."""
    seen: list[Event] = []

    class LastWords(Plugin):
        async def setup(self, ctx):
            async def handler(event: Event) -> None:
                seen.append(event)

            ctx.subscribe(handler, name="last")

            def during_shutdown() -> None:
                ctx.emit(Event(kind=EventKind.TURN_STARTED))

            ctx.on_shutdown(during_shutdown)

    bus = EventBus()
    async with assembly(plan_of(LastWords), bus=bus) as (_, asm):
        await asm.setup_all()
        problems = await asm.rollback()
        await bus.drain()

    assert problems == [], "nothing went wrong: the event simply had no audience"
    assert seen == [], "the subscription was already cancelled when the callback ran"


async def test_teardown_runs_before_that_plugins_shutdown_callbacks():
    """One plugin, one sequence: teardown first, then its own shutdown
    callbacks, so cleanup code can rely on the teardown having finished."""
    order: list[str] = []

    class Both(Plugin):
        async def setup(self, ctx):
            ctx.on_shutdown(lambda: order.append("callback"))

        async def teardown(self) -> None:
            order.append("teardown")

    async with assembly(plan_of(Both)) as (_, asm):
        await asm.setup_all()
        assert await asm.rollback() == []

    assert order == ["teardown", "callback"]


async def test_plugin_setup_error_chains_the_cause():
    """The docstring promises ``__cause__``: the original exception is where to
    look when PluginSetupError itself does not distinguish the failure."""

    class Boom(Plugin):
        async def setup(self, ctx):
            raise ValueError("the cause")

    plan = plan_of(Boom)
    async with assembly(plan) as (_, asm):
        with pytest.raises(PluginSetupError) as exc:
            await asm.setup_all()

    assert isinstance(exc.value.__cause__, ValueError)
    assert "the cause" in str(exc.value.__cause__)


async def test_a_coco_error_from_inside_run_session_surfaces_unwrapped():
    """The hosting nursery wraps everything in an ExceptionGroup; a CocoError
    is the session reporting its own failure, so the driver's
    ``except CocoError`` must catch it bare -- not a group."""
    from coco.api.errors import DiscoveryError

    async def drive(ctx):
        raise DiscoveryError("the session says no")

    with pytest.raises(DiscoveryError) as exc:
        await run_session(AppConfig(), drive=drive)

    assert "the session says no" in str(exc.value)
    assert not isinstance(exc.value, BaseExceptionGroup)


async def test_driver_plugins_get_the_full_lifecycle():
    """``extra`` injects driver-owned entries, pre-keyed by the caller: the
    entry joins the plan under that key and gets its setup run and its
    teardown rolled back -- the same lifecycle as a discovered plugin,
    without a profile entry."""
    ran: list[str] = []
    order: list[str] = []

    class Dummy(Plugin):
        async def setup(self, ctx):
            ran.append("setup")

        async def teardown(self) -> None:
            ran.append("teardown")

    async def drive(ctx):
        order.extend(item.key for item in ctx._plan.order)

    key = "chat:Dummy"
    await run_session(AppConfig(), extra={key: entry(key, Dummy, dist="driver")}, drive=drive)

    assert ran == ["setup", "teardown"]
    assert key in order
