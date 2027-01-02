"""Assembly and the startup / shutdown sequence.

Fixed order, static parts first, so a failure leaves nothing half-assembled:

    config → discover → solve → build context → start bus → setup
        → settle → tear down

The core owns no agent behaviour. It hosts the event loop, assembles whatever
plugins the profile names, and shuts down; what happens inside belongs to those
plugins.
"""

import sys
from collections.abc import Awaitable, Callable, Mapping

import anyio
from dataclasses import replace
from coco.api.assembly import AssemblyRequest
from coco.api.config import AppConfig
from coco.api.errors import CocoError
from coco.core.bus import EventBus
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.plan import plan
from coco.core.resolve import Plan
from coco.runtime.assembly import Assembler
from coco.runtime.journal import Journal


async def run_session(
    config: AppConfig | None = None,
    *,
    profile: str | None = None,
    drive: Callable[[RealContext], Awaitable[None]] | None = None,
    extra: Mapping[str, Discovered] | None = None,
    request: AssemblyRequest | None = None,
    switch_profiles: bool = True,
) -> None:
    """Assemble a profile, host the bus until it settles, then tear down.

    ``request`` is the full host-facing form: profile, project root, explicit
    configuration, source tables and extra plugins.  The historical
    ``config``/``profile``/``extra`` keyword form remains a wrapper around it.

    ``drive`` is the driver's collaboration point: awaited with the assembled
    context between setup and the final drain. A chat loop runs here -- it can
    emit, select and subscribe like any setup-time code, and its events still
    settle before teardown. It can also call ``await ctx.switch_profile(name)``
    to re-solve and swap the profile's plugins in place; planning runs before
    any live plugin is touched, and a failed setup restores the previous
    profile. Without it the session hosts an idle bus until interrupted, which
    is what ``coco run`` does.

    ``switch_profiles`` binds that in-place switcher on the context (default
    true; the hosted runtimes use it). With it false the context cannot switch
    profiles, so a profile selection keeps the caller's own restart path -- the
    terminal CLI disables it to re-exec the process.

    ``extra`` are driver-contributed plugins, pre-keyed by the caller: the
    key and distribution name are its convention, and the runtime merges the
    entries unchanged -- same ownership, disposal, rollback as discovered
    ones.

    Two task groups are in play and they are not the same thing: the bus owns the
    one running its dispatcher and the actor tasks it starts on demand, and this
    function owns the one running long-lived plugin tasks registered through
    ``ctx.task``. Keeping them apart means a plugin's background work cannot keep
    the bus alive, and the bus cannot keep a plugin alive.
    """
    if request is None:
        request = AssemblyRequest(
            profile=profile,
            config=config,
            extra=dict(extra or {}),
        )
    elif config is not None or profile is not None or extra is not None:
        request = replace(
            request,
            config=config if config is not None else request.config,
            profile=profile if profile is not None else request.profile,
            extra=dict(extra) if extra is not None else request.extra,
        )
    plan_ = plan(request)
    resolved = (
        request.config
        if request.config is not None
        else load(request.project.root if request.project is not None else None)
    )

    try:
        async with anyio.create_task_group() as tg:
            bus = EventBus(
                on_error=lambda event, exc: print(
                    f"coco: subscriber failed on {event.kind}: {exc!r}", file=sys.stderr
                )
            )
            ctx = RealContext(plan=plan_, config=resolved, bus=bus, task_group=tg)
            assembler = Assembler(ctx, plan_)

            async def switch_profile(name: str) -> Plan:
                root = request.project.root if request.project is not None else None
                config = request.config if request.config is not None else load(root)
                candidate = replace(request, profile=name, config=config)
                next_plan = plan(candidate)
                await assembler.switch_plan(next_plan, config)
                return next_plan

            if switch_profiles:
                ctx.bind_profile_switcher(switch_profile)

            async with bus:
                # Drain may raise; the cleanup report must not be lost when it
                # does, so it is printed from the finally rather than after it.
                if resolved.core.journal.enabled:
                    # The journal is the runtime's own subscriber: owned like a
                    # plugin's, so dispose() unwinds it, and wired before the
                    # plugins so the record starts at the first event.
                    with ctx.installing("journal"):
                        Journal(resolved.core.journal.path).subscribe(ctx)
                try:
                    await assembler.setup_all()
                    if drive is not None:
                        await drive(ctx)
                    await bus.drain()
                finally:
                    problems: list[str] = []
                    try:
                        problems.extend(await assembler.rollback())
                    finally:
                        try:
                            problems.extend(await ctx.dispose("journal"))
                        finally:
                            # The resource runtime is not owned by any plugin:
                            # its workers, poller and store close here, after
                            # dispose broadcast its deletion events and before
                            # the bus is closed so those events can settle.
                            await ctx.shutdown_resources()
                    for problem in problems:
                        print(f"coco: {problem}", file=sys.stderr)
            # Backstop, not bookkeeping: rollback already cancels every plugin's
            # task scope and shutdown_resources stops the resource runtime, and
            # nothing else may start tasks here -- this guarantees the group
            # still unwinds if that invariant is ever broken by a future change.
            # It runs after the bus context exits so an in-flight settle can
            # complete without cancellation corrupting the bus's own task group.
            tg.cancel_scope.cancel()
    except BaseExceptionGroup as group:
        # The nursery wraps everything; a CocoError from inside is the session
        # reporting its own failure, and the driver's except CocoError only
        # catches it bare. split() finds the matches through nested groups;
        # the first leaf is what surfaces.
        matches, _ = group.split(CocoError)
        if matches is not None:
            coco = matches.exceptions[0]
            while isinstance(coco, BaseExceptionGroup):
                coco = coco.exceptions[0]
            raise coco from group
        raise
