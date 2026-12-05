"""Assembly and the startup / shutdown sequence.

Fixed order, static parts first, so a failure leaves nothing half-assembled:

    config → discover → solve → build context → start bus → setup
        → settle → tear down

The core owns no agent behaviour. It hosts the event loop, assembles whatever
plugins the profile names, and shuts down; what happens inside belongs to those
plugins.
"""

import anyio
from collections.abc import Awaitable, Callable, Mapping
from coco.api.config import AppConfig
from coco.api.errors import CocoError
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.plan import plan_for
from coco.runtime.assembly import Assembler
from coco.runtime.journal import Journal


async def run_session(
    config: AppConfig,
    *,
    profile: str | None = None,
    drive: Callable[[RealContext], Awaitable[None]] | None = None,
    extra: Mapping[str, Discovered] | None = None,
) -> None:
    """Assemble a profile, host the bus until it settles, then tear down.

    ``drive`` is the driver's collaboration point: awaited with the assembled
    context between setup and the final drain. A chat loop runs here -- it can
    emit, select and subscribe like any setup-time code, and its events still
    settle before teardown. Without it the session hosts an idle bus until
    interrupted, which is what ``coco run`` does.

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
    plan = plan_for(config, profile=profile, extra=extra)

    try:
        async with anyio.create_task_group() as tg:
            bus = EventBus(
                on_error=lambda event, exc: print(f"coco: subscriber failed on {event.kind}: {exc!r}")
            )
            ctx = RealContext(plan=plan, config=config, bus=bus, task_group=tg)
            assembler = Assembler(ctx, plan)

            async with bus:
                # Drain may raise; the cleanup report must not be lost when it
                # does, so it is printed from the finally rather than after it.
                journal = Journal(config.core.journal.enabled, config.core.journal.path)
                if journal.on:
                    # The journal is the runtime's own subscriber: owned like a
                    # plugin's, so dispose() unwinds it, and wired before the
                    # plugins so the record starts at the first event.
                    with ctx.installing("journal"):
                        journal.subscribe(ctx)
                try:
                    await assembler.setup_all()
                    if drive is not None:
                        await drive(ctx)
                    await bus.drain()
                finally:
                    for problem in await assembler.rollback():
                        print(f"coco: {problem}")
                    await ctx.dispose("journal")
                    # Backstop, not bookkeeping: rollback already cancels every
                    # plugin's task scope, and nothing else may start tasks here --
                    # this guarantees the group still unwinds if that invariant is
                    # ever broken by a future change.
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
