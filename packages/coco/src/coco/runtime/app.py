"""Assembly and the startup / shutdown sequence.

Fixed order, static parts first, so a failure leaves nothing half-assembled:

    config → discover → solve → build context → start bus → setup
        → settle → tear down

The core owns no agent behaviour. It hosts the event loop, assembles whatever
plugins the profile names, and shuts down; what happens inside belongs to those
plugins.
"""

import anyio
from collections.abc import Awaitable, Callable, Sequence
from coco.api.config import AppConfig
from coco.api.errors import CocoError
from coco.api.plugin import Plugin
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.plan import plan_for
from coco.runtime.assembly import Assembler


async def run_session(
    config: AppConfig,
    *,
    profile: str | None = None,
    drive: Callable[[RealContext], Awaitable[None]] | None = None,
    plugins: Sequence[type[Plugin]] = (),
) -> None:
    """Assemble a profile, host the bus until it settles, then tear down.

    ``drive`` is the driver's collaboration point: awaited with the assembled
    context between setup and the final drain. A chat loop runs here -- it can
    emit, select and subscribe like any setup-time code, and its events still
    settle before teardown. Without it the session hosts an idle bus until
    interrupted, which is what ``coco run`` does.

    ``plugins`` are driver-injected plugins: each class joins the plan as
    ``chat:<ClassName>`` from the ``driver`` distribution -- same ownership,
    disposal, rollback as discovered ones.

    Two task groups are in play and they are not the same thing: the bus owns the
    one running its dispatcher and the actor tasks it starts on demand, and this
    function owns the one running long-lived plugin tasks registered through
    ``ctx.task``. Keeping them apart means a plugin's background work cannot keep
    the bus alive, and the bus cannot keep a plugin alive.
    """
    extra = {
        f"chat:{cls.__name__}": Discovered(key=f"chat:{cls.__name__}", cls=cls, dist="driver")
        for cls in plugins
    }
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
                try:
                    await assembler.setup_all()
                    if drive is not None:
                        await drive(ctx)
                    await bus.drain()
                finally:
                    for problem in await assembler.rollback():
                        print(f"coco: {problem}")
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
