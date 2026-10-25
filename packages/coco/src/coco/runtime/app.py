"""Assembly and the startup / shutdown sequence.

Fixed order, static parts first, so a failure leaves nothing half-assembled:

    config → discover → solve → build context → start bus → setup
        → settle → tear down

The core owns no agent behaviour. It hosts the event loop, assembles whatever
plugins the profile names, and shuts down; what happens inside belongs to those
plugins.
"""

import anyio
from coco.api.config import AppConfig
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.core.plan import plan_for
from coco.runtime.assembly import Assembler


async def run_session(
    config: AppConfig,
    *,
    profile: str | None = None,
) -> None:
    """Assemble a profile, host the bus until it settles, then tear down.

    Two task groups are in play and they are not the same thing: the bus owns the
    one running its dispatcher and the actor tasks it starts on demand, and this
    function owns the one running long-lived plugin tasks registered through
    ``ctx.task``. Keeping them apart means a plugin's background work cannot keep
    the bus alive, and the bus cannot keep a plugin alive.
    """
    plan = plan_for(config, profile=profile)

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
                await bus.drain()
            finally:
                for problem in await assembler.rollback():
                    print(f"coco: {problem}")
                # Backstop, not bookkeeping: rollback already cancels every
                # plugin's task scope, and nothing else may start tasks here --
                # this guarantees the group still unwinds if that invariant is
                # ever broken by a future change.
                tg.cancel_scope.cancel()
