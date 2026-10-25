"""Lifecycle: install, roll back, shut down.

This is runtime's job, not the core's. Core owns the registries — the capability
table, the hook registry, the ownership ledger — because those are what a plugin
registers into. Runtime owns the *sequence*: what order plugins are set up in,
what happens when one fails, and how the process comes down.

The split is worth keeping because the two are separable questions. Core answers
"which plugin owns this registration"; runtime answers "when does it run and when
does it get undone".
"""

import anyio
from coco.api.errors import PluginSetupError
from coco.api.plugin import Plugin
from coco.core.constants import SHUTDOWN_GRACE
from coco.core.context import RealContext
from coco.core.resolve import Plan


class Assembler:
    def __init__(self, ctx: RealContext, plan: Plan) -> None:
        self._ctx = ctx
        self._plan = plan
        self._loaded: list[tuple[str, Plugin]] = []

    async def setup_all(self) -> None:
        """Set up plugins one at a time, in resolved order.

        Resolution already ran, so a failure here is the plugin's own doing.
        Everything installed so far is undone before the error surfaces, which is
        why the process never sits in a half-assembled state.
        """
        for entry in self._plan.order:
            plugin = entry.cls()
            try:
                with self._ctx.installing(entry.key):
                    await plugin.setup(self._ctx)
            except Exception as exc:
                # The plugin that failed is not in _loaded, but it may already own
                # registrations. Dispose it explicitly, so a caught setup failure
                # does not leave a half-initialised implementation selectable.
                cleanup = await self._ctx.dispose(entry.key)
                # Rollback problems belong in the failure report, not the bin:
                # "setup failed" plus "and the cleanup also failed" is a different
                # situation from setup failing cleanly.
                cleanup += await self.rollback()
                detail = f"plugin {entry.key!r} failed during setup: {exc}"
                if cleanup:
                    detail += "; rollback also reported: " + "; ".join(cleanup)
                raise PluginSetupError(detail) from exc
            self._loaded.append((entry.key, plugin))

    async def rollback(self) -> list[str]:
        """Undo every setup, newest first, behind a shield and within the budget.

        The nesting order matters. A shielded scope refuses *all* cancellation
        from outside it, including the deadline of an enclosing ``move_on_after``
        -- so the shield sits outside the budget, never inside it. Every entry
        point goes through this one path, which is what bounds them all: a
        failed startup rolls back while its caller may already be cancelling,
        and a plugin whose teardown blocks forever cannot hang either.
        """
        if not self._loaded:
            return []
        problems: list[str] = []
        with anyio.CancelScope(shield=True):
            with anyio.move_on_after(SHUTDOWN_GRACE) as guard:
                for key, plugin in reversed(self._loaded):
                    try:
                        with self._ctx.installing(key):
                            await plugin.teardown()
                    except Exception as exc:
                        problems.append(f"{key}: teardown failed: {exc!r}")
                    problems.extend(await self._ctx.dispose(key))
            if guard.cancelled_caught:
                problems.append("rollback exceeded its budget; cleanup may be incomplete")
        self._loaded.clear()
        return problems
