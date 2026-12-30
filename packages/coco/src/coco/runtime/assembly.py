"""Lifecycle: install, roll back, shut down.

This is runtime's job, not the core's. Core owns the registries — the capability
table, the hook registry, the ownership ledger — because those are what a plugin
registers into. Runtime owns the *sequence*: what order plugins are set up in,
what happens when one fails, and how the process comes down.

The split is worth keeping because the two are separable questions. Core answers
"which plugin owns this registration"; runtime answers "when does it run and when
does it get undone".
"""

from collections.abc import Iterator
from contextlib import contextmanager

import anyio
from coco.api.config import AppConfig
from coco.api.errors import CocoError, PluginSetupError
from coco.api.plugin import Plugin
from coco.core.constants import SHUTDOWN_GRACE
from coco.core.context import RealContext
from coco.core.resolve import Plan


class Assembler:
    def __init__(self, ctx: RealContext, plan: Plan) -> None:
        self._ctx = ctx
        self._plan = plan
        self._loaded: list[tuple[str, Plugin]] = []

    async def _teardown_plugin(self, key: str, plugin: Plugin) -> list[str]:
        """Tear down one plugin and dispose its registrations; collect problems."""
        problems: list[str] = []
        try:
            with self._ctx.installing(key):
                await plugin.teardown()
        except Exception as exc:
            problems.append(f"{key}: teardown failed: {exc!r}")
        problems.extend(await self._ctx.dispose(key))
        return problems

    @contextmanager
    def _bounded_cleanup(self, problems: list[str], *, what: str) -> Iterator[None]:
        """Run cleanup behind a shield and within ``SHUTDOWN_GRACE``.

        The nesting order matters. A shielded scope refuses *all* cancellation
        from outside it, including the deadline of an enclosing ``move_on_after``
        -- so the shield sits outside the budget, never inside it. Every teardown
        entry point goes through this one path, which is what bounds them all.
        """
        with anyio.CancelScope(shield=True):
            with anyio.move_on_after(SHUTDOWN_GRACE) as guard:
                yield
            if guard.cancelled_caught:
                problems.append(f"{what} exceeded its budget; cleanup may be incomplete")

    async def setup_all(self) -> None:
        """Set up plugins one at a time, in resolved order.

        Resolution already ran, so a failure here is the plugin's own doing.
        Everything installed so far is undone before the error surfaces, which is
        why the process never sits in a half-assembled state.
        """
        for entry in self._plan.order:
            try:
                plugin = entry.build()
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

        A failed startup rolls back while its caller may already be cancelling,
        and a plugin whose teardown blocks forever cannot hang either.
        """
        if not self._loaded:
            return []
        problems: list[str] = []
        with self._bounded_cleanup(problems, what="rollback"):
            for key, plugin in reversed(self._loaded):
                problems.extend(await self._teardown_plugin(key, plugin))
        self._loaded.clear()
        return problems

    async def switch_plan(self, plan: Plan, config: AppConfig) -> list[str]:
        """Switch a live assembly to ``plan`` without rebuilding the process.

        ``plan`` and ``config`` must already be resolved and validated; nothing
        is torn down until they exist. Plugins kept across both profiles (same
        key and class, unchanged effective section) retain their instance,
        registrations, tasks and state; removed plugins are torn down newest
        first, behind a shield and within the shutdown budget; added plugins
        are set up in the new resolved order. A failure while setting up an
        added plugin rolls the added plugins back and restores the previous
        profile's removed plugins before raising, under the same budget.

        Returns teardown/cleanup problems from plugins that were removed,
        including a budget problem if teardown did not finish in time.
        Planning failures are raised by the caller before any mutation here.
        """
        old_plan = self._plan
        old_config = self._ctx.app_config
        old_entries = {entry.key: entry for entry in old_plan.order}
        new_entries = {entry.key: entry for entry in plan.order}
        loaded = dict(self._loaded)
        if set(loaded) != set(old_entries):
            raise CocoError("cannot switch profiles while the assembly is not fully set up")

        kept: set[str] = {
            key
            for key in old_entries.keys() & new_entries.keys()
            if old_entries[key].cls is new_entries[key].cls
            and old_plan.plugin_config.get(key) == plan.plugin_config.get(key)
        }
        removed = [
            old_entries[entry.key]
            for entry in reversed(old_plan.order)
            if entry.key not in kept
        ]
        added = [entry for entry in plan.order if entry.key not in kept]
        problems: list[str] = []

        if removed:
            to_teardown = [(entry.key, loaded.pop(entry.key)) for entry in removed]
            with self._bounded_cleanup(problems, what="teardown"):
                for key, plugin in to_teardown:
                    problems.extend(await self._teardown_plugin(key, plugin))

        self._ctx.apply_plan(plan, config)
        added_loaded: list[tuple[str, Plugin]] = []
        for entry in added:
            cleanup: list[str] = []
            restore: list[str] = []
            try:
                plugin = entry.build()
                with self._ctx.installing(entry.key):
                    await plugin.setup(self._ctx)
            except BaseException as exc:
                with self._bounded_cleanup(cleanup, what="rollback"):
                    cleanup.extend(await self._ctx.dispose(entry.key))
                    cleanup.extend(await self._rollback_entries(added_loaded))
                    restore = await self._restore_plan(old_plan, old_config, loaded, kept)
                if not isinstance(exc, Exception):
                    raise
                detail = f"plugin {entry.key!r} failed during profile switch: {exc}"
                if cleanup:
                    detail += "; rollback also reported: " + "; ".join(cleanup)
                if restore:
                    detail += "; restoring old profile also reported: " + "; ".join(restore)
                raise PluginSetupError(detail) from exc
            added_loaded.append((entry.key, plugin))

        loaded.update(added_loaded)
        self._plan = plan
        self._loaded = [
            (entry.key, loaded[entry.key])
            for entry in plan.order
            if entry.key in loaded
        ]
        problems.extend(self._ctx.reorder_hooks([entry.key for entry in plan.order]))
        return problems

    async def _rollback_entries(self, entries: list[tuple[str, Plugin]]) -> list[str]:
        problems: list[str] = []
        for key, plugin in reversed(entries):
            problems.extend(await self._teardown_plugin(key, plugin))
        return problems

    async def _restore_plan(
        self,
        old_plan: Plan,
        old_config: AppConfig,
        kept_loaded: dict[str, Plugin],
        kept: set[str],
    ) -> list[str]:
        """Best-effort restore of the previous profile after a failed switch."""
        self._ctx.apply_plan(old_plan, old_config)
        problems: list[str] = []
        restored: dict[str, Plugin] = dict(kept_loaded)
        for entry in old_plan.order:
            if entry.key in kept:
                continue
            try:
                plugin = entry.build()
                with self._ctx.installing(entry.key):
                    await plugin.setup(self._ctx)
            except Exception as exc:
                problems.append(f"{entry.key}: restore failed: {exc!r}")
                problems.extend(await self._ctx.dispose(entry.key))
                continue
            restored[entry.key] = plugin
        self._plan = old_plan
        self._loaded = [
            (entry.key, restored[entry.key])
            for entry in old_plan.order
            if entry.key in restored
        ]
        problems.extend(self._ctx.reorder_hooks([entry.key for entry in old_plan.order]))
        return problems
