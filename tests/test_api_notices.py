"""The contract's shared status/notice publishers.

``publish_status`` and ``publish_notice`` write ``core/StatusItem`` and
``core/Notice`` through the resource API. These tests drive them over a real
context with the core's builtin kinds: create, an unchanged repeat is a no-op,
and a changed status patches against the current version.
"""

from __future__ import annotations

import pytest
from coco.api.config import AppConfig
from coco.api.notices import publish_notice, publish_status

from conftest import TEST_PROFILE, assembly
from coco.core.resolve import solve

pytestmark = pytest.mark.anyio


async def test_publish_status_creates_then_patches_only_on_a_changed_spec() -> None:
    plan = solve([], {}, AppConfig(), TEST_PROFILE)
    async with assembly(plan, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()

        await publish_status(ctx, "auto-review", True)
        created = ctx.resources.get("core/StatusItem", "", "auto-review")
        assert created is not None
        assert dict(created.spec) == {"id": "auto-review", "value": "on", "active": True}

        await publish_status(ctx, "auto-review", True)
        repeated = ctx.resources.get("core/StatusItem", "", "auto-review")
        assert repeated is not None
        assert (
            repeated.metadata.resource_version
            == created.metadata.resource_version
        ), "an existing spec that already matches is a no-op"

        await publish_status(ctx, "auto-review", False)
        patched = ctx.resources.get("core/StatusItem", "", "auto-review")
        assert patched is not None
        assert dict(patched.spec) == {"id": "auto-review", "value": "off", "active": False}
        assert patched.metadata.resource_version > created.metadata.resource_version


async def test_publish_notice_names_the_notice_after_its_source() -> None:
    plan = solve([], {}, AppConfig(), TEST_PROFILE)
    async with assembly(plan, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()

        await publish_notice(ctx, "monitor", "info", "write /app/out.json")
        await publish_notice(ctx, "monitor", "warning", "gateway down")

        items, _ = ctx.list_resources(kind="core/Notice")
        assert len(items) == 2
        names = {item.metadata.name for item in items}
        assert all(name.startswith("monitor-") for name in names)
        assert len({name.rsplit("-", 1)[1] for name in names}) == 2
        assert all(len(name.rsplit("-", 1)[1]) == 12 for name in names)
        assert {item.spec["source"] for item in items} == {"monitor"}
        assert {item.spec["level"] for item in items} == {"info", "warning"}
        assert all(item.spec["dismissed"] is False for item in items)
        assert all(item.spec["session"] is None for item in items)
