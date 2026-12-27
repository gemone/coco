"""Generic status-item and notice publishing over the resource contract.

The core defines the ``core/StatusItem`` and ``core/Notice`` kinds; the
plugins that contribute them share these two functions so create, no-op and
patch-on-change behave the same everywhere. Error policy stays at the call
site: a best-effort caller wraps the awaited call in ``try``/``except``.

The runtime maps a kind whose scope is assembly but has no name to the
runtime id; every other case uses the name passed here.
"""

import uuid

from coco.api.context import Context
from coco.api.resources import ResourceIntent

STATUS_ITEM_KIND = "core/StatusItem"
NOTICE_KIND = "core/Notice"


async def publish_status(ctx: Context, status_id: str, enabled: bool) -> None:
    """Publish one ``core/StatusItem`` for ``status_id``.

    Creates the item, or patches the existing one against its current
    ``resource_version`` when the spec differs. A repeated publish with the
    same spec is a no-op.
    """
    spec = {
        "id": status_id,
        "value": "on" if enabled else "off",
        "active": enabled,
    }
    reply = await ctx.apply_resource_intent(
        ResourceIntent(op="create", kind=STATUS_ITEM_KIND, name=status_id, spec=spec)
    )
    if reply.ok:
        return
    current = ctx.resources.get(STATUS_ITEM_KIND, "", status_id)
    if current is not None and dict(current.spec) != spec:
        await ctx.apply_resource_intent(
            ResourceIntent(
                op="patch",
                kind=STATUS_ITEM_KIND,
                name=status_id,
                spec=spec,
                resource_version=current.metadata.resource_version,
            )
        )


async def publish_notice(ctx: Context, source: str, level: str, text: str) -> None:
    """Publish one ``core/Notice`` with a unique name under ``source``."""
    await ctx.apply_resource_intent(
        ResourceIntent(
            op="create",
            kind=NOTICE_KIND,
            name=f"{source}-{uuid.uuid4().hex[:12]}",
            spec={
                "level": level,
                "text": text,
                "source": source,
                "session": None,
                "dismissed": False,
            },
        )
    )
