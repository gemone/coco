"""The provider facade: the contract every model backend adapts to.

A provider is its own distribution and depends only on ``coco-api``: it
implements this protocol and registers as a plugin providing ``Model`` under
its own name. That name is a wire interface (``openai``, ``anthropic``), not a
vendor or a model: one interface serves any endpoint that speaks it. Consumers
choose an implementation by name -- never through a configuration default --
and pass a fully resolved :class:`ModelSpec` for one call. The provider does no
configuration lookup, so a model configured after the assembly started is
callable without a restart.
"""

from collections.abc import Sequence
from typing import Any, Protocol

import msgspec

from coco.api.context import Context
from coco.api.models import Message
from coco.api.plugin import Plugin
from coco.api.tools import Tool


class ModelSpec(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One fully resolved model call.

    ``id`` is the wire model id. An empty ``url`` means the adapter's own
    default endpoint; an empty ``secret`` means no credential. ``headers`` and
    ``timeout`` are connection settings. ``extra_body`` goes to the SDK's
    provider-specific request body; ``params`` are request parameters such as
    ``max_tokens`` or ``temperature``, forwarded under the names the wire API
    uses.
    """

    id: str
    url: str = ""
    secret: str = ""
    headers: dict[str, str] = {}
    timeout: float | None = None
    extra_body: dict[str, Any] = {}
    params: dict[str, Any] = {}


class Model(Protocol):
    """One wire interface, one shape: conversation in, one reply out.

    ``spec`` is the resolved call, not a configuration name: the caller owns
    selection and configuration, the provider maps the spec and messages to its
    wire format. Appending the reply to the session is the caller's job (the
    loop's), not the provider's.

    ``tools`` is the aggregated toolset the loop collected for the turn; the
    provider serializes it to its wire format. ``None`` or empty means the
    provider sends none.
    """

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
    ) -> Message: ...


class FacadePlugin(Plugin):
    """Base for provider plugins: one capability, one name, self-registering.

    ``provides`` must be exactly one ``(capability, name)`` pair; ``setup``
    registers the plugin itself under that name, so subclasses that add their
    own ``setup`` must call ``super().setup(ctx)``. Setup reads no model
    configuration and checks no credential: an adapter is a wire interface, and
    a session may assemble several before any of them is selected.
    """

    async def setup(self, ctx: Context) -> None:
        capability, impl = type(self).provides[0]
        ctx.provide(capability, impl, self)
