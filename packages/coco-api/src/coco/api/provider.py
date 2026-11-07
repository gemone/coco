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

from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any, Protocol

import msgspec

from coco.api.context import Context
from coco.api.models import Message
from coco.api.plugin import Plugin
from coco.api.tools import Tool


class DeltaKind(StrEnum):
    """Which stream of a model call a fragment belongs to."""

    TEXT = "text"
    REASONING = "reasoning"


class Delta(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One streamed fragment of a model call.

    ``kind`` selects the channel: ``TEXT`` is the reply body, ``REASONING`` is
    the model's thinking. Reasoning is display-only: it never enters the
    authoritative reply and may be absent entirely.
    """

    kind: DeltaKind
    text: str


#: Receives one streamed fragment at a time. A provider given one calls it
#: synchronously on the caller's task; see :class:`Model`.
DeltaSink = Callable[[Delta], None]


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

    ``on_delta`` opts into streaming: with a sink the adapter sends a streaming
    request and calls it once per non-empty :class:`Delta`, in the order the
    model produced them -- reasoning before body text when both stream -- on
    the caller's task, the event-loop thread, so the sink must return quickly.
    ``Delta.kind`` separates the reply body (``TEXT``) from the model's
    thinking (``REASONING``). An exception the sink raises propagates
    unchanged, never wrapped as ``ProviderError``. With ``None`` the request is
    the plain non-streaming one. The returned ``Message`` is authoritative
    either way: it carries the complete reply body -- never the reasoning --
    which the caller should prefer over the accumulated fragments.
    """

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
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
