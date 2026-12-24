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

import time
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any, Protocol

import anyio
import msgspec

from coco.api.context import Context
from coco.api.errors import RATE_LIMITED, ProviderError
from coco.api.models import Event, EventKind, Message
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

#: The backoff's ceiling: a wait never exceeds this, however many retries.
RATE_LIMIT_CAP_SECONDS = 60.0

#: Streaming fragments coalesce per kind before they reach the bus. A fragment
#: is emitted once the buffer holds this many characters...
_DELTA_FLUSH = 64
#: ...or once this much time has passed since that kind's previous emission.
#: Per kind, the two thresholds cap the stream at roughly ten events per
#: second -- far below the bus's per-turn delivery budget; adapters stream one
#: kind at a time, so alternation does not add throughput in practice. Each
#: kind's first fragment is exempt: it is always emitted at once, so a fast
#: first token followed by a stall still shows text.
_DELTA_INTERVAL = 0.1


class DeltaCoalescer:
    """Coalesces streamed fragments into reasoning and body events.

    A provider calls :meth:`feed` synchronously on the caller's task with each
    non-empty :class:`Delta`. Kinds buffer separately, and switching kinds
    flushes the pending buffer first, so event order follows the provider's
    order -- reasoning before body text when both stream. Each kind's first
    fragment is emitted at once; afterwards a buffer is emitted when it
    reaches ``_DELTA_FLUSH`` characters or ``_DELTA_INTERVAL`` seconds have
    passed since that kind's previous emission, so a burst of fragments
    becomes one event. The caller flushes the remainder when the model call
    returns -- or, on a failure, first thing in the unwind.
    Reasoning becomes ``ASSISTANT_REASONING``, body text
    ``ASSISTANT_DELTA``; the authoritative reply travels separately in
    ``ASSISTANT_FINISHED``. Every ``REASONING`` fragment also accumulates on
    the public ``reasoning`` attribute, so the call's thinking survives the
    coalescing whole -- the events stay coalesced, the attribute does not.
    """

    def __init__(self, ctx: Context) -> None:
        self._ctx = ctx
        # Every REASONING fragment, concatenated in arrival order: the call's
        # thinking whole, whatever the coalescing did to the event stream.
        self.reasoning = ""
        self._kind: DeltaKind | None = None
        self._buffer = ""
        self._last_flush: dict[DeltaKind, float | None] = {
            DeltaKind.TEXT: None,
            DeltaKind.REASONING: None,
        }

    def feed(self, delta: Delta) -> None:
        """Accept one fragment; emit when a threshold is met."""
        if not delta.text:
            return
        # Equality, not identity: msgspec does not validate Struct
        # construction, so a Delta built with the bare string "reasoning" must
        # still compare equal to the enum member.
        if self._kind is not None and delta.kind != self._kind:
            self.flush()
        self._kind = delta.kind
        if delta.kind == DeltaKind.REASONING:
            self.reasoning += delta.text
        self._buffer += delta.text
        now = time.monotonic()
        last = self._last_flush[delta.kind]
        if last is None or len(self._buffer) >= _DELTA_FLUSH or now - last >= _DELTA_INTERVAL:
            self.flush(now)

    def flush(self, now: float | None = None) -> None:
        """Emit whatever is buffered; a no-op on an empty buffer."""
        if not self._buffer or self._kind is None:
            return
        kind = self._kind
        text, self._buffer = self._buffer, ""
        self._last_flush[kind] = time.monotonic() if now is None else now
        event = (
            EventKind.ASSISTANT_REASONING
            if kind == DeltaKind.REASONING
            else EventKind.ASSISTANT_DELTA
        )
        self._ctx.emit(Event(kind=event, detail={"text": text}))


class FailureMode(StrEnum):
    """How an injected model failure manifests."""

    RATE_LIMIT = "rate_limit"
    SERVER_ERROR = "server_error"
    TIMEOUT = "timeout"
    EMPTY_REPLY = "empty_reply"
    TRUNCATED_STREAM = "truncated_stream"


class FailureTier(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One automatic-failure tier a model's calls may inject.

    ``after`` counts completed calls before the tier arms; once armed it
    fails every ``every``-th call for ``count`` calls (``0`` never disarms).
    ``mode`` names the failure, ``status`` overrides the HTTP status of the
    HTTP modes (``0`` keeps the mode's default), and ``seconds`` is the
    timeout mode's wait. A spec only carries the declaration; the adapter or
    a wrapper performs the injection.
    """

    mode: FailureMode
    after: int = 0
    every: int = 1
    count: int = 1
    status: int = 0
    seconds: float = 0.0


class CachePolicy(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Prompt-cache policy for one model call.

    Disabled by default. ``ttl`` selects the cache lifetime where the wire
    supports one (Anthropic: ``"5m"`` or ``"1h"``); ``retention`` selects the
    provider's retention mode where supported (OpenAI: ``"in_memory"`` or
    ``"24h"``); ``key`` is an optional stable routing key (OpenAI's
    ``prompt_cache_key``). Empty option strings leave the provider default.
    """

    enabled: bool = False
    ttl: str = ""
    retention: str = ""
    key: str = ""


#: Request keys the adapters manage for prompt caching; ``params`` may not set
#: them.
CACHE_RESERVED_PARAMS = frozenset(
    {"cache_control", "prompt_cache_key", "prompt_cache_retention"}
)


class ModelSpec(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One fully resolved model call.

    ``id`` is the wire model id. An empty ``url`` means the adapter's own
    default endpoint; an empty ``secret`` means no credential. ``headers`` and
    ``timeout`` are connection settings. ``extra_body`` goes to the SDK's
    provider-specific request body; ``params`` are request parameters such as
    ``max_tokens`` or ``temperature``, forwarded under the names the wire API
    uses. ``system`` is the turn's system prompt, assembled by the caller from
    the ``system_context`` extension point; each adapter maps it to its wire
    slot (Anthropic's top-level ``system``, a leading system message on Chat
    Completions, ``instructions`` on the Responses API). Empty means the
    request carries none. ``failure_tiers`` declares automatic failures for
    fault injection; an empty tuple injects none. ``cache`` selects prompt
    caching; ``None`` means off and leaves request bodies unchanged.
    """

    id: str
    url: str = ""
    secret: str = ""
    headers: dict[str, str] = {}
    timeout: float | None = None
    extra_body: dict[str, Any] = {}
    params: dict[str, Any] = {}
    system: str = ""
    failure_tiers: tuple[FailureTier, ...] = ()
    cache: CachePolicy | None = None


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


async def complete_with_policy(
    model: Model,
    messages: Sequence[Message],
    *,
    spec: ModelSpec,
    tools: Sequence[Tool] | None = None,
    on_delta: DeltaSink | None = None,
    retries: int,
    base_seconds: float,
    on_attempt: Callable[[], None] | None = None,
    on_wait: Callable[[int], None] | None = None,
) -> Message:
    """One model call under the shared rate-limit policy.

    A rate limit (HTTP 429) is the provider saying *later*, not *never*: the
    call waits ``base_seconds``, doubling per wait, and tries again, up to
    ``retries`` waits (``0`` disables the wait). The delay is capped at
    :data:`RATE_LIMIT_CAP_SECONDS`, however the base is configured. Any other
    failure -- auth, billing, a 5xx, or a reply that breaks the contract --
    propagates on the first try: waiting heals none of those.

    ``on_attempt`` runs before every attempt, the first included, so a caller
    counts the calls a retry multiplies. ``on_wait`` runs before each wait with
    that wait's 1-based number, so a caller can trace it.

    This is the transport policy only. A semantic retry -- an empty reply, a
    truncated one -- belongs to the caller, which alone can judge the reply.
    """
    batch = list(messages)
    waits = 0
    while True:
        if on_attempt is not None:
            on_attempt()
        try:
            return await model.complete(batch, spec=spec, tools=tools, on_delta=on_delta)
        except ProviderError as exc:
            if exc.reason != RATE_LIMITED or waits >= retries:
                raise
            waits += 1
            if on_wait is not None:
                on_wait(waits)
            delay = min(base_seconds * 2 ** (waits - 1), RATE_LIMIT_CAP_SECONDS)
            await anyio.sleep(delay)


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
