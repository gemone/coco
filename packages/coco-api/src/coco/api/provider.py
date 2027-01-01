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

import contextlib
import importlib.metadata
import time
from collections.abc import AsyncIterator, Callable, Sequence
from enum import StrEnum
from typing import Any, Never, Protocol

import anyio
import msgspec

from coco.api.context import Context
from coco.api.errors import AUTH, BILLING, RATE_LIMITED, SERVER, ProviderError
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

    def reset(self) -> None:
        """Drop all accumulated state so the next fragment starts fresh.

        A timed-out attempt's reasoning and buffered tail must not ride into
        a retry's committed reply: the loop calls this before restarting the
        call, so ``reasoning`` holds only the successful attempt's thinking
        and the retry's stream starts clean.
        """
        self.reasoning = ""
        self._kind = None
        self._buffer = ""
        self._last_flush = {DeltaKind.TEXT: None, DeltaKind.REASONING: None}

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


#: The HTTP status each HTTP failure mode injects when ``FailureTier.status``
#: is ``0``.
_FAILURE_STATUS = {
    FailureMode.RATE_LIMIT: 429,
    FailureMode.SERVER_ERROR: 500,
}

#: The normalized ``ProviderError.reason`` each HTTP failure mode injects.
_FAILURE_REASON = {
    FailureMode.RATE_LIMIT: RATE_LIMITED,
    FailureMode.SERVER_ERROR: SERVER,
}

#: The partial body a :attr:`FailureMode.TRUNCATED_STREAM` reply carries. The
#: reply is also marked ``finish_reason="length"``, so a caller can tell a cut
#: stream from a complete one.
TRUNCATED_REPLY_TEXT = "(truncated)"


class FailureInjector:
    """The one owner of ``ModelSpec.failure_tiers`` for an adapter.

    Each adapter keeps one injector and calls :meth:`inject` before it builds
    or streams a wire request. Calls are counted per model: the key is the
    spec's wire id and endpoint, so one model's calls never disturb another's.
    A tier arms after ``after`` completed calls, then fires on every
    ``every``-th call for ``count`` calls -- its first failure on the
    ``after``-th call (0-based), the next ``every`` calls later, and so on
    until ``count`` failures have been injected; ``count == 0`` never
    disarms. An injected failure is raised or answered before any SDK call,
    so it never reaches the network.

    :meth:`inject` raises :class:`ProviderError` for the HTTP and timeout
    modes (after waiting ``seconds`` for the timeout mode), and returns the
    reply for the reply modes: an empty :class:`Message` for
    :attr:`FailureMode.EMPTY_REPLY`, and a partial reply with body
    :data:`TRUNCATED_REPLY_TEXT` and ``finish_reason="length"`` for
    :attr:`FailureMode.TRUNCATED_STREAM`. It returns ``None`` on a normal
    call.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._calls: dict[str, int] = {}
        #: Per (model key, tier index) state: how many calls were seen since
        #: the tier armed, how many failures it has injected, and whether it
        #: has armed (``after`` reached).
        self._armed: dict[tuple[str, int], int] = {}
        self._injected: dict[tuple[str, int], int] = {}
        self._next: dict[tuple[str, int], int] = {}

    def _key(self, spec: ModelSpec) -> str:
        """The counter a model's calls share: its wire id and endpoint."""
        return f"{spec.id}\x00{spec.url}"

    async def inject(
        self, spec: ModelSpec, *, on_delta: DeltaSink | None = None
    ) -> Message | None:
        """Account for one call and inject the first armed tier that fires.

        Returns ``None`` on a normal call (the caller reaches the wire), or
        the reply a reply mode produces -- the caller returns it without
        touching the wire. A truncated reply streams its partial body to
        ``on_delta`` first when the caller asked for streaming. HTTP and
        timeout modes raise :class:`ProviderError`.
        """
        tiers = spec.failure_tiers
        if not tiers:
            return None
        key = self._key(spec)
        call = self._calls.get(key, 0)
        self._calls[key] = call + 1
        for index, tier in enumerate(tiers):
            state = (key, index)
            if state not in self._armed:
                if call < tier.after:
                    continue
                self._armed[state] = call
                self._next[state] = call
            if call != self._next[state]:
                continue
            injected = self._injected.get(state, 0)
            if tier.count and injected >= tier.count:
                continue
            self._injected[state] = injected + 1
            self._next[state] = call + tier.every
            outcome = await self._fire(tier, on_delta)
            if outcome is not None:
                return outcome
        return None

    async def _fire(
        self, tier: FailureTier, on_delta: DeltaSink | None
    ) -> Message | None:
        """Perform one tier's failure: raise, wait and raise, or answer."""
        if tier.mode in _FAILURE_STATUS:
            status = tier.status or _FAILURE_STATUS[tier.mode]
            raise ProviderError(
                f"{self._label}: injected {tier.mode.value} failure (HTTP {status})",
                status=status,
                reason=_FAILURE_REASON[tier.mode],
            )
        if tier.mode is FailureMode.TIMEOUT:
            if tier.seconds > 0:
                await anyio.sleep(tier.seconds)
            raise ProviderError(
                f"{self._label}: injected timeout failure after {tier.seconds:g}s",
                reason="timeout",
            )
        if tier.mode is FailureMode.EMPTY_REPLY:
            return Message.agent("")
        if on_delta is not None:
            on_delta(Delta(kind=DeltaKind.TEXT, text=TRUNCATED_REPLY_TEXT))
        return msgspec.structs.replace(
            Message.agent(TRUNCATED_REPLY_TEXT), finish_reason="length"
        )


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


#: The credential placeholder for a keyless endpoint: the SDK requires a key,
#: but a local endpoint speaks no auth.
NO_CREDENTIAL = "not-needed"


def _version() -> str:
    """The coco distribution's version, for the user agent; ``"0"`` if missing."""
    try:
        return importlib.metadata.version("coco")
    except importlib.metadata.PackageNotFoundError:
        return "0"


#: The user agent the adapters send unless a spec's headers override it.
USER_AGENT = f"coco/{_version()}"


def status_of(exc: Exception) -> int | None:
    """The HTTP status the SDK carried, when it carried one."""
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def status_reason(status: int | None) -> str | None:
    """The normalized failure category an HTTP status names, if any."""
    if status == 429:
        return RATE_LIMITED
    if status == 402:
        return BILLING
    if status in (401, 403):
        return AUTH
    if status is not None and status >= 500:
        return SERVER
    return None


def raise_provider_error(
    label: str,
    exc: Exception,
    *,
    reason_of: Callable[[int | None, Exception], str | None],
) -> Never:
    """Wrap one SDK failure with its status and normalized reason, the SDK
    exception chained.

    ``reason_of`` is the adapter's own classifier: it starts from the shared
    :func:`status_reason` ladder and adds the adapter's per-wire checks.
    """
    status = status_of(exc)
    raise ProviderError(
        f"{label}: {exc}", status=status, reason=reason_of(status, exc)
    ) from exc


async def close_stream(stream: Any) -> None:
    """Close a response stream, shielded from the cancellation it may face."""
    with anyio.CancelScope(shield=True):
        with contextlib.suppress(Exception):
            await stream.close()


async def iterate_stream(
    stream: Any,
    label: str,
    *,
    reason_of: Callable[[int | None, Exception], str | None],
) -> AsyncIterator[Any]:
    """Iterate a response stream, naming the adapter in iteration failures.

    ``Cancelled`` is a :class:`BaseException`, not an :class:`Exception`, so a
    cancelled turn passes through instead of turning into a provider error.
    """
    try:
        async for item in stream:
            yield item
    except Exception as exc:
        raise_provider_error(label, exc, reason_of=reason_of)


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
