"""The Anthropic Messages API adapter.

One plugin providing ``Model`` under its own name. It is a stateless wire
interface: the caller resolves a :class:`coco.api.provider.ModelSpec` for one
call and the adapter maps it to the SDK -- endpoint, credential, headers,
timeout and request parameters all arrive with the spec. No configuration is
read here, so a model configured after setup is callable without a restart.
Wire mapping lives in the convert module so tests pin it without a client or a
network.
"""

import contextlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

lazy import anthropic
from coco.api.context import Context
from coco.api.errors import CONTEXT_OVERFLOW, RATE_LIMITED, ProviderError
from coco.api.models import Message
from coco.api.provider import (
    CACHE_RESERVED_PARAMS,
    NO_CREDENTIAL,
    USER_AGENT,
    DeltaSink,
    FacadePlugin,
    FailureInjector,
    Model,
    ModelSpec,
    close_stream,
    iterate_stream,
    raise_provider_error,
    status_reason,
)
from coco.api.tools import Tool

from coco.provider_anthropic.convert import (
    MessagesStreamAccumulator,
    cache_control,
    from_messages_response,
    to_messages,
    to_tools,
)

DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TIMEOUT = 120.0

#: Request keys the adapter builds itself; a spec's ``params`` may not set them.
_RESERVED_PARAMS = frozenset(
    {
        "model",
        "messages",
        "input",
        "tools",
        "timeout",
        "extra_body",
        "stream",
        "system",
        "instructions",
        *CACHE_RESERVED_PARAMS,
    }
)

def _reason_of(status: int | None, exc: Exception) -> str | None:
    """The normalized failure category. Status first; a gateway that spells a
    signal in the message without a status still yields one."""
    if reason := status_reason(status):
        return reason
    code, message = _error_fields(exc)
    text = f"{message} {exc!s}".lower()
    if code.lower() in _OVERFLOW_CODES or any(marker in text for marker in _OVERFLOW_MARKERS):
        return CONTEXT_OVERFLOW
    if "quota" in text or "rate limit" in text or "rate_limit" in text:
        return RATE_LIMITED
    return None


#: Structured error codes an Anthropic-compatible endpoint uses for a prompt
#: that exceeds the model's context window.
_OVERFLOW_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_overflow",
        "prompt_too_long",
        "request_too_large",
    }
)

#: Message fragments that name the same condition when the endpoint carries no
#: structured code (or spells it only in ``error.message``).
_OVERFLOW_MARKERS = (
    "prompt is too long",
    "context_length_exceeded",
    "context length",
    "maximum context length",
    "too many tokens",
    "input is too long",
    "reduce the length of the messages",
    "exceeds the context window",
)


def _error_fields(exc: Exception) -> tuple[str, str]:
    """The structured error code and message the SDK exception carries.

    ``APIStatusError.body`` holds the decoded JSON body; the error detail sits
    under ``error`` with a ``type`` (Anthropic's structured code) and a
    ``message``. A gateway that nests a ``code`` instead is read the same way.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        nested = body.get("error")
        error: Mapping[str, Any] = nested if isinstance(nested, Mapping) else body
        code = error.get("code") or error.get("type") or ""
        message = error.get("message") or ""
        return str(code), str(message)
    code = getattr(exc, "code", None) or getattr(exc, "type", None) or ""
    return str(code), ""


class AnthropicModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"anthropic"``: the Messages API.

    A stateless wire interface: every call carries its own spec, so setup reads
    no configuration and checks no credential. ``max_tokens`` is required by
    the API, so the adapter supplies its default when the spec's parameters do
    not.
    """

    provides = ((Model, "anthropic"),)

    def __init__(self) -> None:
        self._secret: Callable[[str], str | None] | None = None
        self._clients: dict[tuple[str, str, str, tuple[tuple[str, str], ...]], Any] = {}
        self._failures = FailureInjector(self._label)

    @property
    def _label(self) -> str:
        """The plugin's own name (its error-message prefix): the second half
        of its ``provides`` declaration."""
        return str(type(self).provides[0][1])

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._secret = ctx.secret
        ctx.on_shutdown(self._close_clients)

    async def _close_clients(self) -> None:
        """Close every cached client and empty the cache.

        A client without ``close``, or one that fails to close, is ignored:
        shutdown has nothing left to report to.
        """
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            with contextlib.suppress(Exception):
                await client.close()

    def _key(self, spec: ModelSpec) -> str:
        """The credential the spec names; a keyless endpoint gets a placeholder."""
        if not spec.secret:
            return NO_CREDENTIAL
        assert self._secret is not None
        key = self._secret(spec.secret)
        if key is None:
            raise ProviderError(
                f"{self._label}: no credential {spec.secret!r}; set it with coco secret set"
            )
        return key

    def _client_for(self, spec: ModelSpec) -> Any:
        """One SDK client per endpoint, credential and header set.

        The cache key carries the resolved key itself, so rotating the
        credential in place rebuilds the client instead of keeping the old one.
        """
        key = self._key(spec)
        cache_key = (
            spec.url or DEFAULT_BASE_URL,
            spec.secret,
            key,
            tuple(sorted(spec.headers.items())),
        )
        client = self._clients.get(cache_key)
        if client is None:
            client = anthropic.AsyncAnthropic(
                base_url=cache_key[0],
                api_key=key,
                default_headers={"User-Agent": USER_AGENT, **spec.headers},
            )
            self._clients[cache_key] = client
        return client

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        injected = await self._failures.inject(spec, on_delta=on_delta)
        if injected is not None:
            return injected
        reserved = sorted(_RESERVED_PARAMS.intersection(spec.params))
        if reserved:
            raise ProviderError(
                f"{self._label}: params may not set {', '.join(reserved)}; the adapter does"
            )
        kwargs: dict[str, Any] = dict(spec.params)
        kwargs["model"] = spec.id
        kwargs.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
        caching = spec.cache if spec.cache is not None and spec.cache.enabled else None
        marker = cache_control(caching) if caching is not None else None
        kwargs["messages"] = to_messages(messages, cache_control=marker)
        kwargs["timeout"] = spec.timeout or DEFAULT_TIMEOUT
        if spec.system:
            if marker is None:
                kwargs["system"] = spec.system
            else:
                kwargs["system"] = [
                    {"type": "text", "text": spec.system, "cache_control": dict(marker)}
                ]
        if tools:
            kwargs["tools"] = to_tools(tools, cache_control=marker)
        if spec.extra_body:
            kwargs["extra_body"] = spec.extra_body
        client = self._client_for(spec)
        if on_delta is None:
            try:
                response = await client.messages.create(**kwargs)
            except Exception as exc:
                raise_provider_error(self._label, exc, reason_of=_reason_of)
            return from_messages_response(response.model_dump())
        try:
            stream = await client.messages.create(**kwargs, stream=True)
        except Exception as exc:
            raise_provider_error(self._label, exc, reason_of=_reason_of)
        return await self._consume(stream, MessagesStreamAccumulator(), on_delta)

    async def _consume(self, stream: Any, accumulator: Any, on_delta: DeltaSink) -> Message:
        """Feed a response stream to its accumulator, answering the sink per
        :class:`Delta` fragment; the stream is closed before the authoritative
        reply is built.

        Sink exceptions propagate unchanged -- only SDK and wire-shape failures
        become ``ProviderError``.
        """
        try:
            async for event in iterate_stream(stream, self._label, reason_of=_reason_of):
                for delta in accumulator.feed(event.model_dump()):
                    on_delta(delta)
        finally:
            await close_stream(stream)
        return accumulator.message()
