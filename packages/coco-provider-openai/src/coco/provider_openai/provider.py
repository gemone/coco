"""The OpenAI adapters: Chat Completions and the Responses API as coco ``Model``s.

Each adapter is a plugin providing ``Model`` under its own name. Both are
stateless wire interfaces: the caller resolves a
:class:`coco.api.provider.ModelSpec` for one call and the adapter maps it to the
SDK -- endpoint, credential, headers, timeout and request parameters all arrive
with the spec. No configuration is read here, so a model configured after setup
is callable without a restart. Wire mapping lives in the convert modules so
tests pin it without a client or a network.
"""

import contextlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

lazy import openai
from coco.api.context import Context
from coco.api.errors import RATE_LIMITED, ProviderError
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

from coco.provider_openai.convert import (
    ChatStreamAccumulator,
    from_chat_completion,
    to_chat_messages,
    to_chat_tools,
)
from coco.provider_openai.convert_responses import (
    ResponsesStreamAccumulator,
    from_responses_response,
    to_responses_input,
    to_responses_tools,
)
from coco.provider_openai.overflow import error_fields, overflow_reason

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 120.0

#: Request keys the adapter builds itself; a spec's ``params`` may not set them.
#: ``stream_options`` is the audit's: the adapter pins ``include_usage`` so
#: the streamed call's token accounting reaches the ledger.
_RESERVED_PARAMS = frozenset(
    {
        "model",
        "messages",
        "input",
        "tools",
        "timeout",
        "extra_body",
        "stream",
        "stream_options",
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
    body = getattr(exc, "body", None)
    code, message = error_fields(body if isinstance(body, Mapping) else None)
    if not code:
        code = str(getattr(exc, "code", None) or "")
    overflow = overflow_reason(code, f"{message} {exc}")
    if overflow is not None:
        return overflow
    text = str(exc).lower()
    if "quota" in text or "rate limit" in text or "rate_limit" in text:
        return RATE_LIMITED
    return None


class _SharedModel(FacadePlugin):
    """The wire-interface machinery both adapters share.

    Setup registers the plugin and keeps the credential reader; everything else
    is per-call data on the spec. One async SDK client is cached per distinct
    endpoint, credential and header set, because a client binds those for its
    whole life; a rotated credential rebuilds it. Shutdown closes them all.
    """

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
            client = openai.AsyncOpenAI(
                base_url=cache_key[0],
                api_key=key,
                default_headers={"User-Agent": USER_AGENT, **spec.headers},
            )
            self._clients[cache_key] = client
        return client

    async def _consume(self, stream: Any, accumulator: Any, on_delta: DeltaSink) -> Message:
        """Feed a response stream to its accumulator, answering the sink per
        :class:`Delta` fragment; the stream is closed before the authoritative
        reply is built.

        Sink exceptions propagate unchanged -- only SDK and wire-shape failures
        become ``ProviderError``.
        """
        try:
            async for item in iterate_stream(stream, self._label, reason_of=_reason_of):
                for delta in accumulator.feed(item.model_dump()):
                    on_delta(delta)
        finally:
            await close_stream(stream)
        return accumulator.message()

    def _request(self, spec: ModelSpec) -> dict[str, Any]:
        """The spec as request kwargs: parameters first, then the adapter's own.

        A parameter that names a key the adapter builds would be silently
        overwritten, so it is refused by name instead.
        """
        reserved = sorted(_RESERVED_PARAMS.intersection(spec.params))
        if reserved:
            raise ProviderError(
                f"{self._label}: params may not set {', '.join(reserved)}; the adapter does"
            )
        kwargs: dict[str, Any] = dict(spec.params)
        kwargs["model"] = spec.id
        kwargs["timeout"] = spec.timeout or DEFAULT_TIMEOUT
        if spec.extra_body:
            kwargs["extra_body"] = spec.extra_body
        if spec.cache is not None and spec.cache.enabled:
            if spec.cache.key:
                kwargs["prompt_cache_key"] = spec.cache.key
            if spec.cache.retention:
                kwargs["prompt_cache_retention"] = spec.cache.retention
        return kwargs


class OpenAIModel(_SharedModel):
    """Provides ``Model`` as ``"openai"``: the Chat Completions API.

    A stateless wire interface: every call carries its own spec, so setup reads
    no configuration and checks no credential.
    """

    provides = ((Model, "openai"),)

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
        kwargs = self._request(spec)
        kwargs["messages"] = to_chat_messages(messages)
        if spec.system:
            kwargs["messages"] = [{"role": "system", "content": spec.system}, *kwargs["messages"]]
        if tools:
            kwargs["tools"] = to_chat_tools(tools)
        client = self._client_for(spec)
        if on_delta is None:
            try:
                response = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                raise_provider_error(self._label, exc, reason_of=_reason_of)
            return from_chat_completion(response.model_dump())
        try:
            # ``include_usage`` is the audit's request: the streamed call's
            # token accounting arrives as a terminal usage-only chunk.
            stream = await client.chat.completions.create(
                **kwargs, stream=True, stream_options={"include_usage": True}
            )
        except Exception as exc:
            raise_provider_error(self._label, exc, reason_of=_reason_of)
        return await self._consume(stream, ChatStreamAccumulator(), on_delta)


class OpenAIResponsesModel(_SharedModel):
    """Provides ``Model`` as ``"openai-responses"``: the Responses API -- the
    same stateless spec mapping, the other wire format."""

    provides = ((Model, "openai-responses"),)

    def _request(self, spec: ModelSpec) -> dict[str, Any]:
        """The shared request mapping, with the Responses output-cap name.

        A wire-agnostic caller may carry the Chat Completions key
        ``max_tokens`` in the spec; it translates to ``max_output_tokens``
        when the spec does not already name that key. Both names together are
        ambiguous and refused, as a reserved key would be.
        """
        kwargs = super()._request(spec)
        if "max_tokens" in kwargs and "max_output_tokens" in kwargs:
            raise ProviderError(
                f"{self._label}: params may not set both max_tokens and max_output_tokens; "
                "the Responses API uses max_output_tokens"
            )
        if "max_tokens" in kwargs:
            kwargs["max_output_tokens"] = kwargs.pop("max_tokens")
        return kwargs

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
        kwargs = self._request(spec)
        kwargs["input"] = to_responses_input(messages)
        if spec.system:
            kwargs["instructions"] = spec.system
        if tools:
            kwargs["tools"] = to_responses_tools(tools)
        client = self._client_for(spec)
        if on_delta is None:
            try:
                response = await client.responses.create(**kwargs)
            except Exception as exc:
                raise_provider_error(self._label, exc, reason_of=_reason_of)
            return from_responses_response(response.model_dump())
        try:
            stream = await client.responses.create(**kwargs, stream=True)
        except Exception as exc:
            raise_provider_error(self._label, exc, reason_of=_reason_of)
        return await self._consume(stream, ResponsesStreamAccumulator(), on_delta)
