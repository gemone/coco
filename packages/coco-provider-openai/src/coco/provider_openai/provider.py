"""The OpenAI adapters: Chat Completions and the Responses API as coco ``Model``s.

Each adapter is a plugin providing ``Model`` under its own name. Both are
stateless wire interfaces: the caller resolves a
:class:`coco.api.provider.ModelSpec` for one call and the adapter maps it to the
SDK -- endpoint, credential, headers, timeout and request parameters all arrive
with the spec. No configuration is read here, so a model configured after setup
is callable without a restart. Wire mapping lives in the convert modules so
tests pin it without a client or a network.
"""

import importlib.metadata
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import anyio
import openai
from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.provider import FacadePlugin, Model, ModelSpec
from coco.api.tools import Tool

from coco.provider_openai.convert import from_chat_completion, to_chat_messages, to_chat_tools
from coco.provider_openai.convert_responses import (
    from_responses_response,
    to_responses_input,
    to_responses_tools,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 120.0

#: Request keys the adapter builds itself; a spec's ``params`` may not set them.
_RESERVED_PARAMS = frozenset({"model", "messages", "input", "tools", "timeout", "extra_body", "stream"})

#: The SDK requires a key, but a local endpoint speaks no auth.
_NO_CREDENTIAL = "not-needed"


def _version() -> str:
    """The coco distribution's version, for the user agent; ``"0"`` if missing."""
    try:
        return importlib.metadata.version("coco")
    except importlib.metadata.PackageNotFoundError:
        return "0"


_USER_AGENT = f"coco/{_version()}"


class _SharedModel(FacadePlugin):
    """The wire-interface machinery both adapters share.

    Setup registers the plugin and keeps the credential reader; everything else
    is per-call data on the spec. One SDK client is cached per distinct
    endpoint, credential and header set, because a client binds those for its
    whole life; a rotated credential rebuilds it.
    """

    def __init__(self) -> None:
        self._secret: Callable[[str], str | None] | None = None
        self._clients: dict[tuple[str, str, str, tuple[tuple[str, str], ...]], Any] = {}

    @property
    def _label(self) -> str:
        """The plugin's own name (its error-message prefix): the second half
        of its ``provides`` declaration."""
        return str(type(self).provides[0][1])

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._secret = ctx.secret

    def _key(self, spec: ModelSpec) -> str:
        """The credential the spec names; a keyless endpoint gets a placeholder."""
        if not spec.secret:
            return _NO_CREDENTIAL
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
            client = openai.OpenAI(
                base_url=cache_key[0],
                api_key=key,
                default_headers={"User-Agent": _USER_AGENT, **spec.headers},
            )
            self._clients[cache_key] = client
        return client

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
    ) -> Message:
        kwargs = self._request(spec)
        kwargs["messages"] = to_chat_messages(messages)
        if tools:
            kwargs["tools"] = to_chat_tools(tools)
        client = self._client_for(spec)
        try:
            response = await anyio.to_thread.run_sync(
                partial(client.chat.completions.create, **kwargs)
            )
        except Exception as exc:
            raise ProviderError(f"{self._label}: {exc}") from exc
        return from_chat_completion(response.model_dump())


class OpenAIResponsesModel(_SharedModel):
    """Provides ``Model`` as ``"openai-responses"``: the Responses API -- the
    same stateless spec mapping, the other wire format."""

    provides = ((Model, "openai-responses"),)

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
    ) -> Message:
        kwargs = self._request(spec)
        kwargs["input"] = to_responses_input(messages)
        if tools:
            kwargs["tools"] = to_responses_tools(tools)
        client = self._client_for(spec)
        try:
            response = await anyio.to_thread.run_sync(
                partial(client.responses.create, **kwargs)
            )
        except Exception as exc:
            raise ProviderError(f"{self._label}: {exc}") from exc
        return from_responses_response(response.model_dump())
