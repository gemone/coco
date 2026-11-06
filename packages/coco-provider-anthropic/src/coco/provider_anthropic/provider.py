"""The Anthropic Messages API adapter.

One plugin: setup checks the credential loudly, parses the named-config pool,
and builds one SDK client per named config lazily. Wire mapping lives in the
convert module so tests pin it without a client or a network.
"""

import importlib.metadata
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import anthropic
import anyio
from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.provider import FacadePlugin, Model, ModelPreset, model_pool
from coco.api.tools import Tool

from coco.provider_anthropic.convert import from_messages_response, to_messages, to_tools

DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_SECRET = "anthropic_api_key"
DEFAULT_TIMEOUT = 120.0


def _version() -> str:
    """The coco distribution's version, for the user agent; ``"0"`` if missing."""
    try:
        return importlib.metadata.version("coco")
    except importlib.metadata.PackageNotFoundError:
        return "0"


_USER_AGENT = f"coco/{_version()}"


class AnthropicModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"anthropic"``: the Messages API.

    Everything is deployment configuration, not code: the key is the secret
    named by ``api_key_secret``, and the section's named model configs are the
    switchable instances. Missing credentials fail the assembly at setup,
    loudly.
    """

    provides = ((Model, "anthropic"),)
    #: Kept next to the adapter; update with the Messages catalogue.
    presets = (
        ModelPreset(model="claude-sonnet-5-5", note="balanced"),
        ModelPreset(model="claude-opus-5-5", note="deepest"),
        ModelPreset(model="claude-haiku-5-5", note="fastest"),
    )

    def __init__(self) -> None:
        self._secret: Callable[[str], str | None] | None = None
        self._secret_name = DEFAULT_SECRET
        self._pool: dict[str, dict[str, Any]] = {}
        self._clients: dict[str, Any] = {}

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._secret = ctx.secret
        self._secret_name = str(ctx.config().get("api_key_secret", DEFAULT_SECRET))
        if self._secret(self._secret_name) is None:
            raise ProviderError(f"anthropic: no API key; set {self._secret_name} in credentials.toml")
        self._pool = model_pool(ctx.config(), provider="anthropic")

    def _key_for(self, entry: dict[str, Any]) -> str:
        """The key for one named config: its own ``api_key_secret`` if it
        names one, else the section default. Entry-specific keys are read
        lazily -- only the config that uses them is charged for them."""
        assert self._secret is not None
        key = self._secret(str(entry.get("api_key_secret", self._secret_name)))
        if key is None:
            name = entry.get("api_key_secret", self._secret_name)
            raise ProviderError(f"anthropic: no API key; set {name} in credentials.toml")
        return key

    def _model_entry(self, name: str) -> dict[str, Any]:
        entry = self._pool.get(name)
        if entry is None:
            raise ProviderError(
                f"anthropic: unknown model config {name!r}; "
                f"known: {', '.join(sorted(self._pool))}"
            )
        return entry

    def _headers_for(self, entry: dict[str, Any]) -> dict[str, str]:
        """The client's default headers: the coco user agent, then the
        entry's own ``headers`` -- which win."""
        extra = {str(k): str(v) for k, v in entry.get("headers", {}).items()}
        return {"User-Agent": _USER_AGENT, **extra}

    def _client_for(self, name: str) -> Any:
        """One SDK client per named config, cached: the client is built with
        the entry's base URL, key and headers, so it holds for its whole life."""
        client = self._clients.get(name)
        if client is None:
            entry = self._model_entry(name)
            client = anthropic.Anthropic(
                base_url=str(entry.get("base_url", DEFAULT_BASE_URL)),
                api_key=self._key_for(entry),
                default_headers=self._headers_for(entry),
            )
            self._clients[name] = client
        return client

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Message:
        if model is None:
            raise ProviderError(
                f"anthropic: no model selected; available: {', '.join(sorted(self._pool))}"
            )
        name = model
        entry = self._model_entry(name)
        kwargs: dict[str, Any] = {
            "model": entry["model"],
            "max_tokens": int(entry.get("max_tokens", DEFAULT_MAX_TOKENS)),
            "messages": to_messages(messages),
            "timeout": float(entry.get("timeout", DEFAULT_TIMEOUT)),
        }
        if tools:
            kwargs["tools"] = to_tools(tools)
        if "extra_body" in entry:
            kwargs["extra_body"] = entry["extra_body"]
        client = self._client_for(name)
        try:
            response = await anyio.to_thread.run_sync(
                partial(client.messages.create, **kwargs)
            )
        except Exception as exc:
            raise ProviderError(f"anthropic: {exc}") from exc
        return from_messages_response(response.model_dump())
