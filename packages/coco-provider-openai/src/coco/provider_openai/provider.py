"""The OpenAI adapters: Chat Completions and the Responses API as coco ``Model``s.

Each adapter is a plugin providing ``Model`` under its own name; both share
the setup machinery -- the loud credential check, the named-config pool, one
SDK client per named config -- in a common base. Wire mapping lives in the
convert modules so tests pin it without a client or a network.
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
from coco.api.provider import FacadePlugin, Model, ModelPreset, model_pool
from coco.api.tools import Tool

from coco.provider_openai.convert import from_chat_completion, to_chat_messages, to_chat_tools
from coco.provider_openai.convert_responses import (
    from_responses_response,
    to_responses_input,
    to_responses_tools,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_SECRET = "openai_api_key"
DEFAULT_TIMEOUT = 120.0


def _version() -> str:
    """The coco distribution's version, for the user agent; ``"0"`` if missing."""
    try:
        return importlib.metadata.version("coco")
    except importlib.metadata.PackageNotFoundError:
        return "0"


_USER_AGENT = f"coco/{_version()}"


class _SharedModel(FacadePlugin):
    """Machinery shared by both adapters: the loud credential check, the
    named-config pool, and one SDK client per named config, built lazily --
    each client carries the entry's base URL, key and headers for its whole
    life, so a config's own key is read only when that config is used."""

    def __init__(self) -> None:
        self._secret: Callable[[str], str | None] | None = None
        self._secret_name = DEFAULT_SECRET
        self._pool: dict[str, dict[str, Any]] = {}
        self._clients: dict[str, Any] = {}

    @property
    def _label(self) -> str:
        """The plugin's own name (its error-message prefix): the second half
        of its ``provides`` declaration."""
        return str(type(self).provides[0][1])

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._secret = ctx.secret
        self._secret_name = str(ctx.config().get("api_key_secret", DEFAULT_SECRET))
        if self._secret(self._secret_name) is None:
            raise ProviderError(f"{self._label}: no API key; set {self._secret_name} in credentials.toml")
        self._pool = model_pool(ctx.config(), provider=self._label)

    def _key_for(self, entry: dict[str, Any]) -> str:
        """The key for one named config: its own ``api_key_secret`` if it
        names one, else the section default. Entry-specific keys are read
        lazily -- only the config that uses them is charged for them."""
        assert self._secret is not None
        key = self._secret(str(entry.get("api_key_secret", self._secret_name)))
        if key is None:
            name = entry.get("api_key_secret", self._secret_name)
            raise ProviderError(f"{self._label}: no API key; set {name} in credentials.toml")
        return key

    def _model_entry(self, name: str) -> dict[str, Any]:
        entry = self._pool.get(name)
        if entry is None:
            raise ProviderError(
                f"{self._label}: unknown model config {name!r}; "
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
            client = openai.OpenAI(
                base_url=str(entry.get("base_url", DEFAULT_BASE_URL)),
                api_key=self._key_for(entry),
                default_headers=self._headers_for(entry),
            )
            self._clients[name] = client
        return client


class OpenAIModel(_SharedModel):
    """Provides ``Model`` as ``"openai"``: the Chat Completions API.

    Everything is deployment configuration, not code: the key is the secret
    named by ``api_key_secret``, and the section's named model configs are the
    switchable instances. Missing credentials fail the assembly at setup,
    loudly.
    """

    provides = ((Model, "openai"),)
    #: Kept next to the adapter; update with the Chat Completions catalogue.
    presets = (
        ModelPreset(model="gpt-4o-mini", note="fast and cheap"),
        ModelPreset(model="gpt-4o"),
        ModelPreset(model="o3", note="reasoning"),
    )

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Message:
        if model is None:
            raise ProviderError(
                f"{self._label}: no model selected; available: {', '.join(sorted(self._pool))}"
            )
        name = model
        entry = self._model_entry(name)
        kwargs: dict[str, Any] = {
            "model": entry["model"],
            "messages": to_chat_messages(messages),
            "timeout": float(entry.get("timeout", DEFAULT_TIMEOUT)),
        }
        if tools:
            kwargs["tools"] = to_chat_tools(tools)
        if "extra_body" in entry:
            kwargs["extra_body"] = entry["extra_body"]
        client = self._client_for(name)
        try:
            response = await anyio.to_thread.run_sync(
                partial(client.chat.completions.create, **kwargs)
            )
        except Exception as exc:
            raise ProviderError(f"{self._label}: {exc}") from exc
        return from_chat_completion(response.model_dump())


class OpenAIResponsesModel(_SharedModel):
    """Provides ``Model`` as ``openai-responses``: the Responses API -- the
    same config pool, headers and timeouts, the other wire format."""

    provides = ((Model, "openai-responses"),)
    presets = (ModelPreset(model="gpt-5"),)

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Message:
        if model is None:
            raise ProviderError(
                f"{self._label}: no model selected; available: {', '.join(sorted(self._pool))}"
            )
        name = model
        entry = self._model_entry(name)
        kwargs: dict[str, Any] = {
            "model": entry["model"],
            "input": to_responses_input(messages),
            "timeout": float(entry.get("timeout", DEFAULT_TIMEOUT)),
        }
        if tools:
            kwargs["tools"] = to_responses_tools(tools)
        if "extra_body" in entry:
            kwargs["extra_body"] = entry["extra_body"]
        client = self._client_for(name)
        try:
            response = await anyio.to_thread.run_sync(
                partial(client.responses.create, **kwargs)
            )
        except Exception as exc:
            raise ProviderError(f"{self._label}: {exc}") from exc
        return from_responses_response(response.model_dump())
