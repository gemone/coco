"""The Anthropic Messages API adapter.

The HTTP call goes through the facade's :func:`post_json` on a worker thread
-- the loop never blocks, and the package carries no SDK dependency. Payload
building and response mapping are module functions so tests can pin them
without network.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import anyio
from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.provider import FacadePlugin, Model, model_pool, post_json

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_SECRET = "anthropic_api_key"


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, str]]:
    """Wire mapping. The API wants strict user/assistant alternation, which a
    turn-based session already satisfies; a tool message has no mapping yet."""
    out: list[dict[str, str]] = []
    for message in messages:
        if message.role == "tool":
            raise ProviderError(
                "anthropic: tool messages are not supported by this provider yet"
            )
        out.append({"role": message.role, "content": message.content})
    return out


def _payload(messages: list[Message], entry: dict[str, Any]) -> bytes:
    import json

    max_tokens = int(entry.get("max_tokens", DEFAULT_MAX_TOKENS))
    return json.dumps(
        {
            "model": entry["model"],
            "max_tokens": max_tokens,
            "messages": _to_anthropic_messages(messages),
        }
    ).encode()


def _from_anthropic(response: dict[str, Any]) -> Message:
    try:
        text = next(block["text"] for block in response["content"] if block.get("type") == "text")
    except (KeyError, IndexError, TypeError, StopIteration) as exc:
        raise ProviderError(f"anthropic: unexpected response shape: {response!r}") from exc
    return Message.agent(text)


class AnthropicModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"anthropic"``: the Messages API.

    Everything is deployment configuration, not code: the key is the secret
    named by ``api_key_secret``, and the section's named model configs are the
    switchable instances. Missing credentials fail the assembly at setup,
    loudly.
    """

    provides = ((Model, "anthropic"),)

    def __init__(self) -> None:
        self._secret: Callable[[str], str | None] | None = None
        self._secret_name = DEFAULT_SECRET
        self._pool: dict[str, dict[str, Any]] = {}
        self._default = "default"

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        secret = ctx.secret
        self._secret = secret
        self._secret_name = str(ctx.config().get("api_key_secret", DEFAULT_SECRET))
        if secret(self._secret_name) is None:
            raise ProviderError(
                f"anthropic: no API key; set {self._secret_name} in credentials.toml"
            )
        self._pool, self._default = model_pool(ctx.config(), provider="anthropic")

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

    async def complete(
        self, messages: list[Message], *, model: str | None = None
    ) -> Message:
        entry = self._model_entry(model or self._default)
        response = await anyio.to_thread.run_sync(
            partial(
                post_json,
                f"{str(entry.get('base_url', API_URL)).rstrip('/')}/messages",
                _payload(messages, entry),
                {
                    "Content-Type": "application/json",
                    "x-api-key": self._key_for(entry),
                    "anthropic-version": API_VERSION,
                },
                provider="anthropic",
            )
        )
        return _from_anthropic(response)
