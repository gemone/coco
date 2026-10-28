"""The OpenAI Chat Completions adapter.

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

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_SECRET = "openai_api_key"


def _to_openai_messages(messages: list[Message]) -> list[dict[str, str]]:
    """Wire mapping: coco's roles are already OpenAI's roles."""
    return [{"role": m.role, "content": m.content} for m in messages]


def _payload(messages: list[Message], entry: dict[str, Any]) -> bytes:
    import json

    return json.dumps(
        {"model": entry["model"], "messages": _to_openai_messages(messages)}
    ).encode()


def _from_openai(response: dict[str, Any]) -> Message:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"openai: unexpected response shape: {response!r}") from exc
    return Message.agent(content or "")


class OpenAIModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"openai"``.

    Everything is deployment configuration, not code: the key is the secret
    named by ``api_key_secret``, and the section's named model configs are the
    switchable instances. Missing credentials fail the assembly at setup,
    loudly.
    """

    provides = ((Model, "openai"),)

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
                f"openai: no API key; set {self._secret_name} in credentials.toml"
            )
        self._pool, self._default = model_pool(ctx.config(), provider="openai")

    def _key_for(self, entry: dict[str, Any]) -> str:
        """The key for one named config: its own ``api_key_secret`` if it
        names one, else the section default. Entry-specific keys are read
        lazily -- only the config that uses them is charged for them."""
        assert self._secret is not None
        key = self._secret(str(entry.get("api_key_secret", self._secret_name)))
        if key is None:
            name = entry.get("api_key_secret", self._secret_name)
            raise ProviderError(f"openai: no API key; set {name} in credentials.toml")
        return key

    def _model_entry(self, name: str) -> dict[str, Any]:
        entry = self._pool.get(name)
        if entry is None:
            raise ProviderError(
                f"openai: unknown model config {name!r}; "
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
                f"{str(entry.get('base_url', DEFAULT_BASE_URL)).rstrip('/')}/chat/completions",
                _payload(messages, entry),
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._key_for(entry)}",
                },
                provider="openai",
            )
        )
        return _from_openai(response)
