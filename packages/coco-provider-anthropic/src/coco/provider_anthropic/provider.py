"""The Anthropic Messages API adapter.

The HTTP call is the stdlib client on a worker thread -- the loop never
blocks, and the package carries no SDK dependency. Payload and response
mapping are module functions so tests can pin them without network.
"""

import json
import urllib.error
import urllib.request
from typing import Any

import anyio
from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.plugin import Plugin
from coco.api.provider import Model

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-4-5"
DEFAULT_MAX_TOKENS = 1024
TIMEOUT_SECONDS = 120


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


def _from_anthropic(response: dict[str, Any]) -> Message:
    try:
        text = next(block["text"] for block in response["content"] if block.get("type") == "text")
    except (KeyError, IndexError, TypeError, StopIteration) as exc:
        raise ProviderError(f"anthropic: unexpected response shape: {response!r}") from exc
    return Message.agent(text)


class AnthropicModel(Plugin, Model):
    """Provides ``Model`` as ``"anthropic"``.

    Credentials and tuning come from the deployment, not the code: the key is
    the ``anthropic_api_key`` secret; ``model`` and ``max_tokens`` are this
    plugin's own config section. Missing credentials fail the assembly at
    setup, loudly.
    """

    provides = ((Model, "anthropic"),)

    def __init__(self) -> None:
        self._key = ""
        self._model = DEFAULT_MODEL
        self._max_tokens = DEFAULT_MAX_TOKENS

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Model, "anthropic", self)
        key = ctx.secret("anthropic_api_key")
        if key is None:
            raise ProviderError(
                "anthropic: no API key; set anthropic_api_key in credentials.toml"
            )
        self._key = key
        section = ctx.config()
        self._model = str(section.get("model", DEFAULT_MODEL))
        self._max_tokens = int(section.get("max_tokens", DEFAULT_MAX_TOKENS))

    async def complete(self, messages: list[Message]) -> Message:
        body = json.dumps(
            {
                "model": self._model,
                "max_tokens": self._max_tokens,
                "messages": _to_anthropic_messages(messages),
            }
        ).encode()
        request = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._key,
                "anthropic-version": API_VERSION,
            },
            method="POST",
        )
        return await anyio.to_thread.run_sync(self._post, request)

    def _post(self, request: urllib.request.Request) -> Message:
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:200]
            raise ProviderError(f"anthropic: HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"anthropic: {exc.reason}") from exc
        return _from_anthropic(payload)
