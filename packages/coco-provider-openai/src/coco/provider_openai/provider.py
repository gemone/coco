"""The OpenAI Chat Completions adapter.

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

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
TIMEOUT_SECONDS = 120


def _to_openai_messages(messages: list[Message]) -> list[dict[str, str]]:
    """Wire mapping: coco's roles are already OpenAI's roles."""
    return [{"role": m.role, "content": m.content} for m in messages]


def _from_openai(response: dict[str, Any]) -> Message:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"openai: unexpected response shape: {response!r}") from exc
    return Message.agent(content or "")


class OpenAIModel(Plugin, Model):
    """Provides ``Model`` as ``"openai"``.

    Credentials and tuning come from the deployment, not the code: the key is
    the ``openai_api_key`` secret, ``model`` and ``base_url`` are this
    plugin's own config section. Missing credentials fail the assembly at
    setup, loudly.
    """

    provides = ((Model, "openai"),)

    def __init__(self) -> None:
        self._key = ""
        self._model = DEFAULT_MODEL
        self._base_url = DEFAULT_BASE_URL

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Model, "openai", self)
        key = ctx.secret("openai_api_key")
        if key is None:
            raise ProviderError("openai: no API key; set openai_api_key in credentials.toml")
        self._key = key
        section = ctx.config()
        self._model = str(section.get("model", DEFAULT_MODEL))
        self._base_url = str(section.get("base_url", DEFAULT_BASE_URL)).rstrip("/")

    async def complete(self, messages: list[Message]) -> Message:
        body = json.dumps(
            {"model": self._model, "messages": _to_openai_messages(messages)}
        ).encode()
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key}",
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
            raise ProviderError(f"openai: HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"openai: {exc.reason}") from exc
        return _from_openai(payload)
