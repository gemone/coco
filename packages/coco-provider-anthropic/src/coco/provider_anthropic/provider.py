"""The Anthropic Messages API adapter.

The HTTP call is the stdlib client on a worker thread -- the loop never
blocks, and the package carries no SDK dependency. Config parsing, payload
building and response mapping are module functions so tests can pin them
without network.

Instances are configuration: the plugin's own section may declare any number
of named model configs under ``models``, plus which one is the default.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import anyio
from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.provider import FacadePlugin, Model

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-4-5"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_SECRET = "anthropic_api_key"
TIMEOUT_SECONDS = 120


def _pool_from_config(section: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse the plugin's section into ``(pool, default)``.

    A ``models`` table holds the named configs and ``default`` names the
    default; without it, the section's own keys form an implicit single config
    named ``"default"``. Errors name what is missing and what is available.
    """
    models = section.get("models")
    if not isinstance(models, Mapping) or not models:
        entry = {k: v for k, v in section.items() if k != "api_key_secret"}
        if "model" not in entry:
            raise ProviderError(
                "anthropic: no model configured; set model in the anthropic "
                "section or declare anthropic.models entries"
            )
        return {"default": entry}, "default"

    default = section.get("default")
    if default is None:
        if len(models) == 1:
            default = next(iter(models))
        else:
            raise ProviderError(
                f"anthropic: several model configs exist ({', '.join(sorted(models))}); "
                f"set default in the anthropic section"
            )
    if default not in models:
        raise ProviderError(
            f"anthropic: default {default!r} names no model config; "
            f"known: {', '.join(sorted(models))}"
        )
    for name, entry in models.items():
        if not isinstance(entry, Mapping) or "model" not in entry:
            raise ProviderError(f"anthropic: model config {name!r} has no model")
    return dict(models), str(default)


def _payload(messages: list[Message], entry: Mapping[str, Any]) -> bytes:
    max_tokens = int(entry.get("max_tokens", DEFAULT_MAX_TOKENS))
    return json.dumps(
        {
            "model": entry["model"],
            "max_tokens": max_tokens,
            "messages": _to_anthropic_messages(messages),
        }
    ).encode()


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


class AnthropicModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"anthropic"``: the Messages API.

    Everything is deployment configuration, not code: the key is the secret
    named by ``api_key_secret``, and the section's named model configs are the
    switchable instances. Missing credentials fail the assembly at setup,
    loudly.
    """

    provides = ((Model, "anthropic"),)

    def __init__(self) -> None:
        self._secret: Any = None
        self._secret_name = DEFAULT_SECRET
        self._pool: dict[str, dict[str, Any]] = {}
        self._default = "default"

    async def setup(self, ctx: Context) -> None:
        await super().setup(ctx)
        self._secret = ctx.secret
        self._secret_name = str(ctx.config().get("api_key_secret", DEFAULT_SECRET))
        if self._secret(self._secret_name) is None:
            raise ProviderError(
                f"anthropic: no API key; set {self._secret_name} in credentials.toml"
            )
        self._pool, self._default = _pool_from_config(ctx.config())

    def _key_for(self, entry: Mapping[str, Any]) -> str:
        """The key for one named config: its own ``api_key_secret`` if it
        names one, else the section default."""
        key = self._secret(str(entry.get("api_key_secret", self._secret_name)))
        if key is None:
            name = entry.get("api_key_secret", self._secret_name)
            raise ProviderError(f"anthropic: no API key; set {name} in credentials.toml")
        return key

    async def complete(
        self, messages: list[Message], *, model: str | None = None
    ) -> Message:
        name = model or self._default
        entry = self._pool.get(name)
        if entry is None:
            raise ProviderError(
                f"anthropic: unknown model config {name!r}; "
                f"known: {', '.join(sorted(self._pool))}"
            )
        base_url = str(entry.get("base_url", API_URL)).rstrip("/")
        request = urllib.request.Request(
            f"{base_url}/messages",
            data=_payload(messages, entry),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._key_for(entry),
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
