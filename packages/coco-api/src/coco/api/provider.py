"""The provider facade: the contract every model backend adapts to.

A provider is its own distribution and depends only on ``coco-api``: it
implements this protocol and registers as a plugin providing ``Model`` under
its own name. The profile's ``[select]`` says which implementation a
deployment uses as the default; consumers never import a provider -- they
``ctx.select(Model)``, optionally naming an implementation. Packages adapt to
each other here, at the contract layer.

Instances are configuration, not code: a provider's own config section may
declare any number of named model configs (see :func:`model_pool`), and
:attr:`Model.complete` takes the name to use for one call.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.plugin import Plugin


class Model(Protocol):
    """One model backend, one shape: conversation in, one reply out.

    ``model`` names one of the provider's declared configurations for this
    call; ``None`` uses the provider's configured default. It is a
    configuration name, not a backend model string. Appending the reply to
    the session is the caller's job (the loop's), not the provider's.
    """

    async def complete(
        self, messages: list[Message], *, model: str | None = None
    ) -> Message: ...


class FacadePlugin(Plugin):
    """Base for provider plugins: one capability, one name, self-registering.

    ``provides`` must be exactly one ``(capability, name)`` pair; ``setup``
    registers the plugin itself under that name, so subclasses that add their
    own ``setup`` must call ``super().setup(ctx)``.
    """

    async def setup(self, ctx: Context) -> None:
        capability, impl = type(self).provides[0]
        ctx.provide(capability, impl, self)


def model_pool(
    section: Mapping[str, Any], *, provider: str
) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse a provider's config section into ``(pool, default)``.

    A ``models`` table holds the named configs and ``default`` names the
    default; without it, the section's own keys form an implicit single
    config named ``"default"``. Errors name what is missing and what is
    available. This shape is the cross-provider convention -- every provider
    parses its section with this one function.
    """
    models = section.get("models")
    if not isinstance(models, Mapping) or not models:
        entry = {k: v for k, v in section.items() if k != "api_key_secret"}
        if "model" not in entry:
            raise ProviderError(
                f"{provider}: no model configured; set model in the {provider} "
                f"section or declare {provider}.models entries"
            )
        return {"default": entry}, "default"

    default = section.get("default")
    if default is None:
        if len(models) == 1:
            default = next(iter(models))
        else:
            raise ProviderError(
                f"{provider}: several model configs exist "
                f"({', '.join(sorted(models))}); set default in the {provider} section"
            )
    if default not in models:
        raise ProviderError(
            f"{provider}: default {default!r} names no model config; "
            f"known: {', '.join(sorted(models))}"
        )
    for name, entry in models.items():
        if not isinstance(entry, Mapping) or "model" not in entry:
            raise ProviderError(f"{provider}: model config {name!r} has no model")
    return dict(models), str(default)


def post_json(
    url: str,
    body: bytes,
    headers: Mapping[str, str],
    *,
    provider: str,
    timeout: int = 120,
) -> dict[str, Any]:
    """POST ``body`` and parse the JSON response.

    The stdlib client keeps the contract dependency-free; HTTP and URL
    failures raise :class:`ProviderError` naming ``provider`` and the status.
    """
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:200]
        raise ProviderError(f"{provider}: HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"{provider}: {exc.reason}") from exc
