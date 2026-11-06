"""The provider facade: the contract every model backend adapts to.

A provider is its own distribution and depends only on ``coco-api``: it
implements this protocol and registers as a plugin providing ``Model`` under
its own name. The profile's ``[select]`` says which implementation a
deployment uses as the default; consumers never import a provider -- they
``ctx.select(Model)``, optionally naming an implementation. Packages adapt to
each other here, at the contract layer.

Instances are configuration, not code: a provider's own config section may
declare any number of named model configs (see :func:`model_pool`), without a
default -- the caller (the drive) owns the selection, and :attr:`Model.complete`
takes the name it chose for one call. A provider also publishes a static
:class:`ModelPreset` catalogue on its plugin class, so a chat front can offer
fresh-install choices before anything is configured.
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol

import msgspec

from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Message
from coco.api.plugin import Plugin
from coco.api.tools import Tool


class ModelPreset(msgspec.Struct, frozen=True, forbid_unknown_fields=True, kw_only=True):
    """One model a provider package suggests for a fresh configuration.

    Presets are static data the provider maintains next to its adapter, read
    off the plugin class without running ``setup`` -- a chat front can list a
    provider's catalogue before any credential exists. They are suggestions,
    not configuration: nothing in the core reads them.
    """

    model: str
    note: str = ""


class Model(Protocol):
    """One model backend, one shape: conversation in, one reply out.

    ``model`` names one of the provider's declared configurations for this
    call. ``None`` is for implementations that need no configuration (echo);
    real providers refuse it with a ``ProviderError`` listing the available
    names. It is a configuration name, not a backend model string. Appending
    the reply to the session is the caller's job (the loop's), not the
    provider's.

    ``tools`` is the aggregated toolset the loop collected for the turn; the
    provider serializes it to its wire format. ``None`` or empty means the
    provider sends none.
    """

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Message: ...


class FacadePlugin(Plugin):
    """Base for provider plugins: one capability, one name, self-registering.

    ``provides`` must be exactly one ``(capability, name)`` pair; ``setup``
    registers the plugin itself under that name, so subclasses that add their
    own ``setup`` must call ``super().setup(ctx)``.

    ``presets`` is the provider's model catalogue: static declarations a front
    may read from the plugin class without declaring a capability or running
    ``setup``. Update it with the provider's own model directory.
    """

    presets: ClassVar[tuple[ModelPreset, ...]] = ()

    async def setup(self, ctx: Context) -> None:
        capability, impl = type(self).provides[0]
        ctx.provide(capability, impl, self)


def model_pool(section: Mapping[str, Any], *, provider: str) -> dict[str, dict[str, Any]]:
    """Parse a provider's config section into its named model configs.

    A ``models`` table holds the named configs; without it, a flat section
    carrying a top-level ``model`` key becomes one config named ``"main"``.
    A ``default`` key is ignored -- older configs keep parsing, but no
    configuration default exists; the caller selects a config for the session.
    Errors name what is missing and what is available. This shape is the
    cross-provider convention -- every provider parses its section with this
    one function.
    """
    models = section.get("models")
    if not isinstance(models, Mapping) or not models:
        entry = {
            k: v for k, v in section.items() if k not in ("api_key_secret", "default", "models")
        }
        if "model" not in entry:
            raise ProviderError(
                f"{provider}: no model configured; declare {provider}.models entries"
            )
        return {"main": entry}

    for name, entry in models.items():
        if not isinstance(entry, Mapping) or "model" not in entry:
            raise ProviderError(f"{provider}: model config {name!r} has no model")
    return dict(models)
