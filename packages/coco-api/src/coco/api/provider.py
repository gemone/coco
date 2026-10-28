"""The provider facade: the contract every model backend adapts to.

A provider is its own distribution and depends only on ``coco-api``: it
implements this protocol and registers as a plugin providing ``Model`` under
its own name. The profile's ``[select]`` says which implementation a
deployment uses as the default; consumers never import a provider -- they
``ctx.select(Model)``, optionally naming an implementation. Packages adapt to
each other here, at the contract layer.

Instances are configuration, not code: a provider's own config section may
declare any number of named model configs (its shape is the provider's to
define), and :attr:`Model.complete` takes the name to use for one call.
"""

from typing import Protocol

from coco.api.context import Context
from coco.api.errors import CocoError
from coco.api.models import Message
from coco.api.plugin import Plugin


class ProviderError(CocoError):
    """A provider call failed: missing credentials, an unknown model config,
    an HTTP error, or a response that does not match the contract. Names the
    provider -- the message starts with the implementation name."""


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
