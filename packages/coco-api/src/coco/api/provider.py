"""The provider facade: the contract every model backend adapts to.

A provider is its own distribution and depends only on ``coco-api``: it
implements this protocol and registers as a plugin providing ``Model`` under
its own name. The profile's ``[select]`` says which implementation a
deployment uses as the default; consumers never import a provider -- they
``ctx.select(Model)``, optionally naming an implementation for a non-default
backend. Packages adapt to each other here, at the contract layer.
"""

from typing import Protocol

from coco.api.models import Message


class Model(Protocol):
    """One model backend, one shape: conversation in, one reply out.

    Appending the reply to the session is the caller's job (the loop's), not
    the provider's.
    """

    async def complete(self, messages: list[Message]) -> Message: ...
