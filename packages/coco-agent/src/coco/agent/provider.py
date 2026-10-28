"""The reference provider: an echo model for development and tests."""

from coco.agent.capabilities import Model
from coco.api.context import Context
from coco.api.models import Message
from coco.api.plugin import Plugin


class EchoModel(Plugin, Model):
    """Provides ``Model`` as ``"echo"``: replies with the user's own line.

    Zero dependencies, so the whole loop closes without any external service.
    A real provider is a further plugin providing ``Model`` under another name;
    the profile's ``[select]`` switches between them.
    """

    provides = ((Model, "echo"),)

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Model, "echo", self)

    async def complete(self, messages: list[Message]) -> Message:
        last = next((m for m in reversed(messages) if m.role == "user"), None)
        text = f"echo: {last.content}" if last is not None else "echo: (nothing to echo)"
        return Message.agent(text)
