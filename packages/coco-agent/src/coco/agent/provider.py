"""The reference provider: an echo model for development and tests."""

from collections.abc import Sequence

from coco.api.models import Message
from coco.api.provider import FacadePlugin, Model
from coco.api.tools import Tool


class EchoModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"echo"``: replies with the user's own line.

    Zero dependencies, so the whole loop closes without any external service.
    Real providers arrive as their own packages implementing ``Model`` under
    other names; the profile's ``[select]`` switches between them.
    """

    provides = ((Model, "echo"),)

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Message:
        last = next((m for m in reversed(messages) if m.role == "user"), None)
        text = f"echo: {last.content}" if last is not None else "echo: (nothing to echo)"
        return Message.agent(text)
