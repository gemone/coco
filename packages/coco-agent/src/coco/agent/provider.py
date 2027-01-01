"""The reference provider: an echo model for development and tests."""

from collections.abc import Sequence

from coco.api.models import Message, Provenance
from coco.api.provider import Delta, DeltaKind, DeltaSink, FacadePlugin, Model, ModelSpec
from coco.api.tools import Tool

#: The development adapter's implementation name. It is never offered by the
#: chat menu or the add-provider form; the echo profile assembles it for tests.
ECHO_IMPL = "echo"


class EchoModel(FacadePlugin, Model):
    """Provides ``Model`` as ``"echo"``: replies with the user's own line.

    Zero dependencies, so the whole loop closes without any external service.
    Real providers arrive as their own packages implementing ``Model`` under
    their own interface names; the spec is ignored here. The line echoed is
    the last operator message (human provenance), so a call-time note staged
    as user-role agent text never replaces the operator's own words.
    """

    provides = ((Model, ECHO_IMPL),)

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None = None,
        on_delta: DeltaSink | None = None,
    ) -> Message:
        last = next(
            (
                m
                for m in reversed(messages)
                if m.role == "user" and m.provenance is Provenance.HUMAN
            ),
            None,
        )
        text = f"echo: {last.text}" if last is not None else "echo: (nothing to echo)"
        if on_delta is not None:
            on_delta(Delta(kind=DeltaKind.TEXT, text=text))
        return Message.agent(text)
