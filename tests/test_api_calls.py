"""The shared rate-limit policy: waits, boundaries, and pass-through."""

from collections.abc import Callable, Sequence
from typing import Any, cast

import pytest
from coco.api.errors import RATE_LIMITED, ProviderError
from coco.api.models import Message
from coco.api.provider import (
    RATE_LIMIT_CAP_SECONDS,
    ModelSpec,
    complete_with_policy,
)
from coco.api.tools import Tool

pytestmark = pytest.mark.anyio


class ScriptedModel:
    """A Model that pops one scripted outcome per call -- a reply or an
    exception -- and records the arguments it was handed."""

    def __init__(self, *outcomes: Message | Exception) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        self.calls.append(
            {
                "messages": messages,
                "spec": spec,
                "tools": tools,
                "on_delta": on_delta,
            }
        )
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def rate_limited(message: str = "busy") -> ProviderError:
    return ProviderError(message, status=429, reason=RATE_LIMITED)


async def call(
    model: ScriptedModel,
    *,
    retries: int,
    base_seconds: float = 0.0,
    on_attempt: Callable[[], None] | None = None,
    on_wait: Callable[[int], None] | None = None,
) -> Message:
    return await complete_with_policy(
        model,
        [Message.human("hi")],
        spec=ModelSpec(id="wire"),
        retries=retries,
        base_seconds=base_seconds,
        on_attempt=on_attempt,
        on_wait=on_wait,
    )


async def test_rate_limits_are_waited_out_before_the_reply():
    """Two 429s then a reply: three attempts, two waits numbered from one,
    and the reply is the first try's worth to anyone downstream."""
    model = ScriptedModel(
        rate_limited("first"), rate_limited("second"), Message.agent("the answer")
    )
    attempts: list[int] = []
    waits: list[int] = []

    reply = await call(
        model,
        retries=2,
        on_attempt=lambda: attempts.append(1),
        on_wait=waits.append,
    )

    assert reply.text == "the answer"
    assert len(attempts) == 3
    assert waits == [1, 2]
    assert len(model.calls) == 3


async def test_another_failure_propagates_on_the_first_try():
    """Auth heals by nothing a wait can do: it is raised unchanged and no
    RETRY callback fires."""
    failure = ProviderError("bad key", status=401, reason="auth")
    model = ScriptedModel(failure)
    attempts: list[int] = []
    waits: list[int] = []

    with pytest.raises(ProviderError) as caught:
        await call(
            model,
            retries=2,
            on_attempt=lambda: attempts.append(1),
            on_wait=waits.append,
        )

    assert caught.value is failure
    assert len(attempts) == 1
    assert waits == []


async def test_zero_retries_raises_without_waiting():
    """``retries=0`` is the no-wait policy: the 429 is the answer."""
    model = ScriptedModel(rate_limited())
    attempts: list[int] = []

    with pytest.raises(ProviderError):
        await call(model, retries=0, on_attempt=lambda: attempts.append(1))

    assert len(attempts) == 1
    assert len(model.calls) == 1


async def test_spent_retries_raise_the_last_rate_limit():
    """The waits are bounded: once spent, the final 429 propagates after the
    trace has named every wait."""
    model = ScriptedModel(rate_limited("first"), rate_limited("last"))
    waits: list[int] = []

    with pytest.raises(ProviderError) as caught:
        await call(model, retries=1, on_wait=waits.append)

    assert str(caught.value) == "last"
    assert waits == [1]
    assert len(model.calls) == 2


async def test_tools_and_the_delta_sink_pass_through_unchanged():
    """The policy owns the wait, nothing else: the tools and sink a caller
    hands it reach every attempt as given."""
    model = ScriptedModel(rate_limited(), Message.agent("ok"))
    tools = cast("Sequence[Tool]", [object()])

    def sink(delta: Any) -> None:
        pass

    await complete_with_policy(
        model,
        [Message.human("hi")],
        spec=ModelSpec(id="wire"),
        tools=tools,
        on_delta=sink,
        retries=1,
        base_seconds=0.0,
    )

    assert [call["tools"] for call in model.calls] == [tools, tools]
    assert [call["on_delta"] for call in model.calls] == [sink, sink]


async def test_the_wait_doubles_and_stops_at_the_cap(monkeypatch):
    """The delay starts at the base, doubles per wait, and stops at the cap --
    recorded in place of the real sleep."""
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("coco.api.provider.anyio.sleep", record)
    model = ScriptedModel(rate_limited(), rate_limited(), Message.agent("ok"))

    await call(model, retries=2, base_seconds=40.0)

    assert delays == [40.0, RATE_LIMIT_CAP_SECONDS]
