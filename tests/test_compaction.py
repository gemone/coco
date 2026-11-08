"""The compaction plugin: turn folding, decline paths, and the bridge.

The tests drive the hook through the real machinery -- a RealContext, the
pluggy relay, the config snapshot -- so the argument wiring between the
hookspec and the implementation is part of what is checked. The wall clock is
stamped into the summary; the tests assert presence and type, not the value.
"""

import threading
from typing import Any

import anyio
import pytest
import sniffio
from coco.api.config import AppConfig
from coco.api.models import Message, Provenance
from coco.api.provider import ModelSpec
from coco.compaction import Compaction

import coco.compaction as compaction_module

from conftest import assembly, plan_of

pytestmark = pytest.mark.anyio


class RecordingModel:
    """A Model that records each prompt, then answers, raises, or goes empty.

    ``threads`` records the thread each call ran on, and ``backends`` the async
    library it ran under, so a test can check the summarizing call left the
    caller's thread and stayed on the host backend: the bridge is part of the
    behavior, not an implementation detail.
    """

    def __init__(self, reply: str = "summary body", error: Exception | None = None) -> None:
        self.calls: list[list[Message]] = []
        self.threads: list[int] = []
        self.backends: list[str] = []
        self.reply = reply
        self.error = error

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        self.calls.append(list(messages))
        self.threads.append(threading.get_ident())
        self.backends.append(sniffio.current_async_library())
        if self.error is not None:
            raise self.error
        return Message.agent(self.reply)


def _turns(n: int) -> list[Message]:
    """``n`` user turns, one message each."""
    return [Message.human(f"turn {i}") for i in range(n)]


async def _fold(
    messages: list[Message],
    model: RecordingModel,
    config: AppConfig | None = None,
) -> Any:
    """One hook call through the real relay, inside a live assembly."""
    async with assembly(plan_of(Compaction), config=config) as (ctx, asm):
        await asm.setup_all()
        return ctx.hook.session_context(messages=messages, model=model, spec=ModelSpec(id="m"))


async def test_silent_below_the_fold_line() -> None:
    """A conversation at the fold line declines before any model call."""
    model = RecordingModel()
    assert await _fold(_turns(2), model) is None
    assert model.calls == []


async def test_folds_all_but_the_last_two_turns() -> None:
    """Three turns fold into [summary, turn 1, turn 2] with one model call."""
    messages = _turns(3)
    model = RecordingModel("the work so far")
    out = await _fold(messages, model)
    assert out is not None
    summary, *kept = out
    assert summary.role == "user"
    assert summary.provenance is Provenance.AGENT
    assert summary.content.startswith("[conversation summary]\n")
    assert summary.content.endswith("the work so far")
    assert isinstance(summary.timestamp, float)
    assert kept == messages[1:]
    assert kept[0] is messages[1]
    assert kept[1] is messages[2]
    assert len(model.calls) == 1
    prompt = model.calls[0]
    assert prompt[0] is messages[0]
    assert prompt[-1].role == "user"
    assert prompt[-1].provenance is Provenance.AGENT
    assert prompt[-1].content == compaction_module._INSTRUCTION


async def test_declines_on_model_failure() -> None:
    """A provider error becomes a decline; the call was attempted once."""
    model = RecordingModel(error=RuntimeError("provider down"))
    assert await _fold(_turns(3), model) is None
    assert len(model.calls) == 1


async def test_declines_on_empty_reply() -> None:
    """A whitespace-only reply is no summary at all; decline."""
    assert await _fold(_turns(3), RecordingModel(reply="   ")) is None


async def test_runs_the_model_off_the_caller_thread() -> None:
    """The summarizing call never runs on the thread the hook was called on."""
    caller = threading.get_ident()
    model = RecordingModel()
    await _fold(_turns(3), model)
    assert model.threads
    assert all(t != caller for t in model.threads)


async def test_keep_turns_one_folds_a_two_turn_chat() -> None:
    """keep_turns = 1 folds a two-turn chat: one old turn becomes the summary."""
    config = AppConfig(plugin_config={"Compaction": {"keep_turns": 1}})
    messages = _turns(2)
    out = await _fold(messages, RecordingModel(), config)
    assert out is not None
    assert len(out) == 2
    assert out[1] is messages[1]
    assert out[0].content.startswith("[conversation summary]")


async def test_junk_keep_turns_falls_back_to_the_default() -> None:
    """A non-numeric keep_turns is the default: decline at two, fold at three."""
    junk = AppConfig(plugin_config={"Compaction": {"keep_turns": "many"}})
    assert await _fold(_turns(2), RecordingModel(), junk) is None
    out = await _fold(_turns(3), RecordingModel(), junk)
    assert out is not None
    assert len(out) == 3


async def test_negative_keep_turns_falls_back_to_the_default() -> None:
    """A negative keep_turns is the default, not a degenerate fold."""
    negative = AppConfig(plugin_config={"Compaction": {"keep_turns": -1}})
    assert await _fold(_turns(2), RecordingModel(), negative) is None
    out = await _fold(_turns(3), RecordingModel(), negative)
    assert out is not None
    assert len(out) == 3


async def test_keep_turns_zero_folds_everything() -> None:
    """keep_turns = 0 folds the whole conversation; the answer is the summary alone."""
    config = AppConfig(plugin_config={"Compaction": {"keep_turns": 0}})
    messages = _turns(2)
    model = RecordingModel()
    out = await _fold(messages, model, config)
    assert out is not None
    assert len(out) == 1
    assert out[0].role == "user"
    assert out[0].provenance is Provenance.AGENT
    assert out[0].content.startswith("[conversation summary]")
    assert len(model.calls) == 1
    assert model.calls[0][:-1] == messages
    assert model.calls[0][-1].content == compaction_module._INSTRUCTION


async def test_the_worker_pins_the_host_backend(monkeypatch) -> None:
    """The worker hands anyio.run backend="trio": the host loop is trio and the
    shipped adapters' cached clients live on it, so an asyncio worker loop
    would strand them cross-loop."""
    seen: list[str | None] = []
    real_run = anyio.run

    def spy(func: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("backend"))
        return real_run(func, *args, **kwargs)

    monkeypatch.setattr(anyio, "run", spy)
    out = await _fold(_turns(3), RecordingModel())
    assert out is not None
    assert seen == ["trio"]


async def test_the_model_call_lives_on_the_pinned_backend() -> None:
    """Inside complete the async library really is trio, not the worker default."""
    model = RecordingModel()
    await _fold(_turns(3), model)
    assert model.backends == ["trio"]
