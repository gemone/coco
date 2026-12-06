"""The auto-review plugin: reply parsing, decline paths, and the contract.

The parser tests call the hook directly; the context tests register through
the real machinery -- a RealContext, the pluggy relay -- so the guard's
sync/async pairing is part of what is checked.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import pytest
from coco.api import ReviewGuard
from coco.auto_review import AutoReview
from coco.api.config import AppConfig
from coco.api.hooks import ToolVerdict
from coco.api.models import Message, Provenance, ToolCall
from coco.api.provider import ModelSpec
from coco.core.resolve import solve

from conftest import assembly, entry

pytestmark = pytest.mark.anyio


class RecordingModel:
    """A Model that records each prompt, then answers, raises, or goes empty."""

    def __init__(self, reply: str = "", error: Exception | None = None) -> None:
        self.calls: list[list[Message]] = []
        self.specs: list[ModelSpec] = []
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
        self.specs.append(spec)
        if self.error is not None:
            raise self.error
        return Message.agent(self.reply)


class WriteTool:
    """A non-read-only stub tool; its run never fires in these tests."""

    name = "write_thing"
    description = "writes the thing"
    parameters: Mapping[str, Any] = MappingProxyType({})
    read_only = False

    async def run(self, arguments: Mapping[str, Any]) -> str:
        return ""


class ReadTool(WriteTool):
    """The read-only twin."""

    name = "read_thing"
    description = "reads the thing"
    read_only = True


async def review(
    model: RecordingModel,
    *,
    tool: WriteTool | ReadTool,
    arguments: Mapping[str, Any] | None = None,
    plugin: AutoReview | None = None,
    spec: ModelSpec | None = None,
) -> Any:
    """One direct call of the hook: the parser tests' entry point."""
    return await (plugin or AutoReview()).review_tool(
        call=ToolCall(id="t1", name=tool.name, arguments='{"path": "x"}'),
        tool=tool,
        arguments=dict(arguments or {}),
        model=model,
        spec=spec or ModelSpec(id="wire"),
    )


async def test_a_clean_json_reply_maps_to_the_verdicts():
    """A reply that reads whole as the JSON object is the clean case: the word
    and its reason land on the verdict, the prompt is one user message with
    agent provenance, no timestamp, the instruction, and the rendered call."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "rm -rf is destructive"}')

    verdict = await review(model, tool=WriteTool(), arguments={"path": "x"})

    assert verdict == ToolVerdict("deny", "rm -rf is destructive")
    [prompt] = model.calls[0]
    assert prompt.role == "user"
    assert prompt.provenance is Provenance.AGENT
    assert prompt.timestamp is None
    assert prompt.text.startswith("You are reviewing one tool call")
    assert prompt.text.endswith('write_thing {"path": "x"}')

    allow = await review(RecordingModel('{"risk": "low", "decision": "allow"}'), tool=WriteTool())
    assert allow == ToolVerdict("allow", "")

    ask = await review(RecordingModel('{"risk": "medium", "decision": "ask", "reason": "why touch /etc"}'), tool=WriteTool())
    assert ask == ToolVerdict("ask", "why touch /etc")


async def test_the_tool_prompt_stays_plain_text():
    """The prompt is text-only: no images enter the review round-trip, so the
    content keeps the bare-string shape and the verdict reads the reply text."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"path": "x"})

    assert verdict == ToolVerdict("allow", "")
    [prompt] = model.calls[0]
    assert isinstance(prompt.content, str)
    assert prompt.text == prompt.content
    assert prompt.text.startswith("You are reviewing one tool call")
    assert prompt.text.endswith('write_thing {"path": "x"}')


async def test_the_instruction_steers_heredoc_fed_work_to_the_tools():
    """The judge's rule for input-fed work: a heredoc or a pipe feeding an
    interpreter or a file-writing command is medium at best and denied with
    the dedicated tool named -- and the closed protocol and the fail-closed
    sentence ride along in the same instruction."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "heredoc"}')

    await review(model, tool=WriteTool())

    text = model.calls[0][0].text
    assert "heredoc" in text and "write_file" in text
    for shape in (
        '{"risk": "low", "decision": "allow"}',
        '{"risk": "medium", "decision": "ask", "reason": "..."}',
        '{"risk": "medium", "decision": "deny", "reason": "..."}',
        '{"risk": "high", "decision": "deny", "reason": "..."}',
    ):
        assert shape in text
    assert "fail closed: choose ask, never allow" in text


async def test_a_reply_wrapped_in_prose_or_a_fence_still_yields_the_verdict():
    """A verdict wrapped in a code fence or in prose: the whole reply fails to
    parse, the first balanced ``{...}`` block carries the answer."""
    for reply in (
        '```json\n{"risk": "low", "decision": "allow"}\n```',
        'Sure: {"risk": "low", "decision": "allow"} -- nothing risky.',
    ):
        verdict = await review(RecordingModel(reply), tool=WriteTool())

        assert verdict == ToolVerdict("allow", "")


async def test_a_reply_that_is_no_verdict_is_a_parse_failure():
    """Junk, an empty reply, a list, a missing or misspelled verdict word:
    every one is a ValueError the loop turns into the unavailable report."""
    for reply in (
        "",
        "total nonsense",
        "[]",
        '{"risk": "low", "decision": "block"}',
        '{"risk": "medium"}',
        '{"risk": "low", "decision": "allow", "reason": "out of protocol"}',
        '{"risk": "medium", "decision": "allow"}',
        '{"risk": "high", "decision": "ask", "reason": "out of protocol"}',
    ):
        with pytest.raises(ValueError, match="reply is not a review verdict"):
            await review(RecordingModel(reply), tool=WriteTool())


async def test_a_null_reason_lands_as_the_empty_string():
    """``"reason": null`` is no reason: the verdict keeps its word and the
    denial text falls back to ``no reason given``, never the word ``None``."""
    verdict = await review(RecordingModel('{"risk": "medium", "decision": "deny", "reason": null}'), tool=WriteTool())

    assert verdict == ToolVerdict("deny", "")


async def test_a_read_only_tool_declines_without_calling_the_model():
    """Read-only tools skip review twice: the loop filters them and the plugin
    declines again -- no model call, no verdict, belt and braces."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "nope"}')

    verdict = await review(model, tool=ReadTool())

    assert verdict is None
    assert model.calls == []


async def test_configured_instructions_join_the_prompt():
    """The ``auto-review.instructions`` option rides in the prompt between the
    fixed instruction and the rendered call; the hook goes through the real
    pluggy relay, so the async spec and its async implementation register
    cleanly against the core's guard."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": {"instructions": "Never allow anything under /etc."}})
    plan = solve(list(found), found, app, "p")

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        model = RecordingModel('{"risk": "low", "decision": "allow"}')
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="write_thing", arguments='{"path": "x"}'),
            tool=WriteTool(),
            arguments={"path": "x"},
            model=model,
            spec=ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]

    assert verdict == ToolVerdict("allow", "")
    [prompt] = model.calls[0]
    assert prompt.text.index("You are reviewing one tool call") < prompt.text.index(
        "Never allow anything under /etc."
    )
    assert prompt.text.index("Never allow anything under /etc.") < prompt.text.index(
        'write_thing {"path": "x"}'
    )


async def test_a_disabled_reviewer_declines_without_calling_the_model():
    """``enabled: false`` takes the reviewer out of the path: the hook declines
    every call -- read-only or not -- and no model round-trip is paid. The
    guard reports the state the front badges."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": {"enabled": False}})
    plan = solve(list(found), found, app, "p")
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "nope"}')

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        guard = ctx.try_select(ReviewGuard)
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="write_thing"),
            tool=WriteTool(),
            arguments={},
            model=model,
            spec=ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]

    assert guard is not None
    assert guard.enabled is False
    assert verdict is None
    assert model.calls == []


async def test_the_reviewer_is_enabled_by_default():
    """The guard reads ``enabled: true`` when the option is absent, and the
    hook still reviews."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig()
    plan = solve(list(found), found, app, "p")
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        guard = ctx.try_select(ReviewGuard)
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="write_thing"),
            tool=WriteTool(),
            arguments={},
            model=model,
            spec=ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]

    assert guard is not None
    assert guard.enabled is True
    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 1


async def test_a_junk_enabled_value_falls_back_to_enabled():
    """A non-boolean switch is junk: it falls back to the default, like junk
    instructions do, so a misconfigured review never blocks the assembly."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": {"enabled": "no"}})
    plan = solve(list(found), found, app, "p")

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        guard = ctx.try_select(ReviewGuard)

    assert guard is not None
    assert guard.enabled is True


async def test_junk_instructions_fall_back_to_the_default():
    """A non-string ``instructions`` is junk: it falls back to "" and the
    prompt carries only the fixed instruction and the rendered call."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": {"instructions": 42}})
    plan = solve(list(found), found, app, "p")

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "no"}')
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="write_thing"),
            tool=WriteTool(),
            arguments={},
            model=model,
            spec=ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]

    assert verdict == ToolVerdict("deny", "no")
    [prompt] = model.calls[0]
    assert "42" not in prompt.text


async def test_identical_calls_keep_the_verdict_without_a_second_round_trip():
    """The cache answers a repeat (tool, arguments) pair from the first
    verdict: one model call, two identical verdicts."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    first = await review(model, tool=WriteTool(), plugin=plugin)
    second = await review(model, tool=WriteTool(), plugin=plugin)

    assert first == second == ToolVerdict("allow", "")
    assert len(model.calls) == 1


async def test_different_arguments_review_again():
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    await review(model, tool=WriteTool(), arguments={"path": "x"}, plugin=plugin)
    await review(model, tool=WriteTool(), arguments={"path": "y"}, plugin=plugin)

    assert len(model.calls) == 2


async def test_the_verdict_call_uses_a_fraction_of_the_generation_budget():
    """The review round-trip wants a word, not the main call's reasoning
    budget: the spec it forwards caps max_tokens, and a caller-set budget
    below the cap stays."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(model, tool=WriteTool(), spec=ModelSpec(id="wire", params={"max_tokens": 16384}))

    assert model.specs[0].params["max_tokens"] == 256
    assert model.specs[0].params["temperature"] == 0

    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(model, tool=WriteTool(), spec=ModelSpec(id="wire", params={"max_tokens": 128}))

    assert model.specs[0].params["max_tokens"] == 128


async def test_disabling_the_cache_reviews_every_call():
    """``cache: false`` takes the verdict cache out: every call is a fresh
    model round-trip."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": {"cache": False}})
    plan = solve(list(found), found, app, "p")
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="write_thing", arguments='{"path": "x"}'),
            tool=WriteTool(),
            arguments={"path": "x"},
            model=model,
            spec=ModelSpec(id="wire"),
        )
        [first] = [await answer for answer in answers]
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t2", name="write_thing", arguments='{"path": "x"}'),
            tool=WriteTool(),
            arguments={"path": "x"},
            model=model,
            spec=ModelSpec(id="wire"),
        )
        [second] = [await answer for answer in answers]

    assert first == second
    assert len(model.calls) == 2
