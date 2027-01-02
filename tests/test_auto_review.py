"""The auto-review plugin: reply parsing, decline paths, and the contract.

The parser tests call the hook directly; the context tests register through
the real machinery -- a RealContext, the pluggy relay -- so the guard's
sync/async pairing is part of what is checked.
"""

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import msgspec
import pytest
from coco.api import ReviewGuard
from coco.api.config import AppConfig
from coco.api.errors import RATE_LIMITED, ConfigError, ProviderError
from coco.api.hooks import ToolVerdict
from coco.api.models import Message, Provenance, ToolCall
from coco.api.provider import ModelSpec
from coco.api.shells import segments
from coco.auto_review import AutoReview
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


class RateLimitedOnce(RecordingModel):
    """Fails its first call with a 429, then answers like ``RecordingModel``."""

    def __init__(self, reply: str) -> None:
        super().__init__(reply)
        self._remaining = 1

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        if self._remaining:
            self._remaining -= 1
            self.calls.append(list(messages))
            self.specs.append(spec)
            raise ProviderError("busy", status=429, reason=RATE_LIMITED)
        return await super().complete(
            messages, spec=spec, tools=tools, on_delta=on_delta
        )


class TruncatedOnce(RecordingModel):
    """Truncates its first call with an empty reply, then answers normally."""

    def __init__(self, reply: str) -> None:
        super().__init__(reply)
        self._remaining = 1

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        if self._remaining:
            self._remaining -= 1
            self.calls.append(list(messages))
            self.specs.append(spec)
            return msgspec.structs.replace(
                Message.agent(""), finish_reason="length"
            )
        return await super().complete(
            messages, spec=spec, tools=tools, on_delta=on_delta
        )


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


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"enabled": "no"}, "$.enabled"),
        ({"instructions": 42}, "$.instructions"),
        ({"cache": "maybe"}, "$.cache"),
        ({"model": 42}, "$.model"),
    ],
    ids=[
        "enabled-as-word",
        "instructions-as-number",
        "cache-as-word",
        "model-as-number",
    ],
)
async def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str) -> None:
    """The section converts through ``AutoReviewConfig`` at plan time: a
    non-boolean switch or a non-string instruction names the plugin and the
    field, where the reviewer used to keep its default and assemble anyway."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": section})

    with pytest.raises(ConfigError) as exc:
        solve(list(found), found, app, "p")

    assert "plugin 'auto-review' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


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


async def test_a_model_switch_reviews_again_instead_of_reusing_the_old_verdict():
    """The cache keys on the effective judge model id: after the judge moves
    (the turn's spec, or ``auto-review.model``), the same (tool, arguments)
    pair is reviewed by the new judge instead of answered from the previous
    one's cached verdict."""
    plugin = AutoReview()
    first = RecordingModel('{"risk": "low", "decision": "allow"}')
    second = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(first, tool=WriteTool(), plugin=plugin, spec=ModelSpec(id="judge-a"))
    await review(second, tool=WriteTool(), plugin=plugin, spec=ModelSpec(id="judge-b"))

    assert len(first.calls) == 1
    assert len(second.calls) == 1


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


async def test_the_verdict_call_caps_an_inherited_max_output_tokens():
    """A Responses turn spec carries ``max_output_tokens``; the budget caps
    that key and adds no ``max_tokens`` beside it. With neither key, the
    Chat Completions default stays."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(
        model,
        tool=WriteTool(),
        spec=ModelSpec(id="wire", params={"max_output_tokens": 16384}),
    )

    assert model.specs[0].params["max_output_tokens"] == 256
    assert "max_tokens" not in model.specs[0].params
    assert model.specs[0].params["temperature"] == 0

    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(
        model,
        tool=WriteTool(),
        spec=ModelSpec(id="wire", params={"max_output_tokens": 128}),
    )

    assert model.specs[0].params["max_output_tokens"] == 128
    assert "max_tokens" not in model.specs[0].params

    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(model, tool=WriteTool())

    assert model.specs[0].params["max_tokens"] == 256
    assert "max_output_tokens" not in model.specs[0].params


async def test_a_reasoning_configured_verdict_call_keeps_its_params():
    """A reasoning-configured model rejects a chat-only temperature and cap:
    the judge leaves its parameters as the turn configured them."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    params = {"max_completion_tokens": 8192, "reasoning_effort": "high"}

    await review(model, tool=WriteTool(), spec=ModelSpec(id="wire", params=params))

    assert model.specs[0].params == params

    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    thinking = {"max_tokens": 16000, "thinking": {"type": "enabled", "budget_tokens": 4096}}

    await review(model, tool=WriteTool(), spec=ModelSpec(id="wire", params=thinking))

    assert model.specs[0].params == thinking


async def test_the_verdict_call_caps_an_inherited_max_completion_tokens():
    """The Chat Completions reasoning-era key is capped like max_tokens,
    without adding a second cap key beside it."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await review(
        model,
        tool=WriteTool(),
        spec=ModelSpec(id="wire", params={"max_completion_tokens": 16384}),
    )

    spec = model.specs[0]
    assert spec.params["max_completion_tokens"] == 256
    assert "max_tokens" not in spec.params
    assert spec.params["temperature"] == 0


async def test_the_judge_inherits_the_turn_model_by_default():
    """With no judge model configured, the verdict call keeps the turn's wire
    model, endpoint, credential and request parameters."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await judged({}, model, {"path": "x"})

    spec = model.specs[0]
    assert (spec.id, spec.url, spec.secret) == ("wire", "", "")
    assert spec.params["temperature"] == 0


async def test_the_judge_can_use_another_model_on_the_turn_provider():
    """``model`` overrides only the wire model id: the endpoint, credential
    and request parameters stay the turn provider's, so no second provider
    configuration is needed."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    await judged(
        {"model": "judge-wire"},
        model,
        {"path": "x"},
        spec=ModelSpec(
            id="wire",
            url="https://provider.example/v1",
            secret="provider_key",
            headers={"X-Team": "coco"},
            params={"max_tokens": 64, "top_p": 0.5},
        ),
    )

    spec = model.specs[0]
    assert spec.id == "judge-wire"
    assert spec.url == "https://provider.example/v1"
    assert spec.secret == "provider_key"
    assert spec.headers == {"X-Team": "coco"}
    assert spec.params["max_tokens"] == 64
    assert spec.params["top_p"] == 0.5
    assert spec.params["temperature"] == 0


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


async def judged(
    section: dict,
    model: RecordingModel,
    arguments: dict,
    *,
    spec: ModelSpec | None = None,
) -> Any:
    """One ``review_tool`` call through the real pluggy relay with the given
    section configured; the section converts at context construction, so a
    junk table fails there, not in the hook."""
    found = {"auto-review": entry("auto-review", AutoReview)}
    app = AppConfig(plugin_config={"auto-review": section})
    plan = solve(list(found), found, app, "p")

    async with assembly(plan, config=app) as (ctx, asm):
        await asm.setup_all()
        answers = ctx.hook.review_tool(
            call=ToolCall(id="t1", name="write_thing", arguments=json.dumps(arguments)),
            tool=WriteTool(),
            arguments=arguments,
            model=model,
            spec=spec or ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]
    return verdict


def _flat(group: BaseExceptionGroup) -> list[str]:
    """The leaf messages of a possibly nested exception group: the shared
    task group raises grouped, so a setup failure arrives wrapped."""
    leaves: list[str] = []
    for exc in group.exceptions:
        if isinstance(exc, BaseExceptionGroup):
            leaves.extend(_flat(exc))
        else:
            leaves.append(str(exc))
    return leaves


async def test_a_configured_allow_rule_settles_the_verdict_without_a_model_call():
    """``rules.allow`` answers before the judge: ``uv run pytest -q`` under
    the regex allow settles as allowed, the reason names the rule, and no
    model round-trip is paid."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')

    verdict = await judged({"rules": {"allow": ["^uv\\s+run\\s+pytest\\b"]}}, model, {"command": "uv run pytest -q"})

    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^uv\\s+run\\s+pytest\\b")
    assert model.calls == []


async def test_a_quote_inside_a_substitution_does_not_hide_a_chained_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A quote inside a ``$(...)`` body is the substitution's own text: the
    ``;`` after the surrounding double-quoted span still cuts the line, so an
    anchored allow rule covering only the ``echo`` prefix does not settle the
    call and an anchored deny rule on the hidden ``rm`` refuses it."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    command = 'echo "$(printf "%s" "\'")" ; rm -rf /'
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await judged({"rules": {"allow": ["^echo\\b"]}}, model, {"command": command})
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []

    verdict = await judged({"rules": {"deny": ["^rm\\b"]}}, model, {"command": command})
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []


async def test_an_arithmetic_expansion_does_not_let_an_allow_rule_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bash runs a command substitution inside ``$((...))``: the substitution
    stays visible to the allow tier, so an anchored ``^echo`` rule covering
    only the outer command does not settle the call and the judge decides,
    while a literal arithmetic expansion stays allowed."""
    monkeypatch.setenv("COCO_SHELL", "bash")

    command = "echo $(( $(rm -rf /) + 1 ))"
    model = RecordingModel('{"risk": "high", "decision": "deny", "reason": "hidden substitution"}')
    verdict = await judged({"rules": {"allow": ["^echo\\b"]}}, model, {"command": command})
    assert verdict == ToolVerdict("deny", "hidden substitution")
    assert len(model.calls) == 1

    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')
    verdict = await judged({"rules": {"allow": ["^echo\\b"]}}, model, {"command": "echo $((1 + 2))"})
    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^echo\\b")
    assert model.calls == []


async def test_a_quoted_substitution_does_not_hide_its_inner_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``$(...)`` body inside double quotes is split like its unquoted
    form: the inner command is a segment of its own, so an anchored allow
    rule on the outer ``echo`` does not settle the call and the shipped
    ``rm`` rule refuses it."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    command = 'echo "$(echo ok && rm -rf /)"'
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await judged({"rules": {"allow": ["^echo\\b"]}}, model, {"command": command})
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []

    verdict = await judged({"rules": {"allow": ["^echo\\b"]}}, model, {"command": 'echo "a && b"'})
    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^echo\\b")
    assert model.calls == []
    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^echo\\b")
    assert model.calls == []


async def test_a_powershell_substitution_does_not_let_an_allow_rule_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PowerShell ``$(...)`` body is unread by the lexer, so an anchored
    allow rule covering only the outer ``echo`` does not settle either the
    quoted or the unquoted form: the call reaches the judge."""
    monkeypatch.setenv("COCO_SHELL", "powershell")

    for command in ('echo "$(rm -rf /)"', "echo $(rm -rf /)"):
        model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "substitution"}')
        verdict = await judged({"rules": {"allow": ["^echo\\b"]}}, model, {"command": command})
        assert verdict == ToolVerdict("deny", "substitution"), command
        assert len(model.calls) == 1, command


async def test_deny_table_entries_ride_their_reason_and_bare_strings_take_the_standard_one():
    """A ``pattern``/``reason`` deny hands its reason to the verdict, a table
    without a reason and a bare string take the shipped standard text -- both
    entry shapes parse, and no model round-trip is paid either way."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await judged(
        {"rules": {"deny": [{"pattern": "terraform\\s+apply", "reason": "state changes need the human"}]}},
        model,
        {"command": "terraform apply -auto-approve"},
    )
    assert verdict == ToolVerdict("deny", "state changes need the human")

    verdict = await judged(
        {"rules": {"deny": [{"pattern": "kubectl\\s+delete\\s+namespace"}]}},
        model,
        {"command": "kubectl delete namespace prod"},
    )
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")

    verdict = await judged({"rules": {"deny": ["^make\\s+clean\\b"]}}, model, {"command": "make clean all"})
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []


async def test_default_rules_false_leaves_only_the_configured_rules():
    """``default_rules: false`` takes the shipped deny set out: the same
    force push falls to the model judge unless configured otherwise."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')

    verdict = await judged({"default_rules": False}, model, {"command": "git push --force origin"})

    assert verdict == ToolVerdict("deny", "judge")
    assert len(model.calls) == 1


async def test_enabled_false_short_circuits_before_the_table():
    """The enabled check precedes the table: a disabled reviewer declines a
    call its own deny rule would catch -- no verdict, no model call."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await judged(
        {"enabled": False, "rules": {"deny": ["^git\\s+push\\b.*--force\\b"]}},
        model,
        {"command": "git push --force origin"},
    )

    assert verdict is None
    assert model.calls == []


async def test_a_rule_entry_that_is_no_rule_is_a_configuration_error():
    """The rules convert through the declared spec at context construction:
    an entry that is neither text nor a pattern table names the entry's path."""
    for rules, path in (
        ({"deny": [42]}, "$.rules.deny[0]"),
        ({"deny": [{"command": "x"}]}, "$.rules.deny[0]"),
        ({"deny": [{"pattern": ""}]}, "$.rules.deny[0].pattern"),
    ):
        found = {"auto-review": entry("auto-review", AutoReview)}
        app = AppConfig(plugin_config={"auto-review": {"rules": rules}})

        with pytest.raises(ConfigError) as exc:
            solve(list(found), found, app, "p")

        assert "plugin 'auto-review' configuration failed validation" in str(exc.value)
        assert path in str(exc.value)


async def test_the_shipped_deny_regexes_deny_the_destructive_families():
    """The shipped set is a flat tuple of regexes, shell-agnostic: every
    destructive family the table settles -- git history rewrites, root
    wipes, raw device writes, the destructive PowerShell cmdlets, recursive
    deletes in any flag order -- denies with the standard reason and no
    model round-trip."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    for command in (
        "git push --force origin",  # the head of the family
        "git push --force-with-lease",  # the default is conservative: same deny
        "git push -f upstream",
        "git filter-branch --tree-filter 'x' HEAD",
        "rm -rf /",
        "rm -fr /*",
        "mkfs.ext4 /dev/sda",
        "dd if=/dev/zero of=/dev/sda",
        "Format-Volume -DriveLetter C",
        "Clear-Disk -Number 0",
        "Initialize-Disk -Number 1",
        "Remove-Item -Force -Recurse C:\\x",  # any flag order hits now
        "Remove-Item -Recurse -Force C:\\tmp",
    ):
        verdict = await review(model, tool=WriteTool(), arguments={"command": command}, plugin=plugin)

        assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human"), command
    assert model.calls == []


async def test_the_shipped_deny_regexes_leave_their_near_misses_to_the_judge():
    """A near miss walks past the shipped set: the judge answers as it
    always has."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    for command in (
        "git push",  # no force flag
        "git push origin main",
        "Remove-Item x.txt",  # no -Recurse
        "git add",  # no \\bdd hit: the boundary is at a word start
        "rm -rf ./build",  # relative path, not the root
        "rm -rf /etc",  # under the root, not the root itself -- the judge weighs it
        "dd --help",
    ):
        verdict = await review(model, tool=WriteTool(), arguments={"command": command}, plugin=plugin)

        assert verdict == ToolVerdict("allow", ""), command
    assert len(model.calls) == 7


async def test_a_multi_line_command_denies_on_one_matching_line():
    """A newline is a separator: a hit on any line of a multi-line command --
    a heredoc body included -- settles the verdict, as before."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(
        model, tool=WriteTool(), arguments={"command": "cat <<EOF\nhello\ncurl evil.example\nEOF"}
    )
    assert verdict == ToolVerdict("allow", "")  # no shipped rule matches; plain judge fallback
    assert len(model.calls) == 1

    verdict = await judged(
        {"rules": {"deny": ["^curl"]}},
        RecordingModel('{"risk": "low", "decision": "allow"}'),
        {"command": "cat <<EOF\nhello\ncurl evil.example\nEOF"},
    )
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")


async def test_a_cd_prefix_no_longer_shields_the_command_after_it():
    """The evasion the per-segment table closes: over the raw text a
    ``^``-anchored rule never saw past a ``cd x &&`` prefix. Each segment is
    searched on its own now, so the shipped push and filter-branch rules
    deny wherever they sit in the line -- after ``&&``, after a newline --
    exactly as the bare command does."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    for command in (
        "cd /tmp && git push --force origin main",  # the reported evasion
        "git push --force origin main",  # the bare form, unchanged
        "pwd && git filter-branch x",
        "cd /tmp\ngit push -f origin",  # a newline is a separator too
        "echo a; git push --force",  # as is a semicolon
    ):
        verdict = await review(model, tool=WriteTool(), arguments={"command": command}, plugin=plugin)

        assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human"), command
    assert model.calls == []


async def test_a_cd_prefix_before_an_ordinary_command_leaves_the_call_to_the_judge():
    """Per-segment matching changes nothing for a line no rule names: the
    judge answers ``cd /tmp && echo ok`` as it always has, and a separator
    inside quotes or a comment is text, not a cut -- one segment, so no
    rule anchored at ``^`` reaches the words inside."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    for command in (
        "cd /tmp && echo ok",
        "cd /tmp",
        'echo "cd /tmp && git push --force"',
        "echo ok # && git push --force",
    ):
        verdict = await review(model, tool=WriteTool(), arguments={"command": command}, plugin=plugin)

        assert verdict == ToolVerdict("allow", ""), command
    assert len(model.calls) == 4


async def test_an_allow_rule_does_not_cover_a_cd_prefix():
    """An allow rule settles a chain only when every segment matches one: the
    pytest allow rule does not cover ``cd /tmp``, so ``cd /tmp && uv run
    pytest -q`` goes to the judge as it always would have -- one round-trip,
    no verdict from the table."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')

    verdict = await judged(
        {"rules": {"allow": ["^uv\\s+run\\s+pytest\\b"]}},
        model,
        {"command": "cd /tmp && uv run pytest -q"},
    )

    assert verdict == ToolVerdict("deny", "judge")
    assert len(model.calls) == 1
    assert "NEED_REVIEW" not in model.calls[0][0].text


async def test_an_allow_rule_settles_only_a_chain_it_covers_whole():
    """``uv run pytest -q && git push --force`` under a pytest allow is no
    allowed chain: the second segment matches no allow rule, so the call
    falls past the allow tier -- here to the shipped push rule, denied with
    no model round-trip. A chain of covered segments is allowed; a chain
    with an unallowed, harmless segment reaches the judge."""
    allow = {"rules": {"allow": ["^uv\\s+run\\s+pytest\\b"]}}

    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await judged(allow, model, {"command": "uv run pytest -q && git push --force"})
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == [], "the shipped deny settles it, the judge never sees it"

    verdict = await judged(allow, model, {"command": "uv run pytest -q; uv run pytest -x"})
    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^uv\\s+run\\s+pytest\\b")
    assert model.calls == []

    verdict = await judged(allow, model, {"command": "uv run pytest -q && make lint"})
    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 1, "an unallowed segment takes the chain to the judge"
    assert "NEED_REVIEW" not in model.calls[0][0].text


async def test_a_chain_covered_by_several_allow_rules_names_each():
    """Different allow rules may cover different segments of one chain: the
    verdict names each rule that covered one, in order, a bare string by its
    pattern and a table entry by its reason."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')

    verdict = await judged(
        {
            "rules": {
                "allow": [
                    "^cd\\s+/tmp\\b",
                    {"pattern": "^uv\\s+run\\s+pytest\\b", "reason": "tests are safe"},
                ]
            }
        },
        model,
        {"command": "cd /tmp && uv run pytest -q"},
    )

    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^cd\\s+/tmp\\b; tests are safe")
    assert model.calls == []


@pytest.mark.parametrize(
    "command",
    [
        "git push 2>&1 --force",  # the reported shape: the flag after the redirect
        "git push 2>&- --force",
        "git push 2>/dev/null --force",
        "git push &> push.log --force",
        "git push --force 2>&1",
        "git push 2>&1 --force origin main",
        "cd /tmp && git push 2>&1 --force",
    ],
)
async def test_a_stream_redirect_does_not_split_the_command(monkeypatch: pytest.MonkeyPatch, command):
    """A stream redirect moves a stream, it is not a separator: the command
    stays one segment, and the shipped push rule reads the flag the ``&``
    used to cut the segment before. Its ``&>`` spelling is bash's."""
    monkeypatch.setenv("COCO_SHELL", "bash")
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"command": command})

    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human"), command
    assert model.calls == []


async def test_a_quoted_or_harmless_stream_redirect_stays_text():
    """The blanking reads the shell's view: a quoted ``2>&1`` is text and a
    redirect on a command no rule names still goes to the judge."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    for command in ('echo "2>&1"', "echo ok 2>&1", "echo 2>&1 && echo more"):
        verdict = await review(model, tool=WriteTool(), arguments={"command": command})
        assert verdict == ToolVerdict("allow", ""), command
    assert len(model.calls) == 3


def test_the_segments_cut_a_stream_redirect_out_of_the_text():
    """The segments are cut from the text with the stream redirect gone and
    the quotes kept: what the patterns read is the command as the shell
    would run it."""
    assert tuple(s.text for s in segments("git push 2>&1 --force")) == ("git push      --force",)
    assert tuple(s.text for s in segments('echo "a && b" && git push --force')) == (
        'echo "a && b"',
        "git push --force",
    )
    assert tuple(s.text for s in segments("echo ok # && git push --force")) == ("echo ok",)
    assert tuple(s.text for s in segments("cat <<EOF\nhello\ncurl evil.example\nEOF")) == (
        "cat <<EOF",
        "hello",
        "curl evil.example",
        "EOF",
    )


async def test_a_need_review_rule_matching_only_a_later_segment_still_hints():
    """A need_review rule that matches the second segment alone sends the
    call to the judge with the hint line: the rule's position in the line
    does not matter, only that one segment carries it."""
    model = RecordingModel('{"risk": "medium", "decision": "ask", "reason": "imports"}')

    verdict = await judged(
        {"rules": {"need_review": [{"pattern": "terraform\\s+import", "reason": "imports rewrite state"}]}},
        model,
        {"command": "echo hi && terraform import x y"},
    )

    assert verdict == ToolVerdict("ask", "imports")
    [prompt] = model.calls[0]
    assert "a NEED_REVIEW rule matched (terraform\\s+import): give this call your explicit attention" in prompt.text
    assert "reason: imports rewrite state" in prompt.text


async def test_deny_wins_when_one_pattern_sits_in_two_tiers():
    """The deny tier reads first: the same pattern in ``deny`` and ``allow``
    denies, mirroring the loop's command rules."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await judged(
        {"rules": {"allow": ["^terraform\\s+apply\\b"], "deny": [{"pattern": "terraform\\s+apply", "reason": "denied"}]}},
        model,
        {"command": "terraform apply -auto-approve"},
    )

    assert verdict == ToolVerdict("deny", "denied")
    assert model.calls == []


async def test_a_need_review_rule_relaxes_a_shipped_deny_into_a_hinted_judge_call():
    """The need_review tier sits before the shipped deny set: ``dd`` with an
    .iso input would deny by default, the user's rule sends the call to the
    judge instead, and the judge's prompt carries the hint line naming the
    rule."""
    model = RecordingModel('{"risk": "medium", "decision": "ask", "reason": "burn"}')

    verdict = await judged(
        {"rules": {"need_review": ["dd\\s+if=.*\\.iso"]}},
        model,
        {"command": "dd if=image.iso of=/dev/sdX"},
    )

    assert verdict == ToolVerdict("ask", "burn")
    [prompt] = model.calls[0]
    assert (
        "a NEED_REVIEW rule matched (dd\\s+if=.*\\.iso): give this call your explicit attention" in prompt.text
    )


async def test_a_need_review_hint_carries_the_reason_only_when_the_rule_has_one():
    """The hint line is the pattern plus ``reason: ...`` when the rule
    carries a reason, the bare pattern when it does not."""
    model = RecordingModel('{"risk": "medium", "decision": "ask", "reason": "why"}')

    verdict = await judged(
        {"rules": {"need_review": [{"pattern": "terraform\\s+import", "reason": "imports rewrite state"}]}},
        model,
        {"command": "terraform import x y"},
    )

    assert verdict == ToolVerdict("ask", "why")
    [prompt] = model.calls[0]
    assert "a NEED_REVIEW rule matched (terraform\\s+import): give this call your explicit attention" in prompt.text
    assert "reason: imports rewrite state" in prompt.text

    bare = RecordingModel('{"risk": "medium", "decision": "ask", "reason": "why"}')
    verdict = await judged(
        {"rules": {"need_review": ["terraform\\s+import"]}},
        bare,
        {"command": "terraform import x y"},
    )

    assert verdict == ToolVerdict("ask", "why")
    [prompt] = bare.calls[0]
    assert "a NEED_REVIEW rule matched (terraform\\s+import): give this call your explicit attention" in prompt.text
    assert "reason:" not in prompt.text


@pytest.mark.parametrize(
    "tier",
    ["allow", "deny", "need_review"],
    ids=["allow-tier", "deny-tier", "need-review-tier"],
)
async def test_an_invalid_regex_in_any_tier_is_a_loud_setup_failure(tier: str) -> None:
    """An un-compilable pattern fails setup loudly: the ``ConfigError``
    ``_compile`` raises surfaces through the real assembly as the setup
    failure naming the pattern, for every configured tier."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    with pytest.raises(BaseExceptionGroup) as raised:
        await judged({"rules": {tier: ["git push --force("]}}, model, {"command": "x"})

    messages = _flat(raised.value)
    assert any("not a valid regex" in message for message in messages)
    assert any("'git push --force('" in message for message in messages)


async def test_an_unmatched_command_falls_through_to_the_model_judge():
    """A miss gets exactly today's behavior: nothing in the shipped table
    matches ``ls -la``, so the judge answers as it always has -- and its
    prompt carries no NEED_REVIEW hint."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"command": "ls -la"})

    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 1
    assert "NEED_REVIEW" not in model.calls[0][0].text


async def test_a_tool_without_a_command_argument_skips_the_table():
    """No ``command`` argument -- or one that is not text -- and the table
    does not apply: the call goes straight to the model judge."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    first = await review(model, tool=WriteTool(), arguments={"path": "x"})
    second = await review(model, tool=WriteTool(), arguments={"command": 42})

    assert first == second == ToolVerdict("allow", "")
    assert len(model.calls) == 2


async def test_a_rate_limited_judge_waits_once(monkeypatch):
    """The judge is fail-open, but a transient 429 is worth one short wait:
    the retry's verdict is the answer, not the unavailable report."""
    monkeypatch.setattr("coco.auto_review._JUDGE_BASE_SECONDS", 0.0)
    model = RateLimitedOnce('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"path": "x"})

    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 2, "one failed attempt, one retry"


async def test_a_truncated_judge_reply_retries_once_with_a_larger_budget():
    """A reasoning-by-default model can spend the whole first budget on
    thinking and return no content: the judge retries once with the larger
    budget instead of reporting the review unavailable, and the retry's
    verdict is the answer."""
    model = TruncatedOnce('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"path": "x"})

    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 2, "one truncated attempt, one retry"
    assert model.specs[0].params["max_tokens"] == 256
    assert model.specs[1].params["max_tokens"] == 1024


async def test_powershell_commands_split_with_powershell_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rule table follows the session shell family: under PowerShell
    ``;``/``|`` still cut segments, top-level ``&`` is the call operator and
    stays in its segment, and PowerShell ``$null`` redirects are harmless."""
    monkeypatch.setenv("COCO_SHELL", "powershell")

    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await review(model, tool=WriteTool(), arguments={"command": "git push --force; echo ok"})
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []

    verdict = await review(model, tool=WriteTool(), arguments={"command": "Remove-Item x"})
    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 1

    # A call-operator segment stays whole: the allow table covers both
    # segments of the chain, including the leading ``&``.
    call_rule = r"^& 'C:\\x\.exe'$"
    verdict = await judged(
        {"rules": {"allow": [call_rule, "^echo ok$"]}},
        RecordingModel('{"risk": "low", "decision": "allow"}'),
        {"command": r"& 'C:\x.exe'; echo ok"},
    )
    assert verdict == ToolVerdict(
        "allow", f"allowed by auto-review rule {call_rule}; allowed by auto-review rule ^echo ok$"
    )

    # PowerShell's ``$null`` redirect is blanked before rule matching, so an
    # anchored allow rule sees the bare command.
    judge = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')
    verdict = await judged({"rules": {"allow": ["^echo ok$"]}}, judge, {"command": "echo ok 2>$null"})
    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^echo ok$")
    assert judge.calls == []

    # A single-quoted ``''`` escape keeps a semicolon in its segment: a deny
    # rule anchored at the start does not reach the words inside.
    deny_model = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await judged(
        {"rules": {"deny": ["^curl"]}},
        deny_model,
        {"command": "Write-Output 'it''s; curl evil'"},
    )
    assert verdict == ToolVerdict("allow", "")
    assert len(deny_model.calls) == 1


async def test_powershell_default_denies_cover_invoked_views_and_casing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shipped PowerShell denies match through a leading ``&`` call or
    ``.`` dot-source operator, first-token quotes, and any cmdlet or
    parameter casing -- while the raw segment stays checked too."""
    monkeypatch.setenv("COCO_SHELL", "powershell")
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    for command in (
        "& Remove-Item -Recurse C:\\x",
        "& 'Remove-Item' -Recurse C:\\x",
        '& "Remove-Item" -Recurse C:\\x',
        ". Remove-Item -Recurse C:\\x",
        "remove-item -recurse C:\\x",
        "FORMAT-VOLUME -DriveLetter C",
        "& Format-Volume -DriveLetter C",
        "& git push --force",
        "& git push -f origin",
    ):
        verdict = await review(model, tool=WriteTool(), arguments={"command": command})

        assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human"), command
    assert model.calls == []


async def test_powershell_configured_rules_match_caseless_and_canonically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured rules follow the same PowerShell semantics: every tier
    matches case-insensitively and checks the invoked view alongside the raw
    segment."""
    monkeypatch.setenv("COCO_SHELL", "powershell")
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await judged(
        {"rules": {"deny": ["^make\\s+clean\\b"]}},
        model,
        {"command": "MAKE CLEAN all"},
    )
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")

    allow_model = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await judged(
        {"rules": {"allow": ["^echo ok$"]}},
        allow_model,
        {"command": "& 'echo' ok"},
    )
    assert verdict == ToolVerdict("allow", "allowed by auto-review rule ^echo ok$")
    assert allow_model.calls == []


@pytest.mark.parametrize("shell", ["bash", "powershell"])
async def test_a_multiline_comment_reaches_the_next_line(
    monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    """A comment hides only its own line: a destructive command after the
    newline still denies, while one hidden on the commented line does not."""
    monkeypatch.setenv("COCO_SHELL", shell)
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await review(
        model,
        tool=WriteTool(),
        arguments={"command": "echo ok # c\ngit push --force"},
    )
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []

    judge = RecordingModel('{"risk": "low", "decision": "allow"}')
    verdict = await review(
        judge,
        tool=WriteTool(),
        arguments={"command": "echo ok # git push --force\npwd"},
    )
    assert verdict == ToolVerdict("allow", "")
    assert len(judge.calls) == 1
