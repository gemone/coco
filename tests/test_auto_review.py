"""The auto-review plugin: reply parsing, decline paths, and the contract.

The parser tests call the hook directly; the context tests register through
the real machinery -- a RealContext, the pluggy relay -- so the guard's
sync/async pairing is part of what is checked.
"""

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import pytest
import coco.auto_review as auto_review
from coco.api import ReviewGuard
from coco.auto_review import AutoReview
from coco.api.config import AppConfig
from coco.api.errors import ConfigError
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


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"enabled": "no"}, "$.enabled"),
        ({"instructions": 42}, "$.instructions"),
        ({"cache": "maybe"}, "$.cache"),
    ],
    ids=["enabled-as-word", "instructions-as-number", "cache-as-word"],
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


async def judged(section: dict, model: RecordingModel, arguments: dict) -> Any:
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
            spec=ModelSpec(id="wire"),
        )
        [verdict] = [await answer for answer in answers]
    return verdict


async def test_a_configured_allow_rule_settles_the_verdict_without_a_model_call():
    """``rules.allow`` answers before the judge: ``uv run pytest -q`` under
    the bare-pattern allow settles as allowed, the reason names the rule,
    and no model round-trip is paid."""
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')

    verdict = await judged({"rules": {"allow": ["uv run pytest:*"]}}, model, {"command": "uv run pytest -q"})

    assert verdict == ToolVerdict("allow", "allowed by auto-review rule uv run pytest:*")
    assert model.calls == []


async def test_deny_table_entries_ride_their_reason_and_bare_strings_take_the_standard_one():
    """A ``pattern``/``reason`` deny hands its reason to the verdict, a table
    without a reason and a bare string take the shipped standard text -- both
    entry shapes parse, and no model round-trip is paid either way."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await judged(
        {"rules": {"deny": [{"pattern": "terraform apply:*", "reason": "state changes need the human"}]}},
        model,
        {"command": "terraform apply -auto-approve"},
    )
    assert verdict == ToolVerdict("deny", "state changes need the human")

    verdict = await judged(
        {"rules": {"deny": [{"pattern": "kubectl delete namespace:*"}]}},
        model,
        {"command": "kubectl delete namespace prod"},
    )
    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")

    verdict = await judged({"rules": {"deny": ["make clean:*"]}}, model, {"command": "make clean all"})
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
        {"enabled": False, "rules": {"deny": ["git push --force*"]}},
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


async def test_a_default_deny_rule_settles_the_verdict_without_a_model_call():
    """The shipped destructive-family deny set answers before the judge: a
    force push denies with the standard reason and the model double is never
    called."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(
        model, tool=WriteTool(), arguments={"command": "git push --force origin main"}, plugin=AutoReview()
    )

    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []


async def test_the_powershell_row_denies_the_ps_native_destructive_families(monkeypatch):
    """On PowerShell the shipped row names the PS-native destructive families:
    ``Format-Volume`` denies with the standard reason and no model round-trip;
    ``Remove-Item -Recurse -Force`` matches the literal ``-Recurse`` ordering;
    the bash row is absent, so ``rm -rf /`` falls to the judge."""
    monkeypatch.setattr(auto_review, "shell_name", lambda: "powershell")
    model = RecordingModel('{"risk": "low", "decision": "allow"}')
    plugin = AutoReview()

    verdict = await review(
        model, tool=WriteTool(), arguments={"command": "Format-Volume -DriveLetter C"}, plugin=plugin
    )

    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")

    verdict = await review(
        model,
        tool=WriteTool(),
        arguments={"command": "Remove-Item -Recurse -Force C:\\tmp"},
        plugin=plugin,
    )

    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")

    verdict = await review(model, tool=WriteTool(), arguments={"command": "rm -rf /"}, plugin=plugin)

    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 1


async def test_default_rules_false_on_powershell_leaves_only_the_judge(monkeypatch):
    """``default_rules: false`` on PowerShell takes the shipped row out: even
    ``Format-Volume`` falls to the model judge."""
    monkeypatch.setattr(auto_review, "shell_name", lambda: "powershell")
    model = RecordingModel('{"risk": "medium", "decision": "deny", "reason": "judge"}')

    verdict = await judged({"default_rules": False}, model, {"command": "Format-Volume -DriveLetter C"})

    assert verdict == ToolVerdict("deny", "judge")
    assert len(model.calls) == 1


async def test_a_compound_line_denies_on_one_matching_segment():
    """The line splits into subcommands on the shell's separator row, so a
    deny match on one segment denies the whole call -- the harmless ``cd``
    ahead of it cannot carry the line past the table."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"command": "cd /tmp && git push --force origin"})

    assert verdict == ToolVerdict("deny", "destructive beyond the working tree; ask the human")
    assert model.calls == []


async def test_an_unmatched_command_falls_through_to_the_model_judge():
    """A miss gets exactly today's behavior: nothing in the shipped table
    matches ``ls -la``, so the judge answers as it always has."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    verdict = await review(model, tool=WriteTool(), arguments={"command": "ls -la"})

    assert verdict == ToolVerdict("allow", "")
    assert len(model.calls) == 1


async def test_a_tool_without_a_command_argument_skips_the_table():
    """No ``command`` argument -- or one that is not text -- and the table
    does not apply: the call goes straight to the model judge."""
    model = RecordingModel('{"risk": "low", "decision": "allow"}')

    first = await review(model, tool=WriteTool(), arguments={"path": "x"})
    second = await review(model, tool=WriteTool(), arguments={"command": 42})

    assert first == second == ToolVerdict("allow", "")
    assert len(model.calls) == 2
