"""The provider packages: spec mapping, wire conversion, offline calls.

No network here. Each SDK constructor is replaced with a scripted fake, so the
call-path tests drive the whole adapter -- credential lookup, client caching,
create kwargs, response mapping -- and pin it without a socket.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import anthropic
import openai
import pytest
from coco.agent.capabilities import Loop
from coco.agent.loop import AgentLoop
from coco.api.config import AppConfig
from coco.api.errors import ProviderError
from coco.api.models import Message, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import Model, ModelSpec
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.plan import plan_for
from coco.provider_anthropic.convert import from_messages_response, to_messages, to_tools
from coco.provider_anthropic.provider import AnthropicModel
from coco.provider_openai.convert import from_chat_completion, to_chat_messages, to_chat_tools
from coco.provider_openai.convert_responses import (
    from_responses_response,
    to_responses_input,
    to_responses_tools,
)
from coco.provider_openai.provider import OpenAIModel, OpenAIResponsesModel
from coco.runtime.assembly import Assembler
from conftest import discovered, plan_from, write_credentials

pytestmark = pytest.mark.anyio

#: Every adapter and the SDK constructor it builds its client with.
_ADAPTERS: dict[type[Plugin], tuple[Any, str]] = {
    OpenAIModel: (openai, "OpenAI"),
    OpenAIResponsesModel: (openai, "OpenAI"),
    AnthropicModel: (anthropic, "Anthropic"),
}


@dataclass
class StubTool:
    """A ``Tool`` stand-in: the wire-visible attributes, no behavior."""

    name: str = "find"
    description: str = "Find it"
    parameters: Mapping[str, Any] = field(default_factory=dict)
    read_only: bool = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        return ""


def scripted_sdk(
    monkeypatch, module: Any, attr: str, response: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Replace an SDK constructor with a fake.

    ``clients`` records every constructor call's kwargs and ``calls`` every
    ``create`` call's kwargs. Each constructed client answers with
    ``response`` -- or a canned shape all three mappers accept -- as its
    ``model_dump``.
    """
    captured: dict[str, Any] = {"clients": [], "calls": []}
    scripted = response if response is not None else {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "content": [{"type": "text", "text": "ok"}],
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
    }

    def create(**kwargs: Any) -> Any:
        captured["calls"].append(kwargs)
        return SimpleNamespace(model_dump=lambda: dict(scripted))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=create),
        messages=SimpleNamespace(create=create),
    )

    def constructor(**kwargs: Any) -> Any:
        captured["clients"].append(kwargs)
        return client

    monkeypatch.setattr(module, attr, constructor)
    return captured


async def set_up(
    plugin_cls: type[Plugin], monkeypatch, response: dict[str, Any] | None = None
) -> tuple[RealContext, Model, dict[str, Any]]:
    """Assemble one adapter alone over an empty config: setup reads nothing."""
    plan = plan_from(discovered(provider=plugin_cls))
    ctx = RealContext(plan=plan, config=AppConfig())
    module, attr = _ADAPTERS[plugin_cls]
    captured = scripted_sdk(monkeypatch, module, attr, response)
    await Assembler(ctx, plan).setup_all()
    return ctx, ctx.select(Model), captured


# --- the openai chat wire mapping ------------------------------------------------


def test_openai_mapping_passes_roles_and_content_through():
    messages = [Message.human("hi"), Message.agent("hello")]
    assert to_chat_messages(messages) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    # a plain text reply sends "" as-is, never null
    assert to_chat_messages([Message.agent("")]) == [{"role": "assistant", "content": ""}]


def test_openai_mapping_sends_a_tool_session_onto_the_wire():
    session = [
        Message.human("find it"),
        Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)),
        Message.tool("c1", "found"),
        Message.agent("here"),
    ]
    assert to_chat_messages(session) == [
        {"role": "user", "content": "find it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "find", "arguments": '{"q": "x"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "found"},
        {"role": "assistant", "content": "here"},
    ]


def test_openai_chat_tools_serialize_as_function_definitions():
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    assert to_chat_tools([StubTool(parameters=schema)]) == [
        {
            "type": "function",
            "function": {"name": "find", "description": "Find it", "parameters": schema},
        }
    ]


def test_openai_response_without_content_or_tool_calls_is_an_empty_reply():
    assert from_chat_completion({"choices": [{"message": {"role": "assistant"}}]}) == Message.agent("")


def test_openai_response_tool_calls_keep_the_arguments_as_text():
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "find", "arguments": '{"q": "x"}'},
                        }
                    ],
                }
            }
        ]
    }
    assert from_chat_completion(response) == Message.agent(
        "", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)
    )


# --- the responses wire mapping --------------------------------------------------


def test_responses_input_maps_history_to_items():
    session = [
        Message.human("find it"),
        Message.agent(
            "searching",
            tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),),
        ),
        Message.tool("c1", "found"),
        Message.agent("here"),
    ]
    assert to_responses_input(session) == [
        {"role": "user", "content": [{"type": "input_text", "text": "find it"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "searching"}]},
        {"type": "function_call", "call_id": "c1", "name": "find", "arguments": '{"q": "x"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "found"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "here"}]},
    ]


def test_responses_input_rejects_malformed_arguments():
    session = [Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments="not json"),))]
    with pytest.raises(ProviderError) as exc:
        to_responses_input(session)
    assert "find" in str(exc.value)


def test_responses_tools_serialize_flat():
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    assert to_responses_tools([StubTool(parameters=schema)]) == [
        {"type": "function", "name": "find", "description": "Find it", "parameters": schema}
    ]


def test_responses_output_parses_text_and_function_calls():
    response = {
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "looking"}, {"type": "output_text", "text": "now"}]},
            {"type": "function_call", "call_id": "t1", "name": "find", "arguments": '{"q": "x"}'},
            {"type": "function_call", "call_id": "t2", "name": "read", "arguments": "{}"},
        ]
    }
    assert from_responses_response(response) == Message.agent(
        "looking\nnow",
        tool_calls=(
            ToolCall(id="t1", name="find", arguments='{"q": "x"}'),
            ToolCall(id="t2", name="read", arguments="{}"),
        ),
    )


def test_responses_output_without_text_or_calls_is_a_shape_error():
    with pytest.raises(ProviderError) as exc:
        from_responses_response({"output": [{"type": "other"}]})
    assert "openai-responses" in str(exc.value)


# --- the anthropic wire mapping --------------------------------------------------


def test_anthropic_mapping_merges_tool_results_into_user_messages():
    session = [
        Message.human("find it"),
        Message.agent("searching", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)),
        Message.tool("c1", "found"),
    ]
    assert to_messages(session) == [
        {"role": "user", "content": "find it"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "searching"},
                {"type": "tool_use", "id": "c1", "name": "find", "input": {"q": "x"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "found"}]},
    ]

    with pytest.raises(ProviderError) as exc:
        to_messages([Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments="not json"),))])
    assert "find" in str(exc.value)


def test_anthropic_tools_serialize_as_input_schemas():
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    assert to_tools([StubTool(parameters=schema)]) == [
        {"name": "find", "description": "Find it", "input_schema": schema}
    ]


def test_anthropic_response_parsing_and_shape_check():
    good = {"content": [{"type": "text", "text": "hey"}]}
    assert from_messages_response(good) == Message.agent("hey")

    with pytest.raises(ProviderError) as exc:
        from_messages_response({"content": [{"type": "other"}]})
    assert "anthropic" in str(exc.value)


def test_anthropic_response_tool_use_yields_tool_calls_and_joined_text():
    response = {
        "content": [
            {"type": "text", "text": "looking"},
            {"type": "text", "text": "now"},
            {"type": "tool_use", "id": "t1", "name": "find", "input": {"q": "x"}},
            {"type": "tool_use", "id": "t2", "name": "read", "input": {}},
        ]
    }
    assert from_messages_response(response) == Message.agent(
        "looking\nnow",
        tool_calls=(
            ToolCall(id="t1", name="find", arguments='{"q": "x"}'),
            ToolCall(id="t2", name="read", arguments="{}"),
        ),
    )


# --- setup: an adapter reads nothing ---------------------------------------------


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_setup_needs_no_configuration_or_credential(plugin_cls, coco_home, monkeypatch):
    """An adapter is a wire interface: assembly succeeds with no provider
    config and no credential, because neither is read."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)

    assert model is not None
    assert captured["clients"] == [], "setup builds no client"


# --- the full call path, offline -------------------------------------------------


async def test_openai_chat_complete_builds_the_call_from_the_spec(coco_home, monkeypatch):
    """Every connection setting and request parameter comes from the spec; the
    adapter adds only the wire mapping and the model id."""
    _, model, captured = await set_up(OpenAIModel, monkeypatch)
    spec = ModelSpec(
        id="gpt-4o-mini",
        url="https://gateway/v1",
        headers={"X-Team": "coco"},
        timeout=5.0,
        extra_body={"temperature": 0.5},
        params={"top_p": 0.9},
    )

    reply = await model.complete([Message.human("hi")], spec=spec, tools=[StubTool()])

    assert reply == Message.agent("ok")
    assert captured["calls"][-1] == {
        "top_p": 0.9,
        "model": "gpt-4o-mini",
        "timeout": 5.0,
        "extra_body": {"temperature": 0.5},
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "find", "description": "Find it", "parameters": {}},
            }
        ],
    }
    client = captured["clients"][-1]
    assert client["base_url"] == "https://gateway/v1"
    assert client["api_key"] == "not-needed", "an empty secret means a keyless endpoint"
    assert client["default_headers"]["User-Agent"].startswith("coco/")
    assert client["default_headers"]["X-Team"] == "coco"


async def test_openai_chat_defaults_the_endpoint_timeout_and_headers(coco_home, monkeypatch):
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert captured["calls"][-1] == {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": 120.0,
    }
    client = captured["clients"][-1]
    assert client["base_url"] == "https://api.openai.com/v1"
    assert list(client["default_headers"]) == ["User-Agent"]
    assert client["default_headers"]["User-Agent"].startswith("coco/")


async def test_a_spec_header_wins_over_the_coco_user_agent(coco_home, monkeypatch):
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m", headers={"User-Agent": "gateway/1"})
    )

    assert captured["clients"][-1]["default_headers"] == {"User-Agent": "gateway/1"}


async def test_responses_complete_builds_input_items(coco_home, monkeypatch):
    """The Responses API takes ``input`` items, never a ``messages`` list; the
    same spec mapping drives it."""
    response = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "using"}]},
            {"type": "function_call", "call_id": "c1", "name": "find", "arguments": '{"q": "x"}'},
        ]
    }
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, response)

    session = [
        Message.human("find it"),
        Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)),
        Message.tool("c1", "found"),
    ]
    reply = await model.complete(session, spec=ModelSpec(id="gpt-5-mini"))

    assert reply == Message.agent(
        "using", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)
    )
    call = captured["calls"][-1]
    assert call["model"] == "gpt-5-mini"
    assert "messages" not in call
    assert call["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "find it"}]},
        {"type": "function_call", "call_id": "c1", "name": "find", "arguments": '{"q": "x"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "found"},
    ]
    assert call["timeout"] == 120.0
    assert "tools" not in call


async def test_anthropic_complete_defaults_max_tokens(coco_home, monkeypatch):
    """``max_tokens`` is required by the Messages API: the adapter supplies its
    default when the spec does not."""
    _, model, captured = await set_up(AnthropicModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="claude"), tools=[StubTool()])

    assert captured["calls"][-1] == {
        "model": "claude",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": 120.0,
        "tools": [{"name": "find", "description": "Find it", "input_schema": {}}],
    }
    client = captured["clients"][-1]
    assert client["base_url"] == "https://api.anthropic.com"
    assert client["default_headers"]["User-Agent"].startswith("coco/")


async def test_anthropic_keeps_a_max_tokens_from_the_spec(coco_home, monkeypatch):
    _, model, captured = await set_up(AnthropicModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="claude", params={"max_tokens": 512}))

    assert captured["calls"][-1]["max_tokens"] == 512


async def test_the_spec_names_the_credential(coco_home, monkeypatch):
    write_credentials(coco_home, team_key="sk-team")
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m", secret="team_key"))

    assert captured["clients"][-1]["api_key"] == "sk-team"


async def test_a_missing_credential_is_a_provider_error(coco_home, monkeypatch):
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m", secret="absent"))

    assert str(exc.value) == "openai: no credential 'absent'; set it with coco secret set"
    assert captured["calls"] == []


async def test_an_encrypted_credential_decrypts_on_the_path(coco_home, monkeypatch):
    """An enc:v1 value in credentials.toml reaches the client as the key."""
    from coco.core.crypto import encrypt, load_or_create_keyfile
    from coco.core.paths import keyfile

    key = load_or_create_keyfile(keyfile())
    write_credentials(coco_home, api_key=encrypt("sk-test", key))
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m", secret="api_key"))

    assert captured["clients"][-1]["api_key"] == "sk-test"


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_reserved_params_are_refused_by_name(plugin_cls, coco_home, monkeypatch):
    """A parameter the adapter builds itself would be silently overwritten, so
    the spec's parameters may not set it."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(id="m", params={"model": "other", "messages": [], "timeout": 1})

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=spec)

    message = str(exc.value)
    assert "model" in message and "messages" in message and "timeout" in message
    assert captured["calls"] == []


async def test_the_client_is_cached_and_rebuilt_when_the_spec_changes(coco_home, monkeypatch):
    """A client binds its endpoint, credential and headers, so it is cached per
    those; another endpoint or a rotated credential rebuilds it."""
    write_credentials(coco_home, key="first")
    ctx, model, captured = await set_up(OpenAIModel, monkeypatch)
    spec = ModelSpec(id="m", url="https://x/v1", secret="key")

    await model.complete([Message.human("hi")], spec=spec)
    await model.complete([Message.human("hi")], spec=spec)
    assert len(captured["clients"]) == 1, "the same endpoint and credential reuse the client"

    other = ModelSpec(id="m", url="https://y/v1", secret="key")
    await model.complete([Message.human("hi")], spec=other)
    assert len(captured["clients"]) == 2, "a different endpoint rebuilds the client"

    write_credentials(coco_home, key="second")
    ctx.reload()
    await model.complete([Message.human("hi")], spec=spec)
    assert len(captured["clients"]) == 3, "a rotated credential rebuilds the client"
    assert [c["api_key"] for c in captured["clients"]] == ["first", "first", "second"]


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_an_sdk_call_failure_raises_provider_error(plugin_cls, coco_home, monkeypatch):
    """A failed SDK call (bad key, rate limit, network) surfaces as
    ProviderError naming the adapter, the original exception chained."""
    _, model, _ = await set_up(plugin_cls, monkeypatch)

    def create(**kwargs: Any) -> Any:
        raise RuntimeError("boom")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=create),
        messages=SimpleNamespace(create=create),
    )
    monkeypatch.setattr(plugin_cls, "_client_for", lambda self, spec: client)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    label = plugin_cls.provides[0][1]
    assert str(exc.value) == f"{label}: boom"
    assert isinstance(exc.value.__cause__, RuntimeError)


# --- profiles -----------------------------------------------------------------


def test_the_provider_profile_listings_close_with_the_command_plugin(coco_home):
    """Every provider listing keeps its original order and appends the command
    plugin last; no requires, so the listing slot holds."""
    from coco.core import registry

    for profile, key in (
        ("openai", "openai"),
        ("openai-responses", "openai-responses"),
        ("anthropic", "anthropic"),
    ):
        assert registry.plugin_names(profile) == [
            "tools",
            "agent-loop",
            key,
            "agent-commands",
        ]


def test_the_echo_profile_still_selects_the_echo_model(coco_home):
    """The loop no longer requires a model statically -- the driver hands it
    one per turn -- but a profile with a single Model provider still has it
    auto-selected."""
    plan = plan_for(load(), profile="echo")
    assert [e.key for e in plan.order] == [
        "tools",
        "agent-loop",
        "agent-echo",
        "agent-commands",
    ]
    assert plan.selected == {Model: "echo", Loop: "simple"}


def test_the_provider_profiles_pair_the_loop_with_their_model(coco_home):
    """A single provider per capability is still auto-selected, so a profile
    that pairs one model with one loop needs no `[select]` entry."""
    for profile, key in (
        ("openai", "openai"),
        ("openai-responses", "openai-responses"),
        ("anthropic", "anthropic"),
    ):
        plan = plan_for(load(), profile=profile)
        assert [e.key for e in plan.order] == [
            "tools",
            "agent-loop",
            key,
            "agent-commands",
        ]
        assert plan.selected == {Model: key, Loop: "simple"}
