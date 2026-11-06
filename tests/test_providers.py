"""The provider packages: config pool parsing, wire mapping, offline calls.

No network here. Each plugin's client hook (``_client_for``) is replaced with
a scripted fake client (conftest's ``capture_client``), so the call-path tests
drive the whole provider -- config pool, create kwargs, response mapping --
and pin it without a socket.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import openai
import pytest
from coco.agent.capabilities import Loop
from coco.agent.loop import AgentLoop
from coco.api.config import AppConfig
from coco.api.errors import PluginSetupError, ProviderError
from coco.api.models import Message, ToolCall
from coco.api.provider import Model, model_pool
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.plan import Plan, plan_for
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
from conftest import capture_client, discovered, plan_from, write_credentials

pytestmark = pytest.mark.anyio


def openai_plan() -> Plan:
    """The bundled pairing: the openai provider plus the agent loop."""
    return plan_from(discovered(**{"openai": OpenAIModel, "agent-loop": AgentLoop}))


def responses_plan() -> Plan:
    """The responses pairing: the Responses API adapter plus the agent loop."""
    return plan_from(
        discovered(**{"openai-responses": OpenAIResponsesModel, "agent-loop": AgentLoop})
    )


def openai_ctx(section: dict) -> RealContext:
    return RealContext(
        plan=openai_plan(), config=AppConfig(plugin_config={"openai": section})
    )


def responses_ctx(section: dict) -> RealContext:
    return RealContext(
        plan=responses_plan(), config=AppConfig(plugin_config={"openai-responses": section})
    )


@dataclass
class StubTool:
    """A ``Tool`` stand-in: the wire-visible attributes, no behavior."""

    name: str = "find"
    description: str = "Find it"
    parameters: Mapping[str, Any] = field(default_factory=dict)
    read_only: bool = True

    async def run(self, arguments: Mapping[str, Any]) -> str:
        return ""


def fake_sdk_client(capture: list[dict[str, Any]]) -> Any:
    """A stand-in for an SDK client class: records the constructor kwargs."""

    def fake(**kwargs: Any) -> Any:
        capture.append(kwargs)
        return SimpleNamespace()

    return fake


# --- the config pool ----------------------------------------------------------


def test_openai_pool_without_models_table_is_the_main_config():
    section = {"model": "gpt-4o-mini", "base_url": "https://x/v1", "default": "old"}
    pool = model_pool(section, provider="openai")
    assert pool == {"main": {"model": "gpt-4o-mini", "base_url": "https://x/v1"}}


def test_openai_pool_named_configs_have_no_default():
    section = {
        "default": "deep",
        "models": {
            "fast": {"model": "gpt-4o-mini"},
            "deep": {"model": "o3", "base_url": "https://gateway/v1"},
        },
    }
    pool = model_pool(section, provider="openai")
    assert set(pool) == {"fast", "deep"}
    assert pool["deep"]["model"] == "o3"


def test_a_default_key_is_ignored():
    """Older configs keep parsing; the key has no effect and names no config."""
    section = {"default": "nope", "models": {"fast": {"model": "m"}}}
    assert model_pool(section, provider="openai") == {"fast": {"model": "m"}}
    flat = model_pool({"model": "m", "default": "old"}, provider="openai")
    assert flat == {"main": {"model": "m"}}


def test_openai_pool_errors_name_the_problem():
    with pytest.raises(ProviderError) as exc:
        model_pool({"models": {"fast": {"base_url": "https://x"}}}, provider="openai")
    assert "fast" in str(exc.value)
    assert "no model" in str(exc.value)

    with pytest.raises(ProviderError) as exc:
        model_pool({}, provider="openai")
    assert str(exc.value) == "openai: no model configured; declare openai.models entries"

    with pytest.raises(ProviderError) as exc:
        model_pool({"base_url": "https://x"}, provider="openai")
    assert str(exc.value) == "openai: no model configured; declare openai.models entries"


def test_anthropic_pool_same_rules():
    pool = model_pool({"models": {"draft": {"model": "claude-haiku"}}}, provider="anthropic")
    assert pool == {"draft": {"model": "claude-haiku"}}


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


# --- the full call path, offline -------------------------------------------------


async def _set_up_openai(
    section: dict, coco_home, monkeypatch, response: dict[str, Any] | None = None
):
    """The openai pairing over the given section, credentials written, and the
    client hook captured instead of hitting the network. ``response`` scripts
    the canned reply."""
    write_credentials(coco_home, openai_api_key="sk-test")
    captured = capture_client(monkeypatch, OpenAIModel, response=response)
    ctx = openai_ctx(section)
    await Assembler(ctx, openai_plan()).setup_all()
    return ctx.select(Model), captured


async def _set_up_responses(
    section: dict, coco_home, monkeypatch, response: dict[str, Any] | None = None
):
    """The responses pairing, credentials written, client hook captured."""
    write_credentials(coco_home, openai_api_key="sk-test")
    captured = capture_client(monkeypatch, OpenAIResponsesModel, response=response)
    ctx = responses_ctx(section)
    await Assembler(ctx, responses_plan()).setup_all()
    return ctx.select(Model), captured


async def _set_up_anthropic(
    section: dict, coco_home, monkeypatch, response: dict[str, Any] | None = None
):
    """The anthropic profile pairing, credentials written, client hook captured."""
    write_credentials(coco_home, anthropic_api_key="sk-ant-test")
    captured = capture_client(monkeypatch, AnthropicModel, response=response)
    plan = plan_for(load(), profile="anthropic")
    ctx = RealContext(plan=plan, config=AppConfig(plugin_config={"anthropic": section}))
    await Assembler(ctx, plan).setup_all()
    return ctx.select(Model), captured


def failed_client(monkeypatch, plugin_cls) -> None:
    """Replace the plugin's client hook with a fake whose create raises the
    plain error an SDK would surface for a bad key or a network blip."""

    def create(**kwargs: Any) -> Any:
        raise RuntimeError("boom")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=create),
        messages=SimpleNamespace(create=create),
    )
    monkeypatch.setattr(plugin_cls, "_client_for", lambda self, name: client)


@pytest.mark.parametrize(
    ("plugin_cls", "set_up", "label"),
    (
        (OpenAIModel, _set_up_openai, "openai"),
        (OpenAIResponsesModel, _set_up_responses, "openai-responses"),
        (AnthropicModel, _set_up_anthropic, "anthropic"),
    ),
    ids=("chat", "responses", "anthropic"),
)
async def test_an_sdk_call_failure_raises_provider_error(
    plugin_cls, set_up, label, coco_home, monkeypatch
):
    """A failed SDK call (bad key, rate limit, network) surfaces as
    ProviderError naming the adapter, the original exception chained."""
    model, _ = await set_up({"model": "m"}, coco_home, monkeypatch)
    failed_client(monkeypatch, plugin_cls)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], model="main")

    assert str(exc.value).startswith(f"{label}: ")
    assert "boom" in str(exc.value)
    assert isinstance(exc.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    ("set_up", "label"),
    (
        (_set_up_openai, "openai"),
        (_set_up_responses, "openai-responses"),
        (_set_up_anthropic, "anthropic"),
    ),
    ids=("chat", "responses", "anthropic"),
)
async def test_complete_without_a_selection_is_refused(set_up, label, coco_home, monkeypatch):
    """No configuration default exists: ``model=None`` fails loudly, naming the
    adapter and the configs the caller may select."""
    section = {"models": {"fast": {"model": "m"}, "deep": {"model": "m"}}}
    model, captured = await set_up(section, coco_home, monkeypatch)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")])

    assert str(exc.value) == f"{label}: no model selected; available: deep, fast"
    assert captured["calls"] == [], "nothing reached the client"


async def test_complete_uses_the_named_config(coco_home, monkeypatch):
    """The named config decides the model on the wire; an unknown name is a
    loud error listing what exists."""
    section = {
        "default": "fast",
        "models": {
            "fast": {"model": "gpt-4o-mini"},
            "deep": {"model": "o3"},
        },
    }
    model, captured = await _set_up_openai(section, coco_home, monkeypatch)

    reply = await model.complete([Message.human("hi")], model="fast")
    assert reply == Message.agent("ok")
    assert captured["calls"][-1]["model"] == "gpt-4o-mini"
    assert captured["names"] == ["fast"]

    await model.complete([Message.human("hi")], model="deep")
    assert captured["calls"][-1]["model"] == "o3"

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], model="nope")
    assert "nope" in str(exc.value)
    assert "deep, fast" in str(exc.value)


async def test_openai_chat_complete_pins_the_kwargs_shape(coco_home, monkeypatch):
    """No tools and no extra_body in the entry: those keys stay off the call,
    and the timeout defaults to 120.0."""
    model, captured = await _set_up_openai({"model": "gpt-4o-mini"}, coco_home, monkeypatch)

    await model.complete([Message.human("hi")], model="main")
    assert captured["calls"][-1] == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": 120.0,
    }


async def test_openai_chat_complete_passes_extra_body_and_timeout(coco_home, monkeypatch):
    """An entry's ``extra_body`` rides through to the create call, and its
    ``timeout`` overrides the default."""
    section = {"model": "m", "extra_body": {"temperature": 0.5}, "timeout": 5}
    model, captured = await _set_up_openai(section, coco_home, monkeypatch)

    await model.complete([Message.human("hi")], model="main", tools=[StubTool()])
    assert captured["calls"][-1] == {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": 5.0,
        "extra_body": {"temperature": 0.5},
        "tools": [
            {
                "type": "function",
                "function": {"name": "find", "description": "Find it", "parameters": {}},
            }
        ],
    }


async def test_openai_chat_complete_maps_a_tool_session_onto_the_wire(coco_home, monkeypatch):
    """A session with tool traffic: the assistant turn sends its requests as
    tool_calls with null content, each result answers as role tool with the
    call's id."""
    session = [
        Message.human("find it"),
        Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)),
        Message.tool("c1", "found"),
        Message.agent("here"),
    ]
    model, captured = await _set_up_openai({"model": "gpt-4o-mini"}, coco_home, monkeypatch)

    await model.complete(session, model="main")
    assert captured["calls"][-1]["messages"] == [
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


async def test_openai_chat_complete_returns_the_requested_tool_calls(coco_home, monkeypatch):
    """A tool-call response becomes an assistant message carrying ToolCalls --
    the arguments stay the JSON text the model produced."""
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
    model, captured = await _set_up_openai(
        {"model": "gpt-4o-mini"}, coco_home, monkeypatch, response=response
    )

    reply = await model.complete([Message.human("hi")], model="main")
    assert reply == Message.agent(
        "", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)
    )
    assert captured["calls"][-1]["model"] == "gpt-4o-mini"


async def test_responses_complete_round_trips_a_tool_call(coco_home, monkeypatch):
    """The responses adapter: history becomes input items (the tool request a
    function_call item, the result a function_call_output item) and a
    function_call reply becomes ToolCalls."""
    response = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "using"}]},
            {"type": "function_call", "call_id": "c1", "name": "find", "arguments": '{"q": "x"}'},
        ]
    }
    section = {"models": {"deep": {"model": "gpt-5-mini"}}}
    model, captured = await _set_up_responses(section, coco_home, monkeypatch, response=response)

    session = [
        Message.human("find it"),
        Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)),
        Message.tool("c1", "found"),
    ]
    reply = await model.complete(session, model="deep")
    assert reply == Message.agent(
        "using", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)
    )
    assert captured["calls"][-1]["model"] == "gpt-5-mini"
    assert captured["calls"][-1]["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "find it"}]},
        {"type": "function_call", "call_id": "c1", "name": "find", "arguments": '{"q": "x"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "found"},
    ]
    assert captured["calls"][-1]["timeout"] == 120.0
    assert "tools" not in captured["calls"][-1]


async def test_a_missing_api_key_fails_the_assembly_loudly(coco_home):
    """No credentials is a setup-time failure naming the secret -- not a
    failure of the first turn, after the session has started."""
    ctx = openai_ctx({})

    with pytest.raises(PluginSetupError) as exc:
        await Assembler(ctx, openai_plan()).setup_all()

    assert isinstance(exc.value.__cause__, ProviderError)
    assert "openai_api_key" in str(exc.value.__cause__)


async def test_anthropic_complete_carries_max_tokens_and_tools(coco_home, monkeypatch):
    """The anthropic shape: model and max_tokens on the create call, tools as
    input schemas."""
    section = {"models": {"deep": {"model": "claude-sonnet-4-5", "max_tokens": 512}}}
    model, captured = await _set_up_anthropic(section, coco_home, monkeypatch)

    reply = await model.complete([Message.human("hi")], model="deep", tools=[StubTool()])
    assert reply == Message.agent("ok")
    assert captured["calls"][-1] == {
        "model": "claude-sonnet-4-5",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "hi"}],
        "timeout": 120.0,
        "tools": [{"name": "find", "description": "Find it", "input_schema": {}}],
    }


async def test_anthropic_round_trip_merges_consecutive_tool_results(coco_home, monkeypatch):
    """Two tool_use requests ride out as one assistant message; their results
    come back as one user message of tool_result blocks, in order. An assistant
    turn with empty content sends no text block."""
    session = [
        Message.human("find it"),
        Message.agent(
            "",
            tool_calls=(
                ToolCall(id="c1", name="find", arguments='{"q": "x"}'),
                ToolCall(id="c2", name="read", arguments="{}"),
            ),
        ),
        Message.tool("c1", "one"),
        Message.tool("c2", "two"),
    ]
    section = {"models": {"deep": {"model": "claude-sonnet-4-5"}}}
    model, captured = await _set_up_anthropic(section, coco_home, monkeypatch)

    await model.complete(session, model="deep")
    assert captured["calls"][-1]["messages"] == [
        {"role": "user", "content": "find it"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "c1", "name": "find", "input": {"q": "x"}},
                {"type": "tool_use", "id": "c2", "name": "read", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "one"},
                {"type": "tool_result", "tool_use_id": "c2", "content": "two"},
            ],
        },
    ]


# --- the SDK clients: agent, headers, keys ---------------------------------------


async def test_the_openai_client_carries_the_coco_agent_and_entry_headers(coco_home, monkeypatch):
    """The SDK client is built with the coco user agent plus the entry's own
    ``headers`` -- which win, so a gateway can stamp its own agent string."""
    section = {
        "default": "fast",
        "models": {
            "fast": {"model": "m", "headers": {"X-Team": "coco"}},
            "spoof": {"model": "m", "headers": {"User-Agent": "gateway/1"}},
        },
    }
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(openai, "OpenAI", fake_sdk_client(built))
    write_credentials(coco_home, openai_api_key="sk-test")
    ctx = openai_ctx(section)
    await Assembler(ctx, openai_plan()).setup_all()
    model = ctx.select(Model)

    model = cast(OpenAIModel, ctx.select(Model))
    model._client_for("fast")
    model._client_for("spoof")
    assert built[-2]["base_url"] == "https://api.openai.com/v1"
    assert built[-2]["api_key"] == "sk-test"
    assert built[-2]["default_headers"]["User-Agent"].startswith("coco/")
    assert built[-2]["default_headers"]["X-Team"] == "coco"
    assert built[-1]["default_headers"] == {"User-Agent": "gateway/1"}


async def test_an_entry_can_name_its_own_api_key(coco_home, monkeypatch):
    """One path, two accounts: each named config may point at its own secret,
    and the other entries keep the section default's key."""
    section = {
        "default": "fast",
        "models": {
            "fast": {"model": "m1"},
            "pro": {"model": "m2", "api_key_secret": "pro_key"},
        },
    }
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(openai, "OpenAI", fake_sdk_client(built))
    write_credentials(coco_home, openai_api_key="sk-section", pro_key="sk-pro")
    ctx = openai_ctx(section)
    await Assembler(ctx, openai_plan()).setup_all()
    model = cast(OpenAIModel, ctx.select(Model))

    model._client_for("fast")
    model._client_for("pro")
    assert [b["api_key"] for b in built] == ["sk-section", "sk-pro"]


async def test_an_entry_without_its_key_falls_back_to_the_section_key(coco_home, monkeypatch):
    section = {"models": {"only": {"model": "m"}}}
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(openai, "OpenAI", fake_sdk_client(built))
    write_credentials(coco_home, openai_api_key="sk-section")
    ctx = openai_ctx(section)
    await Assembler(ctx, openai_plan()).setup_all()

    cast(OpenAIModel, ctx.select(Model))._client_for("only")
    assert built[-1]["api_key"] == "sk-section"


async def test_an_encrypted_credential_decrypts_on_the_path(coco_home, monkeypatch):
    """An enc:v1 value in credentials.toml reaches the client as the key."""
    from coco.core.crypto import encrypt, load_or_create_keyfile
    from coco.core.paths import keyfile

    key = load_or_create_keyfile(keyfile())
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(openai, "OpenAI", fake_sdk_client(built))
    write_credentials(coco_home, openai_api_key=encrypt("sk-test", key))
    ctx = openai_ctx({"model": "gpt-4o-mini"})
    await Assembler(ctx, openai_plan()).setup_all()

    cast(OpenAIModel, ctx.select(Model))._client_for("main")
    assert built[-1]["api_key"] == "sk-test"


async def test_the_anthropic_client_carries_the_agent_and_the_entry_base_url(coco_home, monkeypatch):
    """The anthropic SDK client: the coco agent plus entry headers, the key,
    and a per-entry base_url moving the endpoint."""
    section = {
        "default": "deep",
        "models": {"deep": {"model": "claude", "base_url": "https://gw.internal", "headers": {"X-Team": "coco"}}},
    }
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(anthropic, "Anthropic", fake_sdk_client(built))
    write_credentials(coco_home, anthropic_api_key="sk-ant")
    plan = plan_for(load(), profile="anthropic")
    ctx = RealContext(plan=plan, config=AppConfig(plugin_config={"anthropic": section}))
    await Assembler(ctx, plan).setup_all()

    cast(AnthropicModel, ctx.select(Model))._client_for("deep")
    assert built[-1]["base_url"] == "https://gw.internal"
    assert built[-1]["api_key"] == "sk-ant"
    assert built[-1]["default_headers"]["User-Agent"].startswith("coco/")
    assert built[-1]["default_headers"]["X-Team"] == "coco"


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


def test_the_agent_profile_still_selects_the_echo_model(coco_home):
    plan = plan_for(load(), profile="agent")
    assert [e.key for e in plan.order] == [
        "tools",
        "agent-echo",
        "agent-loop",
        "agent-commands",
    ]
    assert plan.selected == {Model: "echo", Loop: "simple"}


def test_the_provider_profiles_pair_the_loop_with_their_model(coco_home):
    for profile, key in (
        ("openai", "openai"),
        ("openai-responses", "openai-responses"),
        ("anthropic", "anthropic"),
    ):
        plan = plan_for(load(), profile=profile)
        assert [e.key for e in plan.order] == [
            "tools",
            key,
            "agent-loop",
            "agent-commands",
        ]
        assert plan.selected == {Model: key, Loop: "simple"}

def test_each_provider_declares_its_preset_catalogue():
    """Presets are static declarations on the adapter class, read without any
    setup; they are suggestions a front lists, nothing the core consumes."""
    assert [preset.model for preset in OpenAIModel.presets] == ["gpt-4o-mini", "gpt-4o", "o3"]
    assert [preset.model for preset in OpenAIResponsesModel.presets] == ["gpt-5"]
    assert [preset.model for preset in AnthropicModel.presets] == [
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-haiku-5-5",
    ]
