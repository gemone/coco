"""The provider packages: spec mapping, wire conversion, offline calls.

No network here. Each SDK constructor is replaced with a scripted fake, so the
call-path tests drive the whole adapter -- credential lookup, client caching,
create kwargs, response mapping, streamed fragments -- and pin it without a
socket.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import openai
import pytest
from coco.agent.capabilities import Loop, Toolset
from coco.api import BackgroundTasks, ReviewGuard, Sessions
from coco.agent.loop import AgentLoop
from coco.api.config import AppConfig
from coco.api.errors import (
    AUTH,
    BILLING,
    CONTEXT_OVERFLOW,
    RATE_LIMITED,
    SERVER,
    ProviderError,
)
from coco.api.models import ImagePart, Message, ToolCall
from coco.api.plugin import Plugin
from coco.api.provider import (
    TRUNCATED_REPLY_TEXT,
    CachePolicy,
    Delta,
    DeltaKind,
    FailureMode,
    FailureTier,
    Model,
    ModelSpec,
    status_reason,
)
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.plan import plan_for
from coco.provider_anthropic.convert import from_messages_response, to_messages, to_tools
from coco.provider_anthropic.provider import AnthropicModel
from coco.provider_openai.convert import _usage_from, from_chat_completion, to_chat_messages, to_chat_tools
from coco.provider_openai.convert_responses import (
    from_responses_response,
    to_responses_input,
    to_responses_tools,
)
from coco.provider_openai.provider import OpenAIModel, OpenAIResponsesModel
from coco.runtime.assembly import Assembler
from conftest import discovered, plan_from, write_credentials

pytestmark = pytest.mark.anyio

#: One inline image, shared by the image-mapping tests.
_IMAGE = ImagePart(media_type="image/png", data="aGk=", name="shot.png")

#: Every adapter and the async SDK client class it builds.
_ADAPTERS: dict[type[Plugin], tuple[Any, str]] = {
    OpenAIModel: (openai, "AsyncOpenAI"),
    OpenAIResponsesModel: (openai, "AsyncOpenAI"),
    AnthropicModel: (anthropic, "AsyncAnthropic"),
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


def sdk_item(payload: dict[str, Any]) -> SimpleNamespace:
    """An SDK model stand-in whose ``model_dump`` answers the scripted dict."""
    return SimpleNamespace(model_dump=lambda: dict(payload))


class FakeStream:
    """A scripted async response stream.

    Yields the scripted payloads in order and records that it was closed; an
    item that is an exception is raised instead, scripting an iteration
    failure.
    """

    def __init__(self, items: Sequence[Any]) -> None:
        self._items = list(items)
        self.closed = False

    def __aiter__(self) -> FakeStream:
        return self

    async def __anext__(self) -> Any:
        if not self._items:
            raise StopAsyncIteration
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True


def scripted_sdk(
    monkeypatch,
    module: Any,
    attr: str,
    response: dict[str, Any] | None = None,
    stream_items: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Replace an SDK client class with a fake.

    ``clients`` records every constructor call's kwargs, ``calls`` every
    ``create`` call's kwargs and ``streams`` every fake stream handed out. A
    ``stream=True`` request answers with a :class:`FakeStream` over
    ``stream_items``; any other request answers with ``response`` -- or a
    canned shape all three mappers accept -- as its ``model_dump``.
    """
    captured: dict[str, Any] = {"clients": [], "calls": [], "streams": []}
    scripted = response if response is not None else {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "content": [{"type": "text", "text": "ok"}],
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
    }

    async def create(**kwargs: Any) -> Any:
        captured["calls"].append(kwargs)
        if kwargs.get("stream"):
            assert stream_items is not None, "a streamed request needs scripted items"
            stream = FakeStream([
                item if isinstance(item, Exception) else sdk_item(item)
                for item in stream_items
            ])
            captured["streams"].append(stream)
            return stream
        return sdk_item(scripted)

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
    plugin_cls: type[Plugin],
    monkeypatch,
    response: dict[str, Any] | None = None,
    stream_items: Sequence[Any] | None = None,
) -> tuple[RealContext, Model, dict[str, Any]]:
    """Assemble one adapter alone over an empty config: setup reads nothing."""
    plan = plan_from(discovered(provider=plugin_cls))
    ctx = RealContext(plan=plan, config=AppConfig())
    module, attr = _ADAPTERS[plugin_cls]
    captured = scripted_sdk(monkeypatch, module, attr, response, stream_items)
    await Assembler(ctx, plan).setup_all()
    return ctx, ctx.select(Model), captured


def responses_only_client(monkeypatch) -> dict[str, Any]:
    """A Responses client whose ``create`` takes only real Responses parameter
    names -- no ``**kwargs`` -- so a stray Chat Completions key fails the way
    the SDK does."""
    captured: dict[str, Any] = {"calls": []}

    async def create(
        *,
        model: str,
        input: Any,
        timeout: float,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        instructions: str | None = None,
        tools: Any = None,
    ) -> Any:
        captured["calls"].append(
            {
                "model": model,
                "input": input,
                "timeout": timeout,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "instructions": instructions,
                "tools": tools,
            }
        )
        return sdk_item(
            {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
                ]
            }
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(OpenAIResponsesModel, "_client_for", lambda self, spec: client)
    return captured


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
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "find", "arguments": '{"q": "x"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "found"},
        {"role": "assistant", "content": "here"},
    ]


def test_openai_mapping_expands_user_parts_into_text_and_image_url():
    session = [Message.human("look", images=(_IMAGE,))]
    assert to_chat_messages(session) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            ],
        }
    ]


def test_openai_mapping_accepts_an_image_only_user_message():
    session = [Message.human("", images=(_IMAGE,))]
    assert to_chat_messages(session) == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            ],
        }
    ]


def test_openai_mapping_refuses_an_assistant_image_part():
    session = [Message(role="assistant", content=(_IMAGE,))]
    with pytest.raises(ProviderError) as exc:
        to_chat_messages(session)
    assert "image" in str(exc.value)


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


def test_responses_input_expands_user_parts_into_input_text_and_input_image():
    session = [Message.human("look", images=(_IMAGE,))]
    assert to_responses_input(session) == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aGk=",
                    "detail": "auto",
                },
            ],
        }
    ]


def test_responses_input_accepts_an_image_only_user_message():
    session = [Message.human("", images=(_IMAGE,))]
    assert to_responses_input(session) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aGk=",
                    "detail": "auto",
                },
            ],
        }
    ]


def test_responses_input_refuses_an_assistant_image_part():
    session = [Message(role="assistant", content=(_IMAGE,))]
    with pytest.raises(ProviderError) as exc:
        to_responses_input(session)
    assert "image" in str(exc.value)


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


def test_responses_reasoning_only_output_is_an_empty_reply():
    """A completed reply that spent itself on reasoning is empty, not a shape
    error: the loop retries it as ``empty_reply``."""
    reply = from_responses_response(
        {
            "status": "completed",
            "output": [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "hmm"}]}],
        }
    )
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "stop"


def test_responses_incomplete_empty_output_is_a_length_reply():
    """An incomplete reply with no text and no calls is a truncated empty
    message, so the loop's ``truncated_empty`` guard can recover."""
    reply = from_responses_response(
        {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
        }
    )
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "length"


def test_responses_incomplete_reasoning_only_is_a_length_reply():
    reply = from_responses_response(
        {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"type": "reasoning", "summary": []}],
        }
    )
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "length"


def test_responses_empty_completed_output_is_a_shape_error():
    """A completed reply with no output items and no reasoning is still
    malformed -- only truncation or a reasoning item makes emptiness a reply."""
    with pytest.raises(ProviderError) as exc:
        from_responses_response({"status": "completed", "output": []})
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


def test_anthropic_mapping_expands_user_parts_into_text_and_image_blocks():
    session = [Message.human("look", images=(_IMAGE,))]
    assert to_messages(session) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
                },
            ],
        }
    ]


def test_anthropic_mapping_accepts_an_image_only_user_message():
    session = [Message.human("", images=(_IMAGE,))]
    assert to_messages(session) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
                },
            ],
        }
    ]


def test_anthropic_mapping_refuses_an_assistant_image_part():
    session = [Message(role="assistant", content=(_IMAGE,))]
    with pytest.raises(ProviderError) as exc:
        to_messages(session)
    assert "image" in str(exc.value)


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


@pytest.mark.parametrize(
    "block",
    [
        {"type": "thinking", "thinking": "hmm"},
        {"type": "redacted_thinking", "data": "abc"},
    ],
)
def test_anthropic_reasoning_only_response_is_an_empty_reply(block):
    """A thinking-only reply is empty, not a shape error: the loop retries it
    as ``empty_reply`` and keeps the stop reason."""
    reply = from_messages_response({"content": [block], "stop_reason": "end_turn"})
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "stop"


def test_anthropic_empty_content_without_truncation_is_a_shape_error():
    """No blocks, no reasoning, not ``max_tokens``: still a malformed reply."""
    with pytest.raises(ProviderError) as exc:
        from_messages_response({"content": [], "stop_reason": "end_turn"})
    assert "anthropic" in str(exc.value)
    with pytest.raises(ProviderError):
        from_messages_response({"content": []})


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


async def test_openai_chat_sends_the_system_prompt_as_a_leading_message(coco_home, monkeypatch):
    """``ModelSpec.system`` rides as the first Chat Completions message, so
    the conversation keeps its own roles untouched."""
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m", system="be brief"))

    assert captured["calls"][-1]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]


async def test_openai_responses_sends_the_system_prompt_as_instructions(coco_home, monkeypatch):
    """The Responses API has a top-level ``instructions`` slot; an empty
    system prompt leaves it unset rather than sending an empty value."""
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m", system="be brief"))

    assert captured["calls"][-1]["instructions"] == "be brief"

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert "instructions" not in captured["calls"][-1]


async def test_anthropic_sends_the_system_prompt_top_level(coco_home, monkeypatch):
    """Anthropic's Messages API takes ``system`` beside the conversation, not
    as a message; an empty prompt omits the parameter."""
    _, model, captured = await set_up(AnthropicModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m", system="be brief"))

    assert captured["calls"][-1]["system"] == "be brief"

    await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert "system" not in captured["calls"][-1]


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


async def test_responses_translates_max_tokens_to_max_output_tokens(coco_home, monkeypatch):
    """A wire-agnostic spec carrying the Chat Completions key reaches the
    Responses API under its own output-cap name."""
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch)
    captured = responses_only_client(monkeypatch)

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m", params={"max_tokens": 512})
    )

    assert reply == Message.agent("ok")
    call = captured["calls"][-1]
    assert call["model"] == "m"
    assert call["max_output_tokens"] == 512


async def test_responses_keeps_max_output_tokens_as_written(coco_home, monkeypatch):
    """The Responses key passes through untouched, beside the other params."""
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch)
    captured = responses_only_client(monkeypatch)

    reply = await model.complete(
        [Message.human("hi")],
        spec=ModelSpec(id="m", params={"max_output_tokens": 512, "temperature": 0}),
    )

    assert reply == Message.agent("ok")
    call = captured["calls"][-1]
    assert call["max_output_tokens"] == 512
    assert call["temperature"] == 0


async def test_responses_refuses_both_output_cap_keys(coco_home, monkeypatch):
    """Both wire names together are ambiguous; the spec is refused before any
    call, naming both keys."""
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch)
    captured = responses_only_client(monkeypatch)

    with pytest.raises(ProviderError) as exc:
        await model.complete(
            [Message.human("hi")],
            spec=ModelSpec(id="m", params={"max_tokens": 512, "max_output_tokens": 256}),
        )

    message = str(exc.value)
    assert "openai-responses" in message
    assert "max_tokens" in message and "max_output_tokens" in message
    assert captured["calls"] == []


async def test_anthropic_complete_defaults_max_tokens(coco_home, monkeypatch):
    """``max_tokens`` is required by the Messages API: the adapter supplies its
    tool-call-sized default when the spec does not."""
    _, model, captured = await set_up(AnthropicModel, monkeypatch)

    await model.complete([Message.human("hi")], spec=ModelSpec(id="claude"), tools=[StubTool()])

    assert captured["calls"][-1] == {
        "model": "claude",
        "max_tokens": 8192,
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
    """An enc:v1 value in credentials.yaml reaches the client as the key."""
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
    spec = ModelSpec(
        id="m", params={"model": "other", "messages": [], "timeout": 1, "system": "hijack"}
    )

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=spec)

    message = str(exc.value)
    assert "model" in message and "messages" in message and "timeout" in message
    assert "system" in message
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

    async def create(**kwargs: Any) -> Any:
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


class _RateLimited(Exception):
    """An SDK refusal carrying the HTTP status the SDK errors attach."""

    status_code = 429


def _refusing_client(exc: Exception) -> SimpleNamespace:
    """A client whose every create refuses with ``exc``."""

    async def create(**kwargs: Any) -> Any:
        raise exc

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=create),
        messages=SimpleNamespace(create=create),
    )


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_a_429_sdk_call_raises_quota_exceeded(plugin_cls, coco_home, monkeypatch):
    """HTTP 429 is the quota/rate-limit signal: the adapter raises the specific
    type so the loop can abort the turn instead of retrying it."""
    _, model, _ = await set_up(plugin_cls, monkeypatch)
    refusal = _RateLimited("slow down")
    monkeypatch.setattr(plugin_cls, "_client_for", lambda self, spec: _refusing_client(refusal))

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    label = plugin_cls.provides[0][1]
    assert str(exc.value) == f"{label}: slow down"
    assert exc.value.reason == RATE_LIMITED
    assert exc.value.status == 429
    assert isinstance(exc.value.__cause__, _RateLimited)


async def test_a_quota_message_without_a_status_raises_quota_exceeded(coco_home, monkeypatch):
    """A gateway may spell the refusal in the message instead of attaching a
    status; the same classification applies."""
    _, model, _ = await set_up(OpenAIModel, monkeypatch)
    refusal = RuntimeError("insufficient quota for this project")
    monkeypatch.setattr(OpenAIModel, "_client_for", lambda self, spec: _refusing_client(refusal))

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))
    assert exc.value.reason == RATE_LIMITED


async def test_a_429_during_stream_iteration_raises_quota_exceeded(coco_home, monkeypatch):
    """The refusal can arrive on the stream's first read; iteration failures are
    classified by the same rule."""
    _, model, _ = await set_up(OpenAIModel, monkeypatch, stream_items=[_RateLimited("slow down")])

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)
    assert exc.value.reason == RATE_LIMITED


class _StatusError(Exception):
    """A refusal carrying the HTTP status and structured body an SDK exposes."""

    def __init__(
        self, message: str, *, status_code: int, code: str = "", error_type: str = ""
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code or None
        self.type = error_type or None
        self.body = {
            "type": "error",
            "error": {
                "type": error_type or "invalid_request_error",
                "code": code or None,
                "message": message,
            },
        }


@pytest.mark.parametrize(
    ("plugin_cls", "refusal"),
    [
        (
            AnthropicModel,
            _StatusError(
                "prompt is too long: 213456 tokens > 200000 maximum",
                status_code=400,
                error_type="invalid_request_error",
            ),
        ),
        (
            OpenAIModel,
            _StatusError(
                "This model's maximum context length is 128000 tokens.",
                status_code=400,
                code="context_length_exceeded",
            ),
        ),
        (
            OpenAIResponsesModel,
            _StatusError(
                "input exceeds the context window",
                status_code=400,
                code="context_length_exceeded",
            ),
        ),
        # A gateway that spells the condition only in the message, no code.
        (
            AnthropicModel,
            _StatusError("request exceeds the maximum context length", status_code=400),
        ),
    ],
    ids=["anthropic-message", "openai-chat-code", "openai-responses-code", "anthropic-text"],
)
async def test_a_context_overflow_refusal_is_classified(plugin_cls, refusal, coco_home, monkeypatch):
    """A prompt over the model's context limit is its own normalized reason in
    every adapter -- distinct from auth, billing, rate-limit and server -- so
    the loop can fold and retry without parsing the message text."""
    _, model, _ = await set_up(plugin_cls, monkeypatch)
    monkeypatch.setattr(plugin_cls, "_client_for", lambda self, spec: _refusing_client(refusal))

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert exc.value.reason == CONTEXT_OVERFLOW
    assert exc.value.status == 400
    assert isinstance(exc.value.__cause__, _StatusError)


async def test_a_context_overflow_message_without_a_status_is_classified(coco_home, monkeypatch):
    """A gateway that reports the overflow only as text still yields the reason."""
    _, model, _ = await set_up(OpenAIModel, monkeypatch)
    refusal = RuntimeError("This model's maximum context length is 128000 tokens")
    monkeypatch.setattr(OpenAIModel, "_client_for", lambda self, spec: _refusing_client(refusal))

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert exc.value.reason == CONTEXT_OVERFLOW


@pytest.mark.parametrize("plugin_cls", [OpenAIModel, OpenAIResponsesModel, AnthropicModel])
async def test_an_ordinary_bad_request_is_not_a_context_overflow(plugin_cls, coco_home, monkeypatch):
    """An unrelated HTTP 400 -- an invalid parameter, say -- keeps the
    unclassified reason; overflow classification never swallows it."""
    _, model, _ = await set_up(plugin_cls, monkeypatch)
    refusal = _StatusError("invalid parameter: temperature must be positive", status_code=400)
    monkeypatch.setattr(plugin_cls, "_client_for", lambda self, spec: _refusing_client(refusal))

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert exc.value.reason is None


def test_the_shared_status_ladder_maps_http_statuses_to_reasons():
    """The ladder every adapter starts from: rate limit, billing, auth, server;
    anything else leaves classification to the adapter."""
    assert status_reason(429) == RATE_LIMITED
    assert status_reason(402) == BILLING
    assert status_reason(401) == AUTH
    assert status_reason(403) == AUTH
    assert status_reason(500) == SERVER
    assert status_reason(503) == SERVER
    assert status_reason(400) is None
    assert status_reason(404) is None
    assert status_reason(None) is None


async def test_a_responses_stream_overflow_event_is_classified(coco_home, monkeypatch):
    """A ``response.failed`` stream event naming the overflow carries the
    reason too, so a streamed overflow recovers like a buffered one."""
    event = {
        "type": "response.failed",
        "response": {
            "error": {
                "code": "context_length_exceeded",
                "message": "Your input exceeds the context window",
            }
        },
    }
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=[event])

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert exc.value.reason == CONTEXT_OVERFLOW


# --- streaming -----------------------------------------------------------------


def body_texts(fragments: Sequence[Delta]) -> list[str]:
    """The reply-body texts a sink received, in order."""
    return [fragment.text for fragment in fragments if fragment.kind is DeltaKind.TEXT]


def reasoning_texts(fragments: Sequence[Delta]) -> list[str]:
    """The reasoning texts a sink received, in order."""
    return [fragment.text for fragment in fragments if fragment.kind is DeltaKind.REASONING]


def _sink(delta: Delta) -> None:
    """A sink that discards every fragment; for calls that must stream."""


async def test_openai_chat_streams_text_fragments_in_order(coco_home, monkeypatch):
    """Each chunk's body fragment reaches the sink as it arrives, and the
    accumulated text is the authoritative reply."""
    chunks = [
        {"choices": [{"delta": {"role": "assistant", "content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    _, model, captured = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["Hel", "lo"]
    assert reply.text == "Hello"
    assert reply.finish_reason == "stop"
    assert captured["calls"][-1]["stream"] is True
    assert captured["streams"][-1].closed


async def test_openai_chat_streams_reasoning_before_text(coco_home, monkeypatch):
    """Both reasoning spellings reach the sink as REASONING, ahead of the body;
    reasoning never enters the authoritative reply."""
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "let me"}}]},
        {"choices": [{"delta": {"reasoning": " think"}}]},
        {"choices": [{"delta": {"content": "answer"}}]},
    ]
    _, model, _ = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert [(fragment.kind, fragment.text) for fragment in fragments] == [
        (DeltaKind.REASONING, "let me"),
        (DeltaKind.REASONING, " think"),
        (DeltaKind.TEXT, "answer"),
    ]
    assert reply == Message.agent("answer")


async def test_openai_chat_splits_a_chunk_carrying_reasoning_and_text(coco_home, monkeypatch):
    """One chunk can carry both channels; the reasoning fragment comes first."""
    chunks = [{"choices": [{"delta": {"reasoning_content": "hmm", "content": "ok"}}]}]
    _, model, _ = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert [(fragment.kind, fragment.text) for fragment in fragments] == [
        (DeltaKind.REASONING, "hmm"),
        (DeltaKind.TEXT, "ok"),
    ]
    assert reply == Message.agent("ok")


async def test_openai_chat_tolerates_a_usage_only_chunk(coco_home, monkeypatch):
    """A usage-only chunk carries no choices: it neither reaches the sink nor
    disturbs the accumulated text."""
    chunks = [
        {"choices": [{"delta": {"content": "a"}}]},
        {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        {"choices": [{"delta": {"content": "b"}}]},
    ]
    _, model, _ = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["a", "b"]
    assert reply.text == "ab"
    assert reply.usage == {"input_tokens": 1, "output_tokens": 1}


async def test_openai_chat_gives_a_no_argument_tool_empty_json(coco_home, monkeypatch):
    """A zero-argument call streams no argument fragments; the assembled reply
    carries ``{}``, which the loop can parse, not an empty string."""
    chunks = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "ping"}}
        ]}}]},
    ]
    _, model, _ = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert reply == Message.agent("", tool_calls=(ToolCall(id="c1", name="ping", arguments="{}"),))


async def test_openai_chat_assembles_fragmented_tool_calls(coco_home, monkeypatch):
    """A tool call's id, name and arguments arrive across chunks; they are
    joined per index, and a tool-only reply streams no body."""
    chunks = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "", "type": "function", "function": {"name": "fi", "arguments": '{"q":'}}
        ]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "nd", "arguments": ' "x"}'}}
        ]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 1, "id": "c2", "function": {"name": "read", "arguments": "{}"}}
        ]}}]},
    ]
    _, model, captured = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert fragments == []
    assert reply == Message.agent(
        "",
        tool_calls=(
            ToolCall(id="c1", name="find", arguments='{"q": "x"}'),
            ToolCall(id="c2", name="read", arguments="{}"),
        ),
    )
    assert captured["streams"][-1].closed


async def test_responses_stream_forwards_deltas_and_finalizes_on_completed(coco_home, monkeypatch):
    """``response.output_text.delta`` events feed the sink verbatim; the
    ``response.completed`` event carries the authoritative reply."""
    events = [
        {"type": "response.output_text.delta", "delta": "lo"},
        {"type": "response.output_text.delta", "delta": "ok"},
        {"type": "response.output_text.delta", "delta": ""},
        {
            "type": "response.completed",
            "response": {
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "look"}]}]
            },
        },
    ]
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["lo", "ok"]
    assert reply == Message.agent("look")
    assert captured["calls"][-1]["stream"] is True
    assert captured["streams"][-1].closed


async def test_responses_stream_forwards_reasoning_events(coco_home, monkeypatch):
    """Summary and raw reasoning deltas both stream as REASONING, ahead of the
    body; the completed response supplies the authoritative reply."""
    events = [
        {"type": "response.reasoning_summary_text.delta", "delta": "sum"},
        {"type": "response.reasoning_text.delta", "delta": "raw"},
        {"type": "response.output_text.delta", "delta": "body"},
        {
            "type": "response.completed",
            "response": {
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "body"}]}]
            },
        },
    ]
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert [(fragment.kind, fragment.text) for fragment in fragments] == [
        (DeltaKind.REASONING, "sum"),
        (DeltaKind.REASONING, "raw"),
        (DeltaKind.TEXT, "body"),
    ]
    assert reply == Message.agent("body")


async def test_responses_stream_treats_incomplete_output_as_a_reply(coco_home, monkeypatch):
    """A truncated response (``response.incomplete``) is a normal reply on the
    buffered path too, so streaming must map it rather than fail."""
    events = [
        {"type": "response.output_text.delta", "delta": "trun"},
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "truncated"}]}],
            },
        },
    ]
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["trun"]
    assert reply.text == "truncated"
    assert reply.finish_reason == "length"
    assert captured["streams"][-1].closed


async def test_responses_stream_reasoning_only_is_an_empty_reply(coco_home, monkeypatch):
    """Reasoning deltas with a completed reasoning-only output are an empty
    reply, not a shape error that aborts the turn."""
    events = [
        {"type": "response.reasoning_text.delta", "delta": "hmm"},
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{"type": "reasoning", "summary": []}],
            },
        },
    ]
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert reasoning_texts(fragments) == ["hmm"]
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "stop"
    assert captured["streams"][-1].closed


async def test_responses_stream_incomplete_empty_is_a_length_reply(coco_home, monkeypatch):
    """An incomplete stream that produced no text and no calls is a truncated
    empty reply, so the loop's length guard can recover."""
    events = [
        {"type": "response.reasoning_summary_text.delta", "delta": "sum"},
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
        },
    ]
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert reasoning_texts(fragments) == ["sum"]
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "length"
    assert captured["streams"][-1].closed


async def test_responses_stream_completed_response_carries_tool_calls(coco_home, monkeypatch):
    """``function_call`` output items on the terminal response become
    ToolCalls, exactly as on the buffered path."""
    events = [
        {"type": "response.output_text.delta", "delta": "using"},
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "using"}]},
                    {"type": "function_call", "call_id": "c1", "name": "find", "arguments": '{"q": "x"}'},
                ]
            },
        },
    ]
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert reply == Message.agent(
        "using", tool_calls=(ToolCall(id="c1", name="find", arguments='{"q": "x"}'),)
    )


async def test_responses_stream_without_a_completed_response_is_an_error(coco_home, monkeypatch):
    events = [{"type": "response.output_text.delta", "delta": "partial"}]
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append)

    assert "completed" in str(exc.value)
    assert body_texts(fragments) == ["partial"]
    assert captured["streams"][-1].closed


@pytest.mark.parametrize(
    "event",
    [
        {"type": "error", "code": "server_error", "message": "boom"},
        {"type": "response.failed", "response": {"error": {"message": "boom"}}},
    ],
)
async def test_responses_stream_failure_events_are_provider_errors(event, coco_home, monkeypatch):
    _, model, captured = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=[event])

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert "openai-responses" in str(exc.value)
    assert "boom" in str(exc.value)
    assert captured["streams"][-1].closed


async def test_anthropic_stream_forwards_text_and_assembles_the_reply(coco_home, monkeypatch):
    events = [
        {"type": "message_start", "message": {"id": "m1", "role": "assistant", "content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hey"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " there"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["Hey", " there"]
    assert reply == Message.agent("Hey there")
    assert captured["calls"][-1]["stream"] is True
    assert captured["streams"][-1].closed


async def test_anthropic_stream_forwards_thinking_but_keeps_it_out_of_the_reply(coco_home, monkeypatch):
    """A thinking block opens no content slot: its deltas reach the sink as
    REASONING (display only) and never enter the authoritative Message."""
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hmm"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "answer"}},
        {"type": "message_stop"},
    ]
    _, model, _ = await set_up(AnthropicModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert [(fragment.kind, fragment.text) for fragment in fragments] == [
        (DeltaKind.REASONING, "hmm"),
        (DeltaKind.TEXT, "answer"),
    ]
    assert reply == Message.agent("answer")


async def test_anthropic_stream_reasoning_only_is_an_empty_reply(coco_home, monkeypatch):
    """A thinking-only stream with ``end_turn`` is an empty reply, not a
    shape error: thinking never enters the body, and the loop retries."""
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hmm"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert reasoning_texts(fragments) == ["hmm"]
    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "stop"
    assert captured["streams"][-1].closed


async def test_anthropic_stream_redacted_thinking_only_is_an_empty_reply(coco_home, monkeypatch):
    """A redacted_thinking block opens no content slot either: the reply is
    empty with the stop reason preserved."""
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "redacted_thinking", "data": "abc"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert reply.text == ""
    assert reply.tool_calls == ()
    assert reply.finish_reason == "stop"
    assert captured["streams"][-1].closed


async def test_anthropic_stream_accumulates_a_text_delta_without_a_start(coco_home, monkeypatch):
    events = [
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "abc"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "def"}},
    ]
    _, model, _ = await set_up(AnthropicModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["abc", "def"]
    assert reply == Message.agent("abcdef")


async def test_anthropic_stream_merges_a_late_text_block_start(coco_home, monkeypatch):
    """A start that arrives after its deltas adds to the slot instead of
    replacing it, so the earlier text survives in the reply."""
    events = [
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "abc"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "def"}},
    ]
    _, model, _ = await set_up(AnthropicModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["abc", "def"]
    assert reply == Message.agent("abcdef")


async def test_anthropic_stream_assembles_fragmented_tool_input(coco_home, monkeypatch):
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "look"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "t1", "name": "find", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"q":'},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": ' "x"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)
    fragments: list[Delta] = []

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=fragments.append
    )

    assert body_texts(fragments) == ["look"], "tool input is not body text"
    assert reply == Message.agent(
        "look", tool_calls=(ToolCall(id="t1", name="find", arguments='{"q": "x"}'),)
    )
    assert captured["streams"][-1].closed


async def test_anthropic_stream_gives_a_no_argument_tool_an_empty_input(coco_home, monkeypatch):
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "ping", "input": {}},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_stop"},
    ]
    _, model, _ = await set_up(AnthropicModel, monkeypatch, stream_items=events)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert reply == Message.agent("", tool_calls=(ToolCall(id="t1", name="ping", arguments="{}"),))


async def test_anthropic_stream_rejects_malformed_tool_json(coco_home, monkeypatch):
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "find", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "not json"},
        },
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert "find" in str(exc.value)
    assert captured["streams"][-1].closed


async def test_anthropic_stream_max_tokens_mid_tool_json_is_a_length_reply(coco_home, monkeypatch):
    """A tool_use cut by ``max_tokens`` is a truncated reply, not a malformed
    JSON error: the partial call is dropped so the loop's length guard can
    recover."""
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "find", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"q": "partial'},
        },
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert reply.finish_reason == "length"
    assert reply.tool_calls == ()
    assert reply.text == ""
    assert captured["streams"][-1].closed


async def test_anthropic_stream_end_turn_with_malformed_tool_json_is_an_error(coco_home, monkeypatch):
    """A completed turn whose tool_use JSON does not parse is still a provider
    error; only a ``max_tokens`` stop is a truncated reply."""
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "find", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"q": "partial'},
        },
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]
    _, model, captured = await set_up(AnthropicModel, monkeypatch, stream_items=events)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    assert "find" in str(exc.value)
    assert "malformed JSON" in str(exc.value)
    assert captured["streams"][-1].closed


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_without_a_sink_the_request_is_not_streamed(plugin_cls, coco_home, monkeypatch):
    """``on_delta`` is the opt-in: without it the buffered call path is the
    original one, with no ``stream`` key on the request."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert reply == Message.agent("ok")
    assert "stream" not in captured["calls"][-1]
    assert captured["streams"] == []


async def test_a_sink_exception_propagates_unwrapped_and_closes_the_stream(coco_home, monkeypatch):
    chunks = [
        {"choices": [{"delta": {"content": "a"}}]},
        {"choices": [{"delta": {"content": "b"}}]},
    ]
    _, model, captured = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)

    def sink(delta: Delta) -> None:
        raise RuntimeError("sink failed")

    with pytest.raises(RuntimeError, match="sink failed"):
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=sink)

    assert captured["streams"][-1].closed


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_a_stream_iteration_failure_is_a_provider_error(plugin_cls, coco_home, monkeypatch):
    _, model, captured = await set_up(plugin_cls, monkeypatch, stream_items=[RuntimeError("boom")])

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink)

    label = plugin_cls.provides[0][1]
    assert str(exc.value) == f"{label}: boom"
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert captured["streams"][-1].closed


class Closable:
    """A fake cached client: closing records the name unless ``fail`` raises."""

    def __init__(self, name: str, closed: list[str], *, fail: bool = False) -> None:
        self.name = name
        self.closed = closed
        self.fail = fail

    async def close(self) -> None:
        if self.fail:
            raise RuntimeError("close failed")
        self.closed.append(self.name)


async def test_shutdown_closes_cached_clients_and_tolerates_failures(coco_home, monkeypatch):
    """Closing is best-effort: a client that closes, one whose close raises and
    one without close all leave the cache empty and report nothing."""
    _, model, _ = await set_up(OpenAIModel, monkeypatch)
    closed: list[str] = []

    adapter = cast(Any, model)
    adapter._clients = {
        ("a",): Closable("a", closed),
        ("b",): Closable("b", closed, fail=True),
        ("c",): SimpleNamespace(),
    }

    await adapter._close_clients()

    assert closed == ["a"]
    assert adapter._clients == {}


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_disposal_closes_the_cached_clients(plugin_cls, coco_home, monkeypatch):
    """Setup registers the close callback: disposing the plugin closes what the
    adapter cached."""
    ctx, model, _ = await set_up(plugin_cls, monkeypatch)
    closed: list[str] = []

    adapter = cast(Any, model)
    adapter._clients = {("a",): Closable("closed", closed)}

    assert await ctx.dispose("provider") == []
    assert closed == ["closed"]
    assert adapter._clients == {}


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
        "sessions",
        "compaction",
        "clock",
        "context",
        "auto-review",
        "agent-echo",
        "agent-commands",
        "trace",
    ]
    assert plan.selected == {
        Model: "echo",
        Loop: "simple",
        Toolset: "simple",
        Sessions: "sessions",
        ReviewGuard: "auto-review",
        BackgroundTasks: "builtin",
    }


def test_the_provider_profiles_pair_the_loop_with_their_model(coco_home):
    """A single provider per capability is still auto-selected, so a profile
    that pairs one model with one loop needs no `select` entry."""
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
        assert plan.selected == {
            Model: key,
            Loop: "simple",
            Toolset: "simple",
            BackgroundTasks: "builtin",
        }


# --- prompt caching -----------------------------------------------------------------


async def test_anthropic_marks_stable_boundaries_when_caching_is_enabled(
    coco_home, monkeypatch
):
    """The system prompt, last tool definition and trailing conversation block
    each carry an ephemeral cache breakpoint; earlier tool definitions stay
    unmarked."""
    _, model, captured = await set_up(AnthropicModel, monkeypatch)
    session = [
        Message.human("find it"),
        Message.agent("", tool_calls=(ToolCall(id="c1", name="find", arguments="{}"),)),
        Message.tool("c1", "found"),
    ]
    await model.complete(
        session,
        spec=ModelSpec(
            id="claude",
            system="be brief",
            cache=CachePolicy(enabled=True, ttl="1h"),
        ),
        tools=[StubTool(name="find"), StubTool(name="peek")],
    )

    call = captured["calls"][-1]
    marker = {"type": "ephemeral", "ttl": "1h"}
    assert call["system"] == [{"type": "text", "text": "be brief", "cache_control": marker}]
    assert "cache_control" not in call["tools"][0]
    assert call["tools"][1]["cache_control"] == marker
    assert call["messages"][-1]["content"][-1]["cache_control"] == marker
    assert "cache_control" not in call["messages"][0]


async def test_anthropic_disabled_cache_leaves_the_request_body_unchanged(
    coco_home, monkeypatch
):
    _, model, captured = await set_up(AnthropicModel, monkeypatch)
    spec = ModelSpec(id="claude", system="be brief", cache=CachePolicy(enabled=False))

    await model.complete(
        [Message.human("hi")],
        spec=spec,
        tools=[StubTool()],
    )

    call = captured["calls"][-1]
    assert call["system"] == "be brief"
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["tools"] == [{"name": "find", "description": "Find it", "input_schema": {}}]


async def test_anthropic_nonstreaming_reply_keeps_cache_usage(coco_home, monkeypatch):
    response = {
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_creation_input_tokens": 20,
            "cache_read_input_tokens": 100,
        },
    }
    _, model, _ = await set_up(AnthropicModel, monkeypatch, response)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="claude"))

    assert reply.usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 20,
        "cache_read_input_tokens": 100,
    }


async def test_anthropic_streaming_reply_keeps_cache_usage(coco_home, monkeypatch):
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "m1",
                "role": "assistant",
                "content": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "cache_creation_input_tokens": 20,
                    "cache_read_input_tokens": 100,
                },
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}},
    ]
    _, model, _ = await set_up(AnthropicModel, monkeypatch, stream_items=events)

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="claude"), on_delta=_sink
    )

    assert reply.usage == {
        "input_tokens": 10,
        "output_tokens": 7,
        "cache_creation_input_tokens": 20,
        "cache_read_input_tokens": 100,
    }


async def test_openai_chat_parses_cached_tokens_nonstreaming(coco_home, monkeypatch):
    response = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }
    _, model, _ = await set_up(OpenAIModel, monkeypatch, response)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert reply.usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "cache_read_input_tokens": 80,
    }


async def test_openai_chat_parses_cached_tokens_streaming(coco_home, monkeypatch):
    chunks = [
        {"choices": [{"delta": {"content": "ok"}}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 80},
            },
        },
    ]
    _, model, _ = await set_up(OpenAIModel, monkeypatch, stream_items=chunks)

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink
    )

    assert reply.usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "cache_read_input_tokens": 80,
    }


async def test_openai_responses_parses_cached_tokens_nonstreaming(coco_home, monkeypatch):
    response = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
        ],
        "status": "completed",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 5,
            "input_tokens_details": {"cached_tokens": 80},
        },
    }
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch, response)

    reply = await model.complete([Message.human("hi")], spec=ModelSpec(id="m"))

    assert reply.usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "cache_read_input_tokens": 80,
    }


async def test_openai_responses_parses_cached_tokens_streaming(coco_home, monkeypatch):
    events = [
        {"type": "response.output_text.delta", "delta": "ok"},
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 5,
                    "input_tokens_details": {"cached_tokens": 80},
                },
            },
        },
    ]
    _, model, _ = await set_up(OpenAIResponsesModel, monkeypatch, stream_items=events)

    reply = await model.complete(
        [Message.human("hi")], spec=ModelSpec(id="m"), on_delta=_sink
    )

    assert reply.usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "cache_read_input_tokens": 80,
    }


def test_the_shared_usage_helper_reads_both_openai_key_families():
    """Chat Completions and Responses usage share one parser: each key family
    normalizes to the same ``input_tokens`` / ``output_tokens`` keys."""
    assert _usage_from(
        {"prompt_tokens": 100, "completion_tokens": 5},
        "prompt_tokens",
        "completion_tokens",
        "prompt_tokens_details",
        "input_tokens_details",
    ) == {"input_tokens": 100, "output_tokens": 5}
    assert _usage_from(
        {"input_tokens": 100, "output_tokens": 5},
        "input_tokens",
        "output_tokens",
        "input_tokens_details",
        "prompt_tokens_details",
    ) == {"input_tokens": 100, "output_tokens": 5}


def test_the_shared_usage_helper_reads_each_detail_table():
    """A cached-token count is read from either detail table, the first one
    present winning, and an unreadable one is skipped."""
    for detail_key in ("prompt_tokens_details", "input_tokens_details"):
        raw = {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            detail_key: {"cached_tokens": 80},
        }
        assert _usage_from(
            raw,
            "prompt_tokens",
            "completion_tokens",
            "prompt_tokens_details",
            "input_tokens_details",
        ) == {"input_tokens": 100, "output_tokens": 5, "cache_read_input_tokens": 80}
    assert _usage_from(
        {
            "input_tokens": 100,
            "output_tokens": 5,
            "input_tokens_details": {"cached_tokens": "bad"},
            "prompt_tokens_details": {"cached_tokens": 80},
        },
        "input_tokens",
        "output_tokens",
        "input_tokens_details",
        "prompt_tokens_details",
    ) == {"input_tokens": 100, "output_tokens": 5, "cache_read_input_tokens": 80}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "not-a-mapping",
        [],
        {},
        {"prompt_tokens": 100},
        {"prompt_tokens": "bad", "completion_tokens": 5},
        {"prompt_tokens": 100, "completion_tokens": None},
        {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": "bad"},
        {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": "bad"}},
    ],
)
def test_the_shared_usage_helper_answers_none_on_malformed_input(raw: Any):
    """Absent or malformed usage never fails a reply: the helper answers
    ``None`` (and detail tables that are not mappings are ignored)."""
    expected = (
        {"input_tokens": 100, "output_tokens": 5}
        if isinstance(raw, dict)
        and raw.get("prompt_tokens") == 100
        and raw.get("completion_tokens") == 5
        else None
    )
    assert (
        _usage_from(
            raw,
            "prompt_tokens",
            "completion_tokens",
            "prompt_tokens_details",
            "input_tokens_details",
        )
        == expected
    )


@pytest.mark.parametrize("plugin_cls", (OpenAIModel, OpenAIResponsesModel))
async def test_openai_adapters_forward_prompt_cache_key_and_retention(
    plugin_cls, coco_home, monkeypatch
):
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(
        id="m", cache=CachePolicy(enabled=True, key="session-1", retention="24h")
    )

    await model.complete([Message.human("hi")], spec=spec)

    call = captured["calls"][-1]
    assert call["prompt_cache_key"] == "session-1"
    assert call["prompt_cache_retention"] == "24h"


@pytest.mark.parametrize("plugin_cls", (OpenAIModel, OpenAIResponsesModel))
async def test_openai_disabled_cache_leaves_the_request_body_unchanged(
    plugin_cls, coco_home, monkeypatch
):
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(
        id="m",
        cache=CachePolicy(enabled=False, key="session-1", retention="24h"),
    )

    await model.complete([Message.human("hi")], spec=spec)

    call = captured["calls"][-1]
    assert "prompt_cache_key" not in call
    assert "prompt_cache_retention" not in call


@pytest.mark.parametrize(
    "key", ["cache_control", "prompt_cache_key", "prompt_cache_retention"]
)
async def test_reserved_cache_params_are_refused_by_name(
    key, coco_home, monkeypatch
):
    for plugin_cls in (AnthropicModel, OpenAIModel, OpenAIResponsesModel):
        _, model, captured = await set_up(plugin_cls, monkeypatch)
        spec = ModelSpec(id="m", params={key: "x"})

        with pytest.raises(ProviderError) as exc:
            await model.complete([Message.human("hi")], spec=spec)

        assert key in str(exc.value)
        assert captured["calls"] == []


# --- failure tiers --------------------------------------------------------------


def failure(mode: str, **kwargs: Any) -> FailureTier:
    """One configured fault tier for a test spec."""
    return FailureTier(mode=FailureMode(mode), **kwargs)


async def outcomes(model: Model, spec: ModelSpec, count: int) -> list[str]:
    """Drive ``count`` calls against ``model``; each answer is ``"ok"`` for a
    normal reply (the scripted wire reply says ``"ok"``) or the injected
    ``ProviderError``'s ``reason:status``."""
    seen: list[str] = []
    for _ in range(count):
        try:
            reply = await model.complete([Message.human("hi")], spec=spec)
        except ProviderError as exc:
            seen.append(f"{exc.reason}:{exc.status}")
        else:
            seen.append("ok" if reply.text == "ok" else reply.text)
    return seen


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
@pytest.mark.parametrize("streaming", (False, True), ids=("plain", "stream"))
async def test_a_configured_rate_limit_tier_fails_before_the_wire(
    plugin_cls, streaming, coco_home, monkeypatch
):
    """A rate-limit tier configured on the spec injects on the first call,
    with the normalized reason and the default 429 status; the SDK client is
    never called and, without streaming, never even built."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(id="m", failure_tiers=(failure("rate_limit"),))

    with pytest.raises(ProviderError) as exc:
        await model.complete(
            [Message.human("hi")],
            spec=spec,
            on_delta=_sink if streaming else None,
        )

    assert exc.value.reason == RATE_LIMITED
    assert exc.value.status == 429
    assert str(exc.value).startswith(f"{plugin_cls.provides[0][1]}: injected rate_limit")
    assert captured["calls"] == []
    assert captured["clients"] == []


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_a_configured_server_error_tier_fails_with_500(
    plugin_cls, coco_home, monkeypatch
):
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(id="m", failure_tiers=(failure("server_error"),))

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], spec=spec)

    assert exc.value.reason == SERVER
    assert exc.value.status == 500
    assert captured["calls"] == []


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_a_tier_status_override_replaces_the_mode_default(
    plugin_cls, coco_home, monkeypatch
):
    """``status`` overrides the HTTP status the HTTP modes inject; the reason
    still comes from the mode."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    specs = [
        (failure("rate_limit", status=418), RATE_LIMITED, 418),
        (failure("server_error", status=503), SERVER, 503),
    ]
    for index, (tier, reason, status) in enumerate(specs):
        with pytest.raises(ProviderError) as exc:
            await model.complete(
                [Message.human("hi")],
                spec=ModelSpec(id=f"m{index}", failure_tiers=(tier,)),
            )
        assert (exc.value.reason, exc.value.status) == (reason, status)
    assert captured["calls"] == []


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
@pytest.mark.parametrize("streaming", (False, True), ids=("plain", "stream"))
async def test_a_configured_timeout_tier_waits_seconds_then_raises(
    plugin_cls, streaming, coco_home, monkeypatch
):
    """The timeout tier waits its configured seconds, then raises a timeout
    ProviderError without reaching the wire."""
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("coco.api.provider.anyio.sleep", record)
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(id="m", failure_tiers=(failure("timeout", seconds=1.5),))

    with pytest.raises(ProviderError) as exc:
        await model.complete(
            [Message.human("hi")],
            spec=spec,
            on_delta=_sink if streaming else None,
        )

    assert exc.value.reason == "timeout"
    assert exc.value.status is None
    assert delays == [1.5]
    assert captured["calls"] == []


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
@pytest.mark.parametrize("streaming", (False, True), ids=("plain", "stream"))
async def test_a_configured_empty_reply_tier_returns_an_empty_reply_without_the_wire(
    plugin_cls, streaming, coco_home, monkeypatch
):
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    spec = ModelSpec(id="m", failure_tiers=(failure("empty_reply"),))

    reply = await model.complete(
        [Message.human("hi")],
        spec=spec,
        on_delta=_sink if streaming else None,
    )

    assert reply == Message.agent("")
    assert captured["calls"] == []


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_a_configured_truncated_stream_tier_returns_a_partial_reply_without_the_wire(
    plugin_cls, coco_home, monkeypatch
):
    """The truncated-stream tier answers with a partial body marked
    ``finish_reason="length"`` -- and streams that partial body to the sink
    when the caller asked for streaming -- without any SDK call."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    plain = await model.complete(
        [Message.human("hi")],
        spec=ModelSpec(id="plain", failure_tiers=(failure("truncated_stream"),)),
    )
    assert plain.text == TRUNCATED_REPLY_TEXT
    assert plain.finish_reason == "length"

    fragments: list[Delta] = []
    streamed = await model.complete(
        [Message.human("hi")],
        spec=ModelSpec(id="streamed", failure_tiers=(failure("truncated_stream"),)),
        on_delta=fragments.append,
    )
    assert body_texts(fragments) == [TRUNCATED_REPLY_TEXT]
    assert streamed == plain
    assert captured["calls"] == []


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_a_failure_tier_arms_after_every_and_count(
    plugin_cls, coco_home, monkeypatch
):
    """The tier's counters: ``after`` calls pass first, then every ``every``-th
    call fails until ``count`` failures have been injected, after which the
    model behaves normally again; ``count=0`` never disarms."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    cases = [
        # after=2 lets two calls through, then fails every 1st call once.
        (failure("rate_limit", after=2, every=1, count=1),
         ["ok", "ok", "rate_limited:429", "ok"]),
        # after arms at call 1; the second failure lands two calls later.
        (failure("server_error", after=1, every=2, count=2),
         ["ok", "server:500", "ok", "server:500", "ok"]),
        # count=0 keeps failing every N-th call forever.
        (failure("rate_limit", after=0, every=2, count=0),
         ["rate_limited:429", "ok", "rate_limited:429", "ok", "rate_limited:429"]),
        # count=2 with every=1 fires twice then disarms.
        (failure("server_error", after=0, every=1, count=2),
         ["server:500", "server:500", "ok", "ok"]),
    ]
    for index, (tier, expected) in enumerate(cases):
        # A distinct model id per case keeps the counters independent.
        spec = ModelSpec(id=f"m{index}", failure_tiers=(tier,))
        assert await outcomes(model, spec, len(expected)) == expected
    assert len(captured["calls"]) == sum(
        expected.count("ok") for _, expected in cases
    )


@pytest.mark.parametrize("plugin_cls", tuple(_ADAPTERS))
async def test_failure_tiers_count_per_model_and_endpoint(
    plugin_cls, coco_home, monkeypatch
):
    """Two models (or the same model on two endpoints) carry independent
    counters and their own tiers."""
    _, model, captured = await set_up(plugin_cls, monkeypatch)
    tier = (failure("rate_limit", after=1, count=1),)
    first = ModelSpec(id="a", url="https://a/v1", failure_tiers=tier)
    second = ModelSpec(id="a", url="https://b/v1", failure_tiers=tier)

    assert await model.complete([Message.human("hi")], spec=first) == Message.agent("ok")
    assert await model.complete([Message.human("hi")], spec=second) == Message.agent("ok")
    for spec in (first, second):
        with pytest.raises(ProviderError) as exc:
            await model.complete([Message.human("hi")], spec=spec)
        assert exc.value.reason == RATE_LIMITED
    assert len(captured["calls"]) == 2


async def test_a_catalogue_failure_tier_injects_through_a_real_adapter(
    coco_home, monkeypatch
):
    """The configuration path the issue reports: a model configured with
    ``failure_tiers`` resolves to a spec whose tier injects on the real
    adapter instead of reaching the wire."""
    from coco.agent.catalogue import resolve

    config = {
        "provider": {
            "p": {
                "type": "openai",
                "url": "http://127.0.0.1:9/v1",
                "model": {
                    "faulted": {
                        "id": "wire",
                        "failure_tiers": [
                            {"mode": "rate_limit", "after": 0, "every": 1, "count": 1}
                        ],
                    }
                },
            }
        }
    }
    choice = resolve(config, "p/faulted")
    assert choice.spec.failure_tiers == (
        FailureTier(mode=FailureMode.RATE_LIMIT, after=0, every=1, count=1),
    )
    _, model, captured = await set_up(OpenAIModel, monkeypatch)

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("go")], spec=choice.spec)

    assert exc.value.reason == RATE_LIMITED
    assert exc.value.status == 429
    assert captured["calls"] == []


async def test_a_tier_with_no_matching_calls_leaves_the_wire_path_untouched(
    coco_home, monkeypatch
):
    """A spec carrying tiers that never fire (``after`` not reached yet) calls
    the wire normally."""
    _, model, captured = await set_up(OpenAIModel, monkeypatch)
    spec = ModelSpec(id="m", failure_tiers=(failure("rate_limit", after=2, count=1),))

    assert await model.complete([Message.human("hi")], spec=spec) == Message.agent("ok")
    assert len(captured["calls"]) == 1
