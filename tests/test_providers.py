"""The provider packages: config pool parsing, wire mapping, offline calls.

No network here. ``_post`` is replaced with a capture, so the call-path tests
drive the whole provider -- config pool, payload, headers, response mapping --
and pin it without a socket.
"""

import json
from typing import Any

import pytest
from coco.agent.capabilities import Loop
from coco.agent.loop import AgentLoop
from coco.api.config import AppConfig
from coco.api.errors import PluginSetupError, ProviderError
from coco.api.models import Message
from coco.api.provider import Model
from coco.core.config import load
from coco.core.context import RealContext
from coco.core.discovery import Discovered
from coco.core.plan import Plan, plan_for
from coco.core.resolve import solve
from coco.provider_anthropic.provider import (
    AnthropicModel,
    _from_anthropic,
    _pool_from_config as _anthropic_pool,
    _to_anthropic_messages,
)
from coco.provider_openai.provider import (
    OpenAIModel,
    _from_openai,
    _payload as _openai_payload,
    _pool_from_config as _openai_pool,
    _to_openai_messages,
)
from coco.runtime.assembly import Assembler

pytestmark = pytest.mark.anyio


def openai_plan(section: dict[str, Any]) -> Plan:
    """The bundled pairing: the openai provider plus the agent loop."""
    found = {
        "openai": Discovered(key="openai", cls=OpenAIModel),
        "agent-loop": Discovered(key="agent-loop", cls=AgentLoop),
    }
    return solve(list(found), found, AppConfig(), "p")


def openai_ctx(section: dict[str, Any]) -> RealContext:
    return RealContext(plan=openai_plan(section), config=AppConfig(plugin_config={"openai": section}))


# --- the config pool ----------------------------------------------------------


def test_openai_pool_without_models_table_is_an_implicit_default():
    pool, default = _openai_pool({"model": "gpt-4o-mini", "base_url": "https://x/v1"})
    assert default == "default"
    assert pool["default"]["model"] == "gpt-4o-mini"
    assert pool["default"]["base_url"] == "https://x/v1"


def test_openai_pool_named_configs_with_explicit_default():
    section = {
        "default": "deep",
        "models": {
            "fast": {"model": "gpt-4o-mini"},
            "deep": {"model": "o3", "base_url": "https://gateway/v1"},
        },
    }
    pool, default = _openai_pool(section)
    assert default == "deep"
    assert pool["deep"]["model"] == "o3"


def test_openai_pool_errors_name_the_problem():
    with pytest.raises(ProviderError) as exc:
        _openai_pool({"models": {"fast": {"model": "m"}, "deep": {"model": "m"}}})
    assert "set default" in str(exc.value)
    assert "deep, fast" in str(exc.value)

    with pytest.raises(ProviderError) as exc:
        _openai_pool({"default": "nope", "models": {"fast": {"model": "m"}}})
    assert "nope" in str(exc.value)
    assert "fast" in str(exc.value)

    with pytest.raises(ProviderError) as exc:
        _openai_pool({"default": "fast", "models": {"fast": {"base_url": "https://x"}}})
    assert "fast" in str(exc.value)
    assert "no model" in str(exc.value)

    with pytest.raises(ProviderError) as exc:
        _openai_pool({})
    assert "no model configured" in str(exc.value)


def test_anthropic_pool_same_rules():
    pool, default = _anthropic_pool({"models": {"draft": {"model": "claude-haiku"}}})
    assert default == "draft"
    assert pool["draft"]["model"] == "claude-haiku"


# --- wire mapping ---------------------------------------------------------------


def test_openai_mapping_passes_roles_and_content_through():
    messages = [Message.human("hi"), Message.agent("hello")]
    assert _to_openai_messages(messages) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_openai_payload_carries_the_model_and_messages():
    body = json.loads(_openai_payload([Message.human("hi")], {"model": "gpt-4o-mini"}))
    assert body == {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}


def test_anthropic_mapping_rejects_tool_messages():
    messages = [Message.human("hi"), Message.agent("hello")]
    assert _to_anthropic_messages(messages) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    with pytest.raises(ProviderError) as exc:
        _to_anthropic_messages([Message.tool("call-1", "result")])
    assert "anthropic" in str(exc.value)


def test_anthropic_response_parsing_and_shape_check():
    good = {"content": [{"type": "text", "text": "hey"}]}
    assert _from_anthropic(good) == Message.agent("hey")

    with pytest.raises(ProviderError) as exc:
        _from_anthropic({"content": [{"type": "other"}]})
    assert "anthropic" in str(exc.value)


# --- the full call path, offline ------------------------------------------------


async def _set_up_openai(section, coco_home, monkeypatch):
    """The bundled openai profile over the given section, with ``_post``
    captured instead of hitting the network."""
    found = {
        "openai": Discovered(key="openai", cls=OpenAIModel),
        "agent-loop": Discovered(key="agent-loop", cls=AgentLoop),
    }
    plan = solve(list(found), found, AppConfig(), "p")
    ctx = RealContext(plan=plan, config=AppConfig(plugin_config={"openai": section}))
    (coco_home / "credentials.toml").write_text('openai_api_key = "sk-test"\n')

    captured: dict[str, Any] = {}

    def fake_post(self, request):
        captured["url"] = request.full_url
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data)
        return Message.agent("ok")

    monkeypatch.setattr(OpenAIModel, "_post", fake_post)
    await Assembler(ctx, plan).setup_all()
    return ctx.select(Model), captured


async def test_complete_uses_the_named_config_and_the_key(coco_home, monkeypatch):
    """The named config decides model and endpoint, the key lands in the
    header, the response becomes an assistant message -- and an unknown name
    is a loud error listing what exists."""
    section = {
        "default": "fast",
        "models": {
            "fast": {"model": "gpt-4o-mini"},
            "deep": {"model": "o3", "base_url": "https://gateway/v1"},
        },
    }
    model, captured = await _set_up_openai(section, coco_home, monkeypatch)

    reply = await model.complete([Message.human("hi")])
    assert reply == Message.agent("ok")
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["body"]["model"] == "gpt-4o-mini"
    assert captured["headers"]["authorization"] == "Bearer sk-test"

    await model.complete([Message.human("hi")], model="deep")
    assert captured["url"] == "https://gateway/v1/chat/completions"
    assert captured["body"]["model"] == "o3"

    with pytest.raises(ProviderError) as exc:
        await model.complete([Message.human("hi")], model="nope")
    assert "nope" in str(exc.value)
    assert "deep, fast" in str(exc.value)


async def test_a_missing_api_key_fails_the_assembly_loudly(coco_home):
    """No credentials is a setup-time failure naming the secret -- not a
    failure of the first turn, after the session has started."""
    found = {
        "openai": Discovered(key="openai", cls=OpenAIModel),
        "agent-loop": Discovered(key="agent-loop", cls=AgentLoop),
    }
    plan = solve(list(found), found, AppConfig(), "p")
    ctx = RealContext(plan=plan, config=AppConfig())

    with pytest.raises(PluginSetupError) as exc:
        await Assembler(ctx, plan).setup_all()

    assert isinstance(exc.value.__cause__, ProviderError)
    assert "openai_api_key" in str(exc.value.__cause__)


async def test_anthropic_payload_carries_max_tokens_and_key(coco_home, monkeypatch):
    """The anthropic shape: model and max_tokens in the body, the key in the
    x-api-key header."""
    section = {"models": {"deep": {"model": "claude-sonnet-4-5", "max_tokens": 512}}}
    plan = plan_for(load(), profile="anthropic")
    ctx = RealContext(plan=plan, config=AppConfig(plugin_config={"anthropic": section}))
    (coco_home / "credentials.toml").write_text('anthropic_api_key = "sk-ant-test"\n')

    captured: dict[str, Any] = {}

    def fake_post(self, request):
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data)
        return Message.agent("ok")

    monkeypatch.setattr(AnthropicModel, "_post", fake_post)
    await Assembler(ctx, plan).setup_all()

    reply = await ctx.select(Model).complete([Message.human("hi")])
    assert reply == Message.agent("ok")
    assert captured["body"]["max_tokens"] == 512
    assert captured["body"]["model"] == "claude-sonnet-4-5"
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"


# --- profiles -----------------------------------------------------------------


def test_the_agent_profile_still_selects_the_echo_model(coco_home):
    plan = plan_for(load(), profile="agent")
    assert [e.key for e in plan.order] == ["agent-echo", "agent-loop"]
    assert plan.selected == {Model: "echo", Loop: "simple"}


def test_the_provider_profiles_pair_the_loop_with_their_model(coco_home):
    for profile, key in (("openai", "openai"), ("anthropic", "anthropic")):
        plan = plan_for(load(), profile=profile)
        assert [e.key for e in plan.order] == [key, "agent-loop"]
        assert plan.selected == {Model: key, Loop: "simple"}


# --- encrypted credentials and per-entry keys ---------------------------------


async def test_an_encrypted_credential_decrypts_on_the_path(coco_home, monkeypatch):
    """An enc:v1 value in credentials.toml reaches the header decrypted."""
    from coco.core.crypto import encrypt, load_or_create_keyfile
    from coco.core.paths import keyfile

    key = load_or_create_keyfile(keyfile())
    enc = encrypt("sk-test", key)
    (coco_home / "credentials.toml").write_text(f'openai_api_key = "{enc}"\n')
    section = {"model": "gpt-4o-mini"}
    ctx = openai_ctx(section)

    captured: dict[str, Any] = {}

    def fake_post(self, request):
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        return Message.agent("ok")

    monkeypatch.setattr(OpenAIModel, "_post", fake_post)
    await Assembler(ctx, openai_plan(section)).setup_all()

    await ctx.select(Model).complete([Message.human("hi")])
    assert captured["headers"]["authorization"] == "Bearer sk-test"


async def test_an_entry_can_name_its_own_api_key(coco_home, monkeypatch):
    """One path, two accounts: each named config may point at its own secret,
    and the default entries keep the section default's key."""
    section = {
        "default": "fast",
        "models": {
            "fast": {"model": "m1"},
            "pro": {"model": "m2", "api_key_secret": "pro_key"},
        },
    }
    (coco_home / "credentials.toml").write_text(
        'openai_api_key = "sk-section"\npro_key = "sk-pro"\n'
    )
    ctx = openai_ctx(section)

    captured: dict[str, Any] = {}

    def fake_post(self, request):
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        return Message.agent("ok")

    monkeypatch.setattr(OpenAIModel, "_post", fake_post)
    await Assembler(ctx, openai_plan(section)).setup_all()
    model = ctx.select(Model)

    await model.complete([Message.human("hi")])
    assert captured["headers"]["authorization"] == "Bearer sk-section"

    await model.complete([Message.human("hi")], model="pro")
    assert captured["headers"]["authorization"] == "Bearer sk-pro"


async def test_an_entry_without_its_key_falls_back_to_the_section_key(coco_home, monkeypatch):
    section = {"models": {"only": {"model": "m"}}}
    (coco_home / "credentials.toml").write_text('openai_api_key = "sk-section"\n')
    ctx = openai_ctx(section)

    captured: dict[str, Any] = {}

    def fake_post(self, request):
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        return Message.agent("ok")

    monkeypatch.setattr(OpenAIModel, "_post", fake_post)
    await Assembler(ctx, openai_plan(section)).setup_all()

    await ctx.select(Model).complete([Message.human("hi")])
    assert captured["headers"]["authorization"] == "Bearer sk-section"


async def test_anthropic_base_url_can_be_overridden_per_entry(coco_home, monkeypatch):
    """A named config's base_url moves the endpoint; the path gains /messages."""
    section = {
        "default": "deep",
        "models": {"deep": {"model": "claude", "base_url": "https://gw.internal/v1"}},
    }
    (coco_home / "credentials.toml").write_text('anthropic_api_key = "sk-ant"\n')
    ctx = RealContext(
        plan=plan_for(load(), profile="anthropic"),
        config=AppConfig(plugin_config={"anthropic": section}),
    )

    captured: dict[str, Any] = {}

    def fake_post(self, request):
        captured["url"] = request.full_url
        return Message.agent("ok")

    monkeypatch.setattr(AnthropicModel, "_post", fake_post)
    await Assembler(ctx, plan_for(load(), profile="anthropic")).setup_all()

    await ctx.select(Model).complete([Message.human("hi")])
    assert captured["url"] == "https://gw.internal/v1/messages"
