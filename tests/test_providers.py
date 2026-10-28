"""The provider packages: wire mapping, registration, credential handling.

No network here. The HTTP call is a thin stdlib post; what the tests pin is
the mapping in both directions, the profiles the packages ship, and that a
missing key fails the assembly loudly instead of failing the first turn.
"""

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
    _to_anthropic_messages,
)
from coco.provider_openai.provider import (
    OpenAIModel,
    _from_openai,
    _to_openai_messages,
)
from coco.runtime.assembly import Assembler

pytestmark = pytest.mark.anyio


# --- wire mapping ------------------------------------------------------------


def test_openai_mapping_passes_roles_and_content_through():
    messages = [Message.human("hi"), Message.agent("hello")]
    assert _to_openai_messages(messages) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_openai_response_parsing_and_shape_check():
    good = {"choices": [{"message": {"role": "assistant", "content": "hey"}}]}
    assert _from_openai(good) == Message.agent("hey")

    with pytest.raises(ProviderError) as exc:
        _from_openai({"no": "choices"})
    assert "openai" in str(exc.value)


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


# --- profiles and registration -----------------------------------------------


@pytest.mark.parametrize("profile,provider_key", [("openai", "openai"), ("anthropic", "anthropic")])
def test_the_provider_profiles_pair_the_loop_with_their_model(coco_home, profile, provider_key):
    """Each provider package ships a profile pairing the agent loop with its
    own model; the single Model implementation is auto-selected."""
    plan = plan_for(load(), profile=profile)

    assert [e.key for e in plan.order] == [provider_key, "agent-loop"]
    assert plan.selected == {Model: provider_key, Loop: "simple"}


def test_both_providers_can_register_side_by_side(coco_home):
    """One capability, two named implementations: registration coexists, and
    the profile's `[select]` -- or an explicit name -- says who runs."""
    (coco_home / "config.toml").write_text('[select]\nModel = "anthropic"\n')
    found = {
        "openai": Discovered(key="openai", cls=OpenAIModel),
        "anthropic": Discovered(key="anthropic", cls=AnthropicModel),
        "agent-loop": Discovered(key="agent-loop", cls=AgentLoop),
    }

    plan = solve(list(found), found, load(), "p")

    assert plan.selected == {Model: "anthropic", Loop: "simple"}


# --- credentials --------------------------------------------------------------


def openai_agent_plan() -> Plan:
    found = {
        "openai": Discovered(key="openai", cls=OpenAIModel),
        "agent-loop": Discovered(key="agent-loop", cls=AgentLoop),
    }
    return solve(list(found), found, AppConfig(), "p")


async def test_a_missing_api_key_fails_the_assembly_loudly(coco_home):
    """No credentials is a setup-time failure naming the secret -- not a
    failure of the first turn, after the session has started."""
    ctx = RealContext(plan=openai_agent_plan(), config=AppConfig())

    with pytest.raises(PluginSetupError) as exc:
        await Assembler(ctx, openai_agent_plan()).setup_all()

    assert isinstance(exc.value.__cause__, ProviderError)
    assert "openai_api_key" in str(exc.value.__cause__)


async def test_setup_reads_the_key_from_the_credentials_file(coco_home):
    (coco_home / "credentials.toml").write_text('openai_api_key = "sk-test"\n')
    ctx = RealContext(plan=openai_agent_plan(), config=AppConfig())
    await Assembler(ctx, openai_agent_plan()).setup_all()

    model = ctx.select(Model)
    assert isinstance(model, OpenAIModel)
    assert ctx.try_select(Loop) is not None
