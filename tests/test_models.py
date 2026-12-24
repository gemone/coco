"""The wire models: provenance is deny-by-default and structs reject typos.

Nothing else in the suite pins these. Provenance is the field an audit or
authorization plugin is meant to consult, so the deny-by-default story and the
classmethods that stamp it are contracts, not implementation details.
"""

import msgspec
import pytest
from coco.api.models import (
    Event,
    EventKind,
    ImagePart,
    Message,
    Provenance,
    Session,
    TextPart,
    ToolCall,
    usage_cache_creation_tokens,
    usage_cache_read_tokens,
    usage_prompt_tokens,
)


def test_message_classmethods_stamp_provenance():
    """The classmethods are where provenance is decided, and a tool reply's
    ``tool_call_id`` is the id of the call it answers, so it must round-trip."""
    human = Message.human("hi")
    agent = Message.agent("thinking")
    tool = Message.tool("call-9", "out")

    assert (human.role, human.provenance) == ("user", Provenance.HUMAN)
    assert (agent.role, agent.provenance) == ("assistant", Provenance.AGENT)
    assert (tool.role, tool.provenance, tool.tool_call_id) == ("tool", Provenance.TOOL, "call-9")


def test_a_directly_built_message_defaults_to_tool_provenance():
    """An unlabelled message degrades to TOOL: a missing label denies rather
    than grants, so a constructor call that forgot the provenance can never
    pass content off as human or agent."""
    assert Message(role="user", content="x").provenance is Provenance.TOOL


def test_structs_reject_unknown_fields():
    """A typo must be an error, on construction and on the wire: silently
    accepting an unknown field would let a misspelled key pass as "no opinion"."""
    with pytest.raises(TypeError):
        Message(role="user", contnet="typo")  # pyright: ignore[reportCallIssue] -- the typo is the test

    with pytest.raises(msgspec.ValidationError) as message_exc:
        msgspec.json.decode(b'{"role":"user","contnet":"x"}', type=Message)
    assert "contnet" in str(message_exc.value)

    with pytest.raises(msgspec.ValidationError) as call_exc:
        msgspec.json.decode(b'{"id":"i","name":"n","argz":"{}"}', type=ToolCall)
    assert "argz" in str(call_exc.value)

    with pytest.raises(TypeError):
        Session(id="s", mesages=[])  # pyright: ignore[reportCallIssue] -- the typo is the test


def test_tool_call_arguments_default_to_empty_json():
    """The arguments are the model's JSON text; with none produced, the default
    is the empty document, not a missing field."""
    assert ToolCall(id="i", name="n").arguments == "{}"


def test_event_is_frozen():
    """Events are immutable: delivery-order checks key on them surviving the
    trip through the bus unchanged."""
    event = Event(kind=EventKind.TURN_STARTED)

    with pytest.raises(AttributeError):
        event.seq = 1  # pyright: ignore[reportAttributeAccessIssue] -- the freeze is the test
    hash(event)


def test_message_encoding_omits_default_fields():
    """``omit_defaults`` keeps the wire form minimal: a field equal to its
    default is not sent, so an unlabelled user message encodes to its role."""
    assert msgspec.json.encode(Message(role="user")) == b'{"role":"user"}'


def test_message_human_without_images_keeps_the_bare_string_shape():
    """Text alone stays a string, so old transcripts and text-only consumers
    keep reading the same field."""
    message = Message.human("look")

    assert message.content == "look"
    assert (message.text, message.images) == ("look", ())


def test_message_human_with_images_builds_a_text_first_part_tuple():
    """Images upgrade the content to a part tuple, text first; the display
    name never reaches a provider."""
    image = ImagePart(media_type="image/png", data="aGk=", name="shot.png")

    message = Message.human("look", images=(image,))

    assert message.content == (TextPart(text="look"), image)
    assert message.text == "look"
    assert message.images == (image,)


def test_message_text_joins_text_parts_and_ignores_images():
    image = ImagePart(media_type="image/png", data="aGk=")
    message = Message(role="user", content=(TextPart(text="a"), image, TextPart(text="b")))

    assert message.text == "ab"
    assert message.images == (image,)


def test_a_part_tuple_round_trips_through_strict_false_conversion():
    """The builtins keep the tagged parts; ``strict=False`` restores the tuple
    from the array of dicts."""
    image = ImagePart(media_type="image/png", data="aGk=", name="shot.png")
    message = Message.human("look", images=(image,))

    restored = msgspec.convert(msgspec.to_builtins(message), Message, strict=False)

    assert restored == message
    assert restored.content == (TextPart(text="look"), image)


def test_usage_prompt_tokens_handles_both_cache_accounting_shapes():
    """Anthropic reports cache read/write beside input_tokens; OpenAI reports
    cached tokens inside input_tokens. The helper returns the full prompt size
    under either shape, and a payload without cache keys is unchanged."""
    assert usage_prompt_tokens({"input_tokens": 12, "output_tokens": 4}) == 12
    assert usage_prompt_tokens(None) == 0
    anthropic = {
        "input_tokens": 10,
        "output_tokens": 2,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20,
    }
    assert usage_prompt_tokens(anthropic) == 130
    assert usage_cache_read_tokens(anthropic) == 100
    assert usage_cache_creation_tokens(anthropic) == 20
    openai_chat = {
        "input_tokens": 100,
        "output_tokens": 2,
        "cache_read_input_tokens": 80,
    }
    assert usage_prompt_tokens(openai_chat) == 100
    assert usage_cache_read_tokens(openai_chat) == 80
    assert usage_cache_creation_tokens(openai_chat) == 0
    alias = {"input_tokens": 50, "output_tokens": 1, "cached_input_tokens": 30}
    assert usage_prompt_tokens(alias) == 50
    assert usage_cache_read_tokens(alias) == 30
