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
    estimate_message_tokens,
    estimate_prompt_tokens,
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


def test_the_token_estimate_is_calibrated_from_content_without_usage():
    """With no provider usage every message contributes its content at the
    calibrated ratio: text, tool-call names and arguments, image tokens, and
    the per-message framing overhead."""
    assert estimate_message_tokens(Message.human("")) == 4
    assert estimate_message_tokens(Message.human("abcd")) == 5
    assert estimate_message_tokens(Message.human("a" * 8)) == 6
    assert estimate_message_tokens(Message.agent(
        "", tool_calls=(ToolCall(id="c1", name="read", arguments="{}"),)
    )) == 4 + (6 + 3) // 4
    assert estimate_message_tokens(Message.human("x", images=(ImagePart(media_type="image/png", data="aGk="),))) == 4 + 1 + 1600
    assert estimate_prompt_tokens([Message.human("abcd"), Message.agent("efgh")]) == 5 + 5


def test_the_token_estimate_anchors_on_the_latest_reported_usage():
    """A message carrying usage anchors the prompt it was answered with
    (cache included), and the reply plus later messages add the calibrated
    estimate on top."""
    first = Message.human("an old message that is long " * 20)
    reply = msgspec.structs.replace(
        Message.agent("answer"),
        usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90},
    )
    later = Message.human("next question")
    estimate = estimate_prompt_tokens([first, reply, later])
    assert estimate == 100 + estimate_message_tokens(reply) + estimate_message_tokens(later)


def test_the_token_estimate_keeps_cache_tokens_in_the_anchor():
    """An additive cache shape counts the cached prompt in the anchor, so a
    cached provider conversation is not undercounted."""
    reply = msgspec.structs.replace(
        Message.agent("done"),
        usage={
            "input_tokens": 20,
            "output_tokens": 3,
            "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 200,
        },
    )
    assert estimate_prompt_tokens([Message.human("hi"), reply]) == 1220 + estimate_message_tokens(reply)


def test_the_content_only_estimate_ignores_recorded_usage():
    """``anchored=False`` sums the calibrated per-message estimate and ignores
    usage, for a list whose messages were re-ordered or folded after the calls
    that reported it."""
    reply = msgspec.structs.replace(
        Message.agent("done"),
        usage={"input_tokens": 5000, "output_tokens": 3},
    )
    messages = [Message.human("hi"), reply]
    assert estimate_prompt_tokens(messages, anchored=False) == (
        estimate_message_tokens(messages[0]) + estimate_message_tokens(messages[1])
    )


def test_anchor_from_excludes_earlier_messages_as_anchors():
    """Messages before ``anchor_from`` cannot anchor the estimate: after a
    fold they still carry the pre-fold prompt size, while a reply appended
    later anchors normally."""
    kept = msgspec.structs.replace(
        Message.agent("kept tail"),
        usage={"input_tokens": 5000, "output_tokens": 3},
    )
    kept_i = estimate_message_tokens(kept)
    question = Message.human("next question")
    question_i = estimate_message_tokens(question)

    # Everything is before the boundary: content only.
    messages = [Message.human("hi"), kept, question]
    assert estimate_prompt_tokens(messages, anchor_from=len(messages)) == (
        estimate_message_tokens(messages[0]) + kept_i + question_i
    )

    # A fresh reply past the boundary anchors, and the kept tail is only
    # content-estimated before it.
    fresh = msgspec.structs.replace(
        Message.agent("fresh"),
        usage={"input_tokens": 120, "output_tokens": 5},
    )
    later = [Message.human("hi"), kept, question, fresh, Message.human("again")]
    assert estimate_prompt_tokens(later, anchor_from=2) == (
        120
        + estimate_message_tokens(fresh)
        + estimate_message_tokens(later[-1])
    )


def test_apply_fold_moves_the_anchor_boundary_and_keeps_usage():
    """``Session.apply_fold`` replaces the ledger and excludes the folded
    messages from anchoring; usage stays on them as audit data, and messages
    appended after the fold anchor again."""
    kept = msgspec.structs.replace(
        Message.agent("kept"),
        usage={"input_tokens": 5000, "output_tokens": 3},
    )
    session = Session(id="s", messages=[Message.human("old"), kept])
    assert estimate_prompt_tokens(session.messages, anchor_from=session.usage_anchor_from) > 5000

    session.apply_fold([Message.human("summary"), kept])
    assert session.usage_anchor_from == 2
    assert session.messages[1].usage == {"input_tokens": 5000, "output_tokens": 3}
    assert estimate_prompt_tokens(
        session.messages, anchor_from=session.usage_anchor_from
    ) == sum(estimate_message_tokens(m) for m in session.messages)

    session.append(
        msgspec.structs.replace(
            Message.agent("fresh"), usage={"input_tokens": 40, "output_tokens": 2}
        )
    )
    assert estimate_prompt_tokens(
        session.messages, anchor_from=session.usage_anchor_from
    ) == 40 + estimate_message_tokens(session.messages[-1])
    assert session.fork().usage_anchor_from == 2
