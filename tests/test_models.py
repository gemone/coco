"""The wire models: provenance is deny-by-default and structs reject typos.

Nothing else in the suite pins these. Provenance is the field an audit or
authorization plugin is meant to consult, so the deny-by-default story and the
classmethods that stamp it are contracts, not implementation details.
"""

import msgspec
import pytest
from coco.api.models import Event, EventKind, Message, Provenance, Session, ToolCall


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
