"""Contract data models.

Anything crossing a plugin boundary lives here, so plugins never import
``coco.core``. Every struct forbids unknown fields: msgspec accepts them by
default, which would let typos pass silently.

Types nothing produces yet are absent on purpose: ``Usage``, ``ToolResult`` and
``SourceRef`` all describe a feature that does not exist, and a contract field no
code fills in is a field plugins may start depending on for free.
"""

from collections.abc import Mapping, Sequence
from enum import IntEnum, StrEnum
from typing import Annotated, Any, Literal

import msgspec
from msgspec import Meta

NonEmptyStr = Annotated[str, Meta(min_length=1)]

#: Normalized ``Message.usage`` keys for prompt-cache accounting.
CACHE_READ_INPUT_TOKENS = "cache_read_input_tokens"
CACHE_CREATION_INPUT_TOKENS = "cache_creation_input_tokens"
#: Optional inclusive alias some providers report; treated as cache reads.
CACHED_INPUT_TOKENS = "cached_input_tokens"


def _cache_read_tokens(usage: Mapping[str, int]) -> int:
    """Cache-read tokens from either the normalized key or its alias."""
    if CACHE_READ_INPUT_TOKENS in usage:
        return int(usage[CACHE_READ_INPUT_TOKENS])
    if CACHED_INPUT_TOKENS in usage:
        return int(usage[CACHED_INPUT_TOKENS])
    return 0


def usage_cache_read_tokens(usage: Mapping[str, int] | None) -> int:
    """Input tokens a call served from prompt cache."""
    return _cache_read_tokens(usage) if usage else 0


def usage_cache_creation_tokens(usage: Mapping[str, int] | None) -> int:
    """Input tokens a call wrote to the prompt cache."""
    if not usage:
        return 0
    return int(usage.get(CACHE_CREATION_INPUT_TOKENS, 0))


def usage_prompt_tokens(usage: Mapping[str, int] | None) -> int:
    """The call's full prompt size, cache included.

    Two provider accounting shapes normalize onto ``Message.usage``:
    Anthropic reports cache writes and reads separately from ``input_tokens``
    (the additive shape, marked by the presence of
    ``cache_creation_input_tokens``), while OpenAI reports cached tokens as a
    subset of ``input_tokens`` and carries no cache-creation key. The additive
    shape returns ``input_tokens + cache_read + cache_creation``; the subset
    shape returns ``input_tokens`` unchanged. A cache-read count larger than
    ``input_tokens`` is necessarily additive even when the producer omitted a
    zero cache-creation key.
    """
    if not usage:
        return 0
    input_tokens = int(usage.get("input_tokens", 0))
    cache_read = _cache_read_tokens(usage)
    cache_creation = int(usage.get(CACHE_CREATION_INPUT_TOKENS, 0))
    if CACHE_CREATION_INPUT_TOKENS in usage or cache_read > input_tokens:
        return input_tokens + cache_read + cache_creation
    return input_tokens


#: Calibrated fallback for prompt-token estimation: nominal characters per
#: token when no provider usage anchors the conversation, and the nominal
#: token cost assumed for one inline image (real image tokenization is the
#: provider's; this is an equivalent, never a measurement).
CHARS_PER_TOKEN = 4
IMAGE_TOKENS = 1600
#: Per-message framing overhead in the fallback estimate.
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_message_tokens(message: Message) -> int:
    """Calibrated token estimate for one message, without provider usage."""
    text = message.text
    tool_chars = sum(len(call.name) + len(call.arguments) for call in message.tool_calls)
    body = len(text) + tool_chars
    chars = body + IMAGE_TOKENS * CHARS_PER_TOKEN * len(message.images)
    tokens = (chars + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN
    return tokens + MESSAGE_OVERHEAD_TOKENS


def estimate_prompt_tokens(
    messages: Sequence[Message], *, anchored: bool = True, anchor_from: int = 0
) -> int:
    """Estimated prompt tokens for a conversation.

    Anchors on the most recent provider-reported prompt size: the last message
    at or after ``anchor_from`` carrying ``usage`` with a positive
    :func:`usage_prompt_tokens` gives the full prompt the call that answered
    it received (system prompt, tools and cache included). That call's prompt
    covered the messages before the reply; the reply itself and every later
    message add the calibrated per-message estimate. Without any reported
    usage the whole list is estimated from content. This is the one estimate
    the context reminder and the automatic fold trigger share.

    A message's usage describes the prompt of the call that produced it, so
    it stops being a valid anchor once the conversation before that reply
    changed -- a kept tail reply after a fold still carries the pre-fold
    prompt size. ``anchor_from`` excludes the indices before it as anchors:
    :attr:`Session.usage_anchor_from` names the first message appended after
    the last fold, and callers estimating a session pass it. A raw list
    starts at 0.

    ``anchored=False`` estimates from content alone; checking a folded list
    against a budget passes it so that a stale anchor is never counted.
    """
    if anchored:
        for index in range(len(messages) - 1, max(anchor_from, 0) - 1, -1):
            anchor_tokens = usage_prompt_tokens(messages[index].usage)
            if anchor_tokens > 0:
                tail = sum(estimate_message_tokens(message) for message in messages[index:])
                return anchor_tokens + tail
    return sum(estimate_message_tokens(message) for message in messages)


class Provenance(StrEnum):
    """Where content came from.

    An unlabelled message degrades to TOOL, so a missing label denies rather
    than grants. Nothing in the core reads this yet; it is the field an audit or
    authorization plugin is meant to consult.
    """

    HUMAN = "human"
    AGENT = "agent"
    TOOL = "tool"


#: The wire role of a message. ``provenance`` is the coarse-grained companion:
#: one role may come from several sources.
Role = Literal["user", "assistant", "tool"]


class TextPart(msgspec.Struct, tag="text", frozen=True, forbid_unknown_fields=True):
    """One text fragment of a message's content."""

    text: str = ""


class ImagePart(msgspec.Struct, tag="image", frozen=True, forbid_unknown_fields=True):
    """One inline image: base64-encoded bytes and the media type they carry.

    ``data`` is the raw base64 payload without a ``data:`` prefix; the wire
    adapters add whatever envelope their API wants. ``name`` is display-only:
    it names the image to a human, never to a model.
    """

    media_type: str = ""
    data: str = ""
    name: str = ""


#: A message's content is either bare text or a sequence of text/image parts.
#: Text-only producers keep the ``str`` shape, so old transcripts stay valid.
ContentPart = TextPart | ImagePart


class ToolCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """A model's request to run a tool.

    ``arguments`` is the JSON text the model produced, not a parsed mapping: a
    tool decides how to decode it. ``id`` is what the resulting ``Message.tool``
    carries back as ``tool_call_id``.
    """

    id: NonEmptyStr
    name: NonEmptyStr
    arguments: str = "{}"


class Message(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """One message.

    Build via the classmethods: the field default is ``Provenance.TOOL`` (the
    deny-by-default value for an unlabelled message), so constructing a user
    message directly would mislabel it.

    ``content`` is bare text for every text-only producer -- which is most of
    them -- and a tuple of :class:`TextPart` / :class:`ImagePart` when a turn
    carries images. Read :attr:`text` for the text alone; providers read the
    parts and map them to their wire shape.
    """

    role: Role
    provenance: Provenance = Provenance.TOOL
    content: str | tuple[ContentPart, ...] = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    #: Epoch seconds when the message entered the conversation; None when the
    #: caller has no clock on it (the field rides along but providers never
    #: send it, and persistence carries it when set).
    timestamp: float | None = None
    #: The model's thinking streamed beside the reply, whole; None when the
    #: call streamed none (the field rides along but providers never send it:
    #: the loop stamps it from the coalescing sink, and persistence carries it
    #: when set).
    reasoning: str | None = None
    #: The provider's stop reason for the call, normalized to the openai-style
    #: tokens -- "stop", "length", "tool_calls", plus provider-specific ones
    #: passed through as reported. None when the provider did not report one.
    #: Audit-only: nothing in the core reads it, but the transcript can answer
    #: why a call ended (the loop reads it for its truncated-reply guard).
    finish_reason: str | None = None
    #: The call's token accounting, normalized to ``input_tokens`` and
    #: ``output_tokens`` plus optional prompt-cache keys;
    #: None when the provider reported no usage. ``cache_read_input_tokens``
    #: and ``cache_creation_input_tokens`` carry tokens served from and written
    #: to the prompt cache. Anthropic reports them separately from
    #: ``input_tokens`` (additive), while OpenAI reports cached tokens as a
    #: subset of ``input_tokens`` and omits cache creation; use
    #: :func:`usage_prompt_tokens` for the full prompt size under either
    #: shape. Payloads without cache keys keep the two-key shape unchanged.
    #: Audit-only: the ledger keeps the accounting the provider named for the
    #: call.
    usage: dict[str, int] | None = None

    @property
    def text(self) -> str:
        """The message's text: the bare content, or its text parts joined."""
        if isinstance(self.content, str):
            return self.content
        return "".join(part.text for part in self.content if isinstance(part, TextPart))

    @property
    def images(self) -> tuple[ImagePart, ...]:
        """The message's image parts, in content order; empty for plain text."""
        if isinstance(self.content, str):
            return ()
        return tuple(part for part in self.content if isinstance(part, ImagePart))

    @classmethod
    def human(cls, content: str = "", images: Sequence[ImagePart] = ()) -> Message:
        """A human turn. Text alone keeps the bare-string shape; images make
        the content a part tuple, text part first."""
        if not images:
            return cls(role="user", content=content, provenance=Provenance.HUMAN)
        parts: list[ContentPart] = [TextPart(text=content)] if content else []
        parts.extend(images)
        return cls(role="user", content=tuple(parts), provenance=Provenance.HUMAN)

    @classmethod
    def agent(cls, content: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> Message:
        return cls(role="assistant", content=content, tool_calls=tuple(tool_calls),
                   provenance=Provenance.AGENT)

    @classmethod
    def context(cls, content: str) -> Message:
        """A framework-contributed context message: user role, agent
        provenance.

        A plugin registering history through ``HistorySpec.history_messages``
        uses this rather than :meth:`human`: the model reads it as
        conversation input, while the transcript records that an agent
        authored it, not the operator whose words it stands beside.
        """
        return cls(role="user", content=content, provenance=Provenance.AGENT)

    @classmethod
    def tool(cls, tool_call_id: str, content: str) -> Message:
        return cls(role="tool", content=content, tool_call_id=tool_call_id)


class Session(msgspec.Struct, forbid_unknown_fields=True):
    """Mutable state of one conversation.

    ``id`` is opaque to the core: whoever creates the session chooses it.
    Messages are in conversation order; the session is not synchronized, so one
    driver owns it at a time.  ``project`` and ``cwd`` are optional host
    metadata: empty means the assembly did not attribute them.  ``model`` is
    the conversation's selected ``provider/model``; empty means the session
    has no selection of its own and falls back to the run's default.
    """

    id: NonEmptyStr
    messages: list[Message] = []
    project: str = ""
    cwd: str = ""
    model: str = ""
    #: The first index of ``messages`` whose ``usage`` can anchor
    #: :func:`estimate_prompt_tokens`: 0 for a ledger never folded; the
    #: folded length after a fold replaces the messages, because the kept
    #: messages still carry the usage of calls made over the pre-fold prompt.
    #: Replies appended later sit at or past it and anchor normally. The
    #: session store persists the value on every landing line and restores it
    #: on load.
    usage_anchor_from: int = 0
    #: How many times :meth:`apply_fold` has replaced the ledger. A plugin
    #: holding derived per-session context (read_file's repeat-read memory,
    #: say) compares it against the count it seeded with: a change means the
    #: context the cache assumed is no longer in the ledger.
    fold_count: int = 0

    def append(self, message: Message) -> None:
        """Append. Returns nothing: every call site already holds the message."""
        self.messages.append(message)

    def apply_fold(self, folded: Sequence[Message]) -> None:
        """Replace the ledger with a folded list.

        The kept messages still carry the ``usage`` of calls made over the
        pre-fold ledger, so none of them may anchor the prompt-size estimate;
        only messages appended after the fold can. ``usage`` itself stays on
        the messages as audit data.
        """
        self.messages[:] = folded
        self.usage_anchor_from = len(self.messages)
        self.fold_count += 1

    def fork(self) -> Session:
        """An in-memory clone: a new session owning a copy of this history.

        The copy owns its list, so appending to it never reaches the original.
        This is the level the loop takes at a transaction boundary -- before
        staging scaffold messages (a corrective prompt, a discarded reply) --
        and it is never persisted on its own; the id rides along because the
        clone only supplies messages to a model call. To branch a conversation
        *on disk*, with a fresh id and its own transcript, use the store's
        ``fork``, where the id machinery lives.
        """
        return Session(
            id=self.id,
            messages=list(self.messages),
            project=self.project,
            cwd=self.cwd,
            model=self.model,
            usage_anchor_from=self.usage_anchor_from,
            fold_count=self.fold_count,
        )


class EventKind(StrEnum):
    """The core event vocabulary; a plugin's events are its own strings.

    The members below are the events the application itself produces -- the
    turn, its model calls, its tools, its guards. A plugin's own events are
    not members: the producer owns them, namespaced by its entry-point key
    (``"sessions.begun"`` from the ``sessions`` plugin, say), and ``kind``
    is a plain string, so the bus, the journalers and the fronts treat them
    like any other event.

    ``Event.detail`` conventions: ``TURN_STARTED`` ``{session, model}``, the
    turn's opening event naming the conversation and the model it runs with;
    ``ASSISTANT_REASONING`` carries ``{text}``,
    one streamed fragment of the model's thinking; ``ASSISTANT_DELTA``
    ``{text}``, one streamed fragment of the reply body; ``ASSISTANT_FINISHED``
    ``{reply[, model, input_tokens, output_tokens, cache_read_input_tokens,
    cache_creation_input_tokens]}``, the authoritative reply
    of a committed model call, one per committed reply -- a committed reply
    names its model and carries the call's token counts when the provider
    reported them, while a finish that closes a discarded attempt -- a
    failure, a marker, a rollback -- carries the reply alone; an attempt a
    turn transaction discards emits deltas
    only, except the capilogue's rejected reply, which emits one empty finish
    before its ``ROLLBACK``; a turn closed on a marker emits one such event
    with an empty reply, so a front can close its live block; a call that
    failed or was cancelled emits it empty too;
    ``TURN_FINISHED`` ``{reply}``, the turn's final reply -- or
    ``{reply, error}`` when a provider error aborted the turn, where ``error``
    names the category (``"quota"`` for a rate-limit/quota refusal,
    ``"provider"`` for any other provider failure), so a failed turn is never
    mistaken for a normal empty reply; ``ERROR`` ``{category, text}``, the
    provider failure itself with its full, untruncated message, kept beside the
    turn's close so analytics need not recover it from a clipped console line;
    a plugin failure that fails open (a ``finish_gate`` review) lands here too,
    with its category -- that turn continues.
    Tool events: ``TOOL_STARTED`` ``{tool, args}``, ``TOOL_FINISHED``
    ``{tool, result[, duration]}`` -- ``duration`` is the executed call's
    wall time in seconds, absent when the call was refused;
    ``REVIEW`` ``{call, text}``, one report about call
    ``call`` from the tool-review extension point or the approval gate -- an
    unavailable reviewer, a gate consultation carrying the reviewer's reason,
    and an operator denial all land here; an implementation's denial lands as
    the call's result.

    Turn transactions: ``CORRECTION`` ``{text, reason}``, one corrective
    prompt sent to the model without landing on the ledger -- ``reason`` names
    the guard that staged it (``truncated_empty``, ``empty_reply``,
    ``unparsed_tool_call``, ``round_limit``, ``finish_gate``); ``RETRY`` ``{reason, attempt}``,
    one corrective call about to replace a reply the ledger never keeps;
    ``ROLLBACK`` ``{reason}``, a forked attempt discarded instead of
    committed -- the capilogue's empty reply (``empty_capilogue``) and its
    finish-gate rejection (``review_rejected``); the incomplete-reply guard's
    discarded attempts leave only ``CORRECTION``/``RETRY`` and, when the retry
    is rejected too, the turn's marker. The scaffolding lives in the trace;
    the ledger keeps committed turns only.

    ``GUARD`` ``{action, reason, rounds, model_calls, tool_calls,
    elapsed_seconds, no_progress_streak, max_repeat, input_tokens,
    output_tokens[, cache_read_input_tokens, cache_creation_input_tokens]}``,
    emitted when a turn
    guard nudges or stops a turn: ``action`` is the applied verdict
    (``"nudge"`` or ``"stop"``), ``reason`` the rule that produced it, and the
    remaining fields are the snapshot's counts and token totals at that
    instant.

    ``HISTORY_REGISTERED`` ``{count, chars}``, emitted once per turn when a
    ``history_messages`` implementation registered messages into the ledger:
    ``count`` is how many messages landed and ``chars`` the text they added.
    The event is the audit line for content the operator did not type; the
    messages themselves are ordinary history from then on.

    ``NOTICE`` ``{text, reason}``, a user-visible notice from the loop that is
    not a correction to the model: ``text`` is the line a front shows and
    ``reason`` names what produced it (``auto_compact`` / ``overflow_compact``
    for an automatic fold the loop performed, with ``trigger`` any of the
    ``SessionSpec`` triggers). Fronts render it as the notice line (TUI
    transcript notice; line mode stderr); the model never sees it.
    """

    TURN_STARTED = "turn.started"
    ASSISTANT_REASONING = "assistant.reasoning"
    ASSISTANT_DELTA = "assistant.delta"
    ASSISTANT_FINISHED = "assistant.finished"
    TURN_FINISHED = "turn.finished"
    TOOL_STARTED = "tool.started"
    TOOL_FINISHED = "tool.finished"
    REVIEW = "review"
    ERROR = "error"
    CORRECTION = "correction"
    RETRY = "retry"
    ROLLBACK = "rollback"
    GUARD = "guard"
    RESOURCE_ADDED = "resource.added"
    RESOURCE_MODIFIED = "resource.modified"
    RESOURCE_DELETED = "resource.deleted"
    HISTORY_REGISTERED = "history.registered"
    NOTICE = "notice"


class Priority(IntEnum):
    """Delivery order. Higher wins.

    Priority orders *within* the bus: the dispatcher takes the highest-priority
    event first, and a mailbox hands its backlog out in priority order. A
    high-priority event can therefore overtake events already waiting, in the
    intake and in every mailbox. That is the point, and the cost: a steady
    stream of HIGH events can starve LOW ones.
    """

    LOW = 0
    NORMAL = 10
    HIGH = 20


class Event(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One thing that happened.

    ``seq`` is assigned by the bus at emit time and makes delivery order
    checkable -- without it, an ordering bug is indistinguishable from a slow
    subscriber.

    ``trace_id`` names the causal chain. Emitted inside a handler it inherits the
    chain being handled, so a request crossing several plugins stays one trace;
    emitted at top level it keeps the id you set, or the bus names a new chain.
    Set it to join a chain you already hold (a resumed session, another process).

    ``detail`` carries the kind-specific payload for subscribers; per-kind
    conventions sit with the members in :class:`EventKind`. Counts, token
    accounting and durations are numbers, not their string forms.
    """

    kind: str
    priority: Priority = Priority.NORMAL
    seq: int = 0
    trace_id: str = ""
    detail: Mapping[str, Any] | None = None
