"""Extension-point markers.

A capability is "exactly one, pick which"; an extension point is "many
contributors, layered". Keeping the two apart is what lets ``select`` stay
validatable: capabilities are declared, extension points are accumulated.

The core ships the mechanism and no hooks. A layer that wants an extension point
declares a class of ``@hookspec`` methods and registers it through
``ctx.register_hookspecs``; contributors then register objects of ``@hookimpl``
methods through ``ctx.register_hooks``.

Hooks are synchronous unless their spec is an ``async def``: pluggy calls
implementations and gathers results on the synchronous path, so an async
implementation against a synchronous spec would hand the caller an awaitable
nobody awaits -- the core's registration guard enforces the pairing. The
async hooks are ``SessionSpec.session_context``, ``ToolReviewSpec.review_tool``,
``CommandRuleSpec.command_rule`` and ``FinishSpec.review_finish``: pluggy
hands the caller one coroutine per
implementation, and the caller awaits them one by one, taking the first
non-``None`` as the answer. Discovery that must await finishes in ``setup``
and is cached, leaving the hook to read that cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pluggy

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path
    from typing import Any

    from coco.api.models import Message, Session, ToolCall
    from coco.api.provider import Model, ModelSpec
    from coco.api.tools import Tool

#: The pluggy project name. The markers and the plugin manager must agree on
#: this string or nothing is ever recognised as a hook implementation.
PLUGGY_PROJECT = "coco"

hookspec = pluggy.HookspecMarker(PLUGGY_PROJECT)
hookimpl = pluggy.HookimplMarker(PLUGGY_PROJECT)

#: ``SessionSpec.session_context`` trigger values: an explicit ``/compact``,
#: the pre-call token-pressure threshold, and a provider context-overflow
#: failure about to be retried once.
TRIGGER_MANUAL = "manual"
TRIGGER_PRESSURE = "pressure"
TRIGGER_OVERFLOW = "overflow"


class SystemSpec:
    """Extension point: contribute to the turn's system prompt.

    The contract is composition, not any one source: each implementation
    returns one fragment -- base instructions, a project file's contents, a
    deployment's house rules -- and the loop joins every non-``None`` fragment
    with a blank line between them, in the order pluggy delivers them, and
    hands the result to the model call as ``ModelSpec.system``. ``None``
    contributes nothing: that is how an implementation declines without an
    error. The hook is synchronous because fragments are local material --
    files and configuration; an implementation that needs slower I/O should
    read it once in ``setup`` and serve the hook from that cache.

    ``root`` is the working directory the turn runs in, passed explicitly so
    discovery is a stated input rather than an assumption about process
    state. ``session`` is the conversation the prompt is for, so a
    contributor may specialize on its history. ``spec`` is the resolved model
    the turn will run with -- the same frozen spec every call of the turn
    uses -- so a contributor may specialize its fragment on the model, from
    the first call onward. Implementations declare only the parameters they
    use; pluggy hands each one its declared arguments, so a contributor that
    needs neither the session nor the model states neither. A failure raises,
    like ``session_context``'s: failure and decline are different outcomes, so
    a broken contributor is loud, never a quiet omission. A hook with no
    implementations means the request carries no system prompt.
    """

    @hookspec
    def system_context(
        self, root: Path, session: Session, spec: ModelSpec
    ) -> str | None:
        ...


class SessionSpec:
    """Extension point: modify a session's context.

    The contract is context modification, not any one strategy: the drive
    offers the conversation's full message list plus the model and resolved
    spec of the session's current selection. The spec is an ``async def`` --
    that is how the core's registration guard knows the implementations may
    await. pluggy hands the caller one coroutine per implementation, and the
    caller awaits them one by one in the order pluggy delivers them -- the
    order ``firstresult`` used to judge -- taking the first non-``None`` as
    the replacement list. ``None`` declines: the context stays as it was. A
    failure raises: the caller reports a ``ProviderError`` in-band; anything
    else unwinds like any turn failure. Failure and decline are different
    outcomes, so a broken fold never masquerades as a quiet one. A
    hook with no implementations means nothing modifies the context. The
    shipped strategy is compaction -- a summary standing in for the old
    turns -- but it is only one implementation.

    ``trigger`` names why the context is being offered, one of
    :data:`TRIGGER_MANUAL` (an explicit ``/compact``), :data:`TRIGGER_PRESSURE`
    (the pre-call token estimate crossed the pressure threshold) or
    :data:`TRIGGER_OVERFLOW` (a provider call was refused for exceeding the
    context limit and is about to be retried once). ``budget`` is the target
    prompt-token ceiling the replacement must fit under -- the model's context
    window minus the reserve -- for :data:`TRIGGER_PRESSURE` and
    :data:`TRIGGER_OVERFLOW` when the model declares a window, and ``None``
    when no budget applies (a manual fold, or an overflow fold for a model
    without a declared window). ``anchor_from`` is the session's
    ``usage_anchor_from`` boundary: messages before it carry usage from before
    the last fold and must not anchor
    :func:`coco.api.models.estimate_prompt_tokens`, so a pressure check matches
    the loop's own estimate. An implementation that
    ignores ``trigger`` folds the same way for every caller; one that honors it
    may decline every trigger except the one it is configured for. All three
    parameters are declared without defaults, like ``review_finish``'s
    ``closing``: pluggy drops a defaulted hookspec parameter, so a caller's
    value never reaches an implementation that declares one with a default.
    Implementations that declare only ``messages``, ``model`` and ``spec``
    keep working: pluggy hands each implementation only the parameters it
    declares.
    """

    @hookspec
    async def session_context(
        self,
        messages: list[Message],
        model: Model,
        spec: ModelSpec,
        trigger: str,  # no default: pluggy drops a defaulted hookspec param
        budget: int | None,
        anchor_from: int,  # no default: pluggy drops a defaulted hookspec param
    ) -> list[Message] | None:
        ...

    @hookspec
    def session_reserve(self) -> int | None:
        """The headroom this strategy keeps below the context window, in tokens.

        The loop asks every implementation before a model call: the largest
        non-``None`` answer is the reserve it subtracts from the model's
        ``context_window`` to get the pressure threshold and the ``budget``
        handed to :meth:`session_context`. ``None`` declines: this strategy
        asks for no automatic pressure trigger of its own, and the loop falls
        back to the other implementations (0 when none answers, so the
        trigger fires only at the window itself). The hook is synchronous and
        pure configuration: it reads the strategy's resolved settings and
        never I/O. A strategy whose automatic folding is disabled answers
        ``None``; ``/compact`` still reaches :meth:`session_context` with
        :data:`TRIGGER_MANUAL`, which every implementation receives.
        """


@dataclass(frozen=True)
class ToolVerdict:
    """One reviewer's answer: allow, deny or ask, with the reason behind it."""

    #: The literal ``"allow"``, ``"deny"`` or ``"ask"``: exact ``"deny"`` denies
    #: (the reason becomes the result text), exact ``"ask"`` re-consults the
    #: operator (the reason rides the question), any other non-``None`` value
    #: proceeds as allow, and ``None`` -- no verdict -- falls through to the
    #: next implementation.
    verdict: str
    reason: str = ""


class ToolReviewSpec:
    """Extension point: inspect a tool call before it executes.

    The scope is every non-read-only call, whatever its approval path -- a
    permissions-config ``allow``, the default policy, or a gate prompt it
    would otherwise have shown: review runs before the gate, so a reviewer's
    ``allow`` is the approval and no operator prompt follows. Read-only tools
    skip review entirely. The spec is an ``async def`` -- that is how the
    core's registration guard knows the implementations may await (the
    reviewer calls a model). pluggy hands the caller one coroutine per
    implementation, and the caller awaits them one by one in the order pluggy
    delivers them, taking the first non-``None`` as the verdict. ``None``
    declines: the call falls through to that implementation's silence and,
    when every implementation declines, to the normal approval path.
    Only the exact string ``"deny"`` denies -- its reason becomes the call's
    result text. Only the exact string ``"ask"`` escalates:
    the caller re-runs the gate with the reviewer's reason riding the
    question, whatever the call's original approval path, and a no-UI
    escalation refuses the call -- an escalation that cannot reach a human
    must not silently pass. ``"allow"``, or any other non-``None`` verdict,
    is the approval and runs the call. No later implementation is consulted
    after the first verdict lands. A failure unwinds, and the caller reports
    it in-band as a ``REVIEW`` event and falls through to the normal
    approval path -- review is a safety net, fail-open by contract: a broken
    reviewer must not stop the agent, and it never approves in the agent's
    place. A hook with no implementations means nothing is reviewed.
    """

    @hookspec
    async def review_tool(
        self,
        call: ToolCall,
        tool: Tool,
        arguments: dict,
        model: Model,
        spec: ModelSpec,
    ) -> ToolVerdict | None:
        ...


class FinishSpec:
    """Extension point: judge a tool-less reply before it commits.

    The caller is the loop, right before a reply with no tool calls would end
    the turn. ``reply`` is the candidate final answer, ``session`` the
    conversation it would land in, ``spec`` the resolved model the turn ran
    with, and ``model`` the adapter it ran on -- the same one, so a reviewer
    that calls a model (say a task's own check) reaches the provider the turn
    used. A non-empty string is a correction: the reply is not committed,
    the model gets the text as a call-time-only prompt, and the turn takes
    another call. ``None`` accepts the reply; an empty string is treated as
    ``None``. The spec is an ``async def`` -- that is how the core's
    registration guard knows the implementations may await (the reviewer may
    call a model, say a task's own check). pluggy hands the caller one
    coroutine per implementation, and the caller awaits them one by one in the
    order pluggy delivers them, taking the first non-``None`` as the answer;
    the coroutines after it are closed.

    ``closing`` says which close the implementation judges. ``False`` is the
    normal tool-less reply: a rejection sends the model back for another call,
    bounded by the loop's ``finish_retries``. ``True`` is the capilogue's
    closing reply -- the round budget is spent or a guard stopped the turn --
    and a non-``None`` correction rejects the close: the reply does not land,
    the turn closes on its marker (``(round limit reached)`` or
    ``(work guard stopped)``), and no repair round follows, because there is
    no budget left to repair with. An empty or unusable close is offered too:
    its correction records the verdict, and the marker still closes the turn.
    pluggy passes only the parameters an
    implementation declares, so an implementation that does not declare
    ``closing`` is still consulted for the close, and its correction still
    rejects it. An implementation that *does* declare ``closing`` must declare
    it without a default: pluggy classifies a defaulted parameter as an unused
    keyword and never delivers the caller's value, so ``closing: bool = False``
    sees ``False`` even for a close. The same rule applies to this hookspec.

    The hook is fail-open: an implementation that raises is reported as an
    ``ERROR`` event with category ``finish_gate`` and the reply is accepted --
    a broken gate must not hold a turn open. A hook with no implementations
    accepts every reply.
    """

    @hookspec
    async def review_finish(
        self,
        session: Session,
        spec: ModelSpec,
        reply: Message,
        model: Model,
        closing: bool,  # no default: pluggy drops a defaulted hookspec param
    ) -> str | None:
        ...


class CommandRuleSpec:
    """Extension point: a deterministic verdict on one shell command.

    The loop consults this between its static command rules and the model
    reviewer, so a plugin can answer for the commands it knows -- path-scoped
    policies, project conventions, anything a table can express -- without a
    model round-trip. Implementations answer ``allow`` or ``deny`` with a
    :class:`ToolVerdict`, or decline with ``None``; an ``ask`` is not a hook
    answer -- a hook that cannot decide declines, and the reviewer and the
    gate decide. pluggy hands the caller one coroutine per implementation and
    the caller walks them in delivery order; the first ``allow`` approves
    (a REVIEW line names the reason), the first ``deny`` refuses with its
    reason as the call's result text. A failure unwinds to the caller, which
    reports it in-band as a REVIEW event and steps past -- a broken hook must
    not stop the agent and never approves in its place. A hook with no
    implementations means nothing hooks here.
    """

    @hookspec
    async def command_rule(self, command: str) -> ToolVerdict | None:
        ...


@dataclass(frozen=True)
class CommandVerdict:
    """One policy's answer for a shell command: serve it, deny it, or run it.

    ``action`` is ``"serve"`` -- do not start a shell; call ``tool`` with
    ``arguments`` instead, and prefix the result with ``[served by <tool>]``
    -- or ``"deny"``, whose ``reason`` becomes the call's error text.
    ``None`` (no verdict) means the command runs as written. A line served
    whole (``cat a && cat b``) names its further serves in ``also``: the
    caller runs each after the first, and one result carries them all. On a
    serve, ``reason`` is a note joined to the ``[served by …]`` line -- what
    the shell would have run, segment by segment.
    """

    action: str
    tool: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""
    also: tuple[CommandVerdict, ...] = ()


class CommandSpec:
    """Extension point: a policy over the ``run_command`` tool's command line.

    The caller is the tool: before a shell starts, it hands every registered
    implementation the command text and ``cwd`` -- the resolved directory
    the command would run in -- and takes the first non-``None`` verdict, in
    the order pluggy delivers the implementations -- the latest registered
    wins, so a deployment's own policy can override the built-in rules. An
    implementation may take ``command`` alone: pluggy hands each one only the
    arguments it declares. The built-in implementation reads only the
    command's shape -- a chain is split on the separators and judged segment
    by segment -- and stays out of anything it cannot read whole: dynamic
    words and globs run as written. ``serve`` never runs the shell: the named
    tool produces the result, so a read becomes structured output with the
    tool's own caps. ``deny`` is guidance, not security policy -- the reason
    names the tool that does the job. A hook with no implementations means
    every command runs as written.
    """

    @hookspec
    def command_policy(self, command: str, cwd: Path) -> CommandVerdict | None:
        ...


class WriteSpec:
    """Extension point: observe a file write right after it happened.

    The caller is the tool: ``write_file`` and ``edit_file`` hand every
    registered implementation the write's facts once the write is over, on
    failure too. ``path`` is the file written; ``tool`` the tool that wrote
    it; ``before`` the content the file held beforehand (``None`` when there
    was no file); ``after`` the content written (``None`` when nothing
    landed); ``error`` the exception for a write that failed, ``None`` for
    one that did not. An implementation returns a note -- one line appended
    to the tool result the model reads, after the diff and the digest -- or
    ``None`` to add nothing; every implementation's note lands, in the order
    pluggy delivers them. The hook cannot veto or change the write: that is
    ``ToolReviewSpec``'s point, before execution.

    The hook is synchronous and runs on the thread that wrote the file,
    before the next write to the same path can start: an implementation
    reads or rewrites ``path`` without racing a same-path call from the same
    round, and keeps to what the content in hand costs -- a digest, a
    journal line, a formatter run -- leaving slower work to a task it starts
    here. It is fail-open: an implementation that raises is itself reported
    as the note -- the write stands -- and the implementations after it do
    not run for that write. A hook with no implementations changes no result.
    """

    @hookspec
    def after_write(
        self,
        tool: Tool,
        path: Path,
        before: str | None,
        after: str | None,
        error: BaseException | None,
    ) -> str | None:
        ...


#: Result-text prefixes the loop wraps a refused or failed tool call in: a
#: tool error, a malformed call, an unknown tool, a policy, command-rule, gate
#: or auto-review refusal, a no-UI auto-review escalation or an unavailable
#: reviewer. The loop's no-info and tool-error tables, the rail views, the
#: resource projection and the presentation helpers all match against this
#: tuple -- adding their own module-specific prefixes where they have any --
#: so a new wrapper lands in every surface at once.
TOOL_REFUSAL_PREFIXES: tuple[str, ...] = (
    "(error:",
    "(invalid arguments",
    "(unknown tool",
    "(denied",
    "(auto-review denied",
    "(auto-review escalated",
    "(auto-review unavailable",
)


@dataclass(frozen=True)
class ToolObservation:
    """One executed tool call, described for a turn guard.

    ``tool`` is the tool's name. ``args_digest`` and ``result_digest`` are
    stable digests of the call's arguments and result, so a guard compares
    calls without carrying their payloads. ``result_head`` is the leading text
    of the result, for a human-readable report. ``repeat`` says this
    ``(tool, args)`` pair already appeared earlier in the turn;
    ``duplicate_result`` says this ``result_digest`` already appeared earlier
    in the turn. ``no_info`` says the result carries no new information: it is
    an empty result, ``(no matches)``, no output, a timeout, invalid
    arguments, an unknown tool, an error, or a refusal -- the shared
    :data:`TOOL_REFUSAL_PREFIXES`, including the auto-review denied, escalated
    and unavailable wrappers -- it deliberately does not consider repeats,
    which ``duplicate_result`` judges. ``neutral`` says the result is a
    tool-side rejection or failure -- invalid arguments, an unknown tool, a
    tool error -- so a guard can tell a model stuck on the tool surface from
    one repeating itself; the loop counts such a round as no progress all the
    same, a model refused round after round is stuck whatever the reason.
    ``unchanged`` says the result is the unchanged-digest line of a repeat
    read -- the tool charged nothing for it -- and a round of only unchanged
    reads neither grows nor resets the no-progress streak: re-orienting is not
    a stall. ``ok`` is false for a repeat, a duplicate result, a no-info
    result, a neutral result, and a command that exited non-zero with no output
    beyond its exit line.
    """

    tool: str
    args_digest: str
    result_digest: str
    result_head: str
    repeat: bool
    duplicate_result: bool
    no_info: bool
    ok: bool
    neutral: bool = False
    unchanged: bool = False
    #: The call's ``command`` argument, clipped, when the tool takes one --
    #: the text a guard needs to tell a verification loop from other work.
    command: str = ""


@dataclass(frozen=True)
class RoundCall:
    """One executed call of a round, with the result the model read for it.

    ``call`` is the call as the model made it -- id, name and the raw
    arguments JSON -- and ``result`` its final text: a tool's output, a
    refusal's reason, a limit marker. A notes hook sees the round whole, so
    it can match on what was asked and on what came back, re-running nothing.
    """

    call: ToolCall
    result: str


@dataclass(frozen=True)
class TurnSnapshot:
    """The loop's state at the instant a turn guard is consulted.

    Field counts: ``rounds`` -- executed tool batches, one round per assistant
    reply whose tool calls ran together; ``model_calls`` -- every
    ``model.complete()`` the turn issued, including incomplete-reply retries
    and the capilogue; ``tool_calls`` -- every tool call the turn emitted,
    including calls a gate refused (they never ran but were emitted);
    ``max_rounds`` -- the turn's configured round cap; ``elapsed_seconds`` --
    monotonic seconds since the turn started; ``nudged`` -- whether an earlier
    guard already nudged this turn; ``no_progress_streak`` -- the number of
    consecutive rounds the loop judged as making no progress; ``max_repeat`` --
    the largest repeat count of one ``(tool, args)`` pair within the turn, not
    counting calls made while a background job was running (waiting on a job
    is work, and polling it with the same call is how that work is watched);
    ``background_running`` -- live background tasks across every tool plugin;
    ``observations`` -- the latest round's executed and refused calls, in
    execution order; ``verification_streak`` -- the number of consecutive
    rounds whose every call was a verification command (doubles as 0 when no
    round qualified); ``input_tokens`` and ``output_tokens`` -- the token
    accounting every model call up to this snapshot reported, summed,
    including discarded attempts. ``input_tokens`` counts the full prompt size
    (uncached input plus cache reads and writes); ``cache_read_input_tokens``
    and ``cache_creation_input_tokens`` are the cache portions included in it.
    The capilogue runs after the last snapshot
    and contributes to none; its own accounting rides its commit's
    ``ASSISTANT_FINISHED``. A call that reported no usage contributes zero.
    """

    rounds: int
    model_calls: int
    tool_calls: int
    max_rounds: int
    elapsed_seconds: float
    nudged: bool
    no_progress_streak: int
    max_repeat: int
    background_running: int
    observations: tuple[ToolObservation, ...]
    verification_streak: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass(frozen=True)
class TurnVerdict:
    """One guard's answer for a snapshot.

    ``action`` is the literal ``"nudge"`` or ``"stop"``: ``"nudge"`` stages
    ``text`` as a corrective prompt and lets the turn continue; ``"stop"``
    ends the turn. ``reason`` names the rule that produced the verdict.
    """

    action: str
    reason: str
    text: str = ""


class TurnSpec:
    """Extension point: decide whether a turn has gone astray.

    The contract is composition. The loop consults every implementation with
    one :class:`TurnSnapshot` and applies the most restrictive verdict: any
    ``"stop"`` beats every ``"nudge"``, ``"nudge"`` beats ``None``, and
    ``None`` declines -- the guard has no opinion, not an error. The hook is
    synchronous because a guard reads a snapshot only; a guard that needs
    slower data (a model, disk) gathers and caches it in ``setup`` and serves
    the hook from that cache. A failure raises: a broken guard is loud, never
    a silent pass.
    """

    @hookspec
    def turn_guard(self, snapshot: TurnSnapshot) -> TurnVerdict | None:
        ...


class HistorySpec:
    """Extension point: register messages into the conversation itself.

    The caller is the loop, once per turn, before the first model call. Each
    implementation returns messages to register; every non-``None`` message
    lands in the session's ledger, appended in the order pluggy delivers the
    implementations and each implementation's own order. The turn's request
    stays where the operator put it; registered context follows it, framed by
    whatever the implementation wrote. Appending at the tail also keeps the
    session store's delta cursor valid: a count of already-landed messages
    never sees an insertion it did not write.

    A registered message must be a user-role, text-content message with no
    tool calls and no ``tool_call_id``, and its provenance must not be
    ``HUMAN``: the ledger stays wire-shaped, and text a plugin contributes is
    never mislabelled as the operator's own. Build one with
    :meth:`coco.api.models.Message.context`. The loop refuses anything else
    with ``ValueError``: a malformed registration is a broken implementation,
    not a decline. A batch that is not an iterable of messages is refused the
    same way.

    Registration is idempotent by equality: a message the session already
    carries verbatim registers nothing, so an implementation may return its
    whole contribution every turn and only new content lands. Equality
    includes every field, ``timestamp`` included: an implementation that
    stamps a fresh stamp on every return never dedupes. Registered
    messages are part of the ledger -- they survive compaction as ordinary
    history and are persisted by the session store with the turn -- which is
    the difference from :class:`TurnNotesSpec`: notes guide one call and
    vanish, registered history stays. Use this point for durable context a
    plugin owns (learned project memory, a pinned brief), not for corrective
    guidance.

    The hook is synchronous and cheap: an implementation reads state it
    already holds and matches it against the session. Slower work -- scanning
    files, calling a model -- belongs in ``setup``, a background task, or a
    command, and the hook serves the result. ``None`` and an empty sequence
    both contribute nothing; a failure raises and fails the turn, like every
    other contributor. A hook with no implementations registers nothing.
    """

    @hookspec
    def history_messages(
        self, session: Session, spec: ModelSpec
    ) -> Iterable[Message] | None:
        ...


class TurnNotesSpec:
    """Extension point: contribute one-shot guidance to a model call.

    The caller is the loop. Before every model call of a turn -- the first
    one included -- it hands every implementation the session, the spec the
    call will run with, and the previous round's executed calls as
    :class:`RoundCall` pairs; the first call sees an empty sequence. An
    implementation returns a guidance text -- natural language, for the model
    -- or ``None`` to decline: nothing to say to this call, not an error.
    Every non-``None`` text lands: the loop joins them with a blank line, in
    the order pluggy delivers them, and stages the result as one
    call-time-only user-role message on that call's message list (agent
    provenance: text a plugin contributes is never mislabelled as the
    operator's own). The note never reaches the ledger or the session store --
    it guides one call and is gone, which keeps a long turn's history free of
    spent guidance.

    The hook is synchronous and pure memory: an implementation matches its
    triggers against the calls in hand and against state it keeps itself,
    never against disk or the network -- slower work belongs in ``setup`` or
    outside the turn, as with ``turn_guard``. A failure raises: a broken
    implementation is loud, never a silent omission. Content problems -- a
    malformed file, a bad pattern -- are the implementation's to absorb and
    report on its own; they never leave the hook as exceptions. A hook with
    no implementations means no note rides any call.
    """

    @hookspec
    def turn_notes(self, session: Session, spec: ModelSpec, calls: Sequence[RoundCall]) -> str | None:
        ...
