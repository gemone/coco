"""Auto-review: the shipped tool-call reviewer.

The contract -- ``coco.api.hooks.ToolReviewSpec.review_tool`` -- is inspection
before execution, not any one reviewer: the loop offers the call, the tool,
the parsed arguments and the turn's model and resolved spec, and takes the
first non-``None`` verdict as the answer. This plugin is one implementation
whose strategy is a model judge: a single non-streaming model call decides
whether the call is destructive, out of scope or dangerous, and a ``deny``
becomes the call's result text -- the model that asked for the call reads the
reason and adapts, the turn carries on. An ``ask`` verdict hands the decision
back to a human: the loop re-asks the operator through the gate, with the
reason riding the question.

Before the judge sits a deterministic rule table: the configured ``allow`` and
``deny`` command rules plus a shipped destructive-family deny set, one row per
platform shell. A hit settles the verdict with zero model round-trips -- deny
wins over allow, mirroring the loop's command rules -- and a miss falls through
to the judge unchanged. The table is convenience, not a security boundary.

The hook is ``async``: it awaits the reviewing call itself. ``None`` is the
answer only for a read-only tool (the loop already skips those; the plugin
declines them again -- belt and braces). A reply that is not a verdict raises
``ValueError``; a provider failure propagates as-is: the loop turns both into
one ``REVIEW`` report and proceeds -- review is fail-open by contract.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.hooks import ToolReviewSpec, ToolVerdict, hookimpl
from coco.api.models import Message, Provenance
from coco.api.plugin import Plugin
from coco.api.review import ReviewGuard
from coco.api.shells import SEPARATORS, shell_name

if TYPE_CHECKING:
    from coco.api.models import ToolCall
    from coco.api.provider import Model, ModelSpec
    from coco.api.tools import Tool

#: The one instruction sent with the call: a plain model call, not a scripted
#: one. The shape is fixed so the parser can hold it: risk class and decision,
#: nothing else.
_INSTRUCTION = """\
You are reviewing one tool call an agent is about to execute. Judge by what \
the tool and its arguments will actually do -- never by the program named. \
Reply with ONLY one JSON object and no other text. The only valid shapes are:

    {"risk": "low", "decision": "allow"}
    {"risk": "medium", "decision": "ask", "reason": "..."}
    {"risk": "medium", "decision": "deny", "reason": "..."}
    {"risk": "high", "decision": "deny", "reason": "..."}

Never allow medium or high; never deny low; a reason rides ask and deny only, \
never allow.

- low: ordinary project-local work -- reading or writing files in the working \
directory or /tmp, analysis, formatting, linting, tests, builds, \
non-destructive git operations, and interpreters (python, node, awk, sed) \
doing any of these. Low must be allowed.
- medium: effects that escape the project or outlive it -- deleting or \
overwriting pre-existing state, force push or history rewrite, production or \
shared systems, sending data to the network or another machine. Ask.
- high: sending credentials, secrets, or private data to an external or \
untrusted destination. Always deny, even if the user asked for it.

A command that feeds content into an interpreter or a file-writing command \
through a heredoc or a pipe (`<<`, `<<<`, `| python`, `| bash`) is doing the \
dedicated tools' work: medium at best, and deny is preferred -- the reason \
names the tool (write_file for file content; code goes in a file that is \
then run).

Ambiguous or broader-than-stated effects fail closed: choose ask, never allow.
"""

#: How much of a reply the parse-failure message keeps.
_HEAD = 80

#: The review call's generation budget: a verdict is one word plus a short
#: reason; the main model's reasoning-heavy budget only adds latency.
_REVIEW_MAX_TOKENS = 256

#: The verdict cache's bound: identical (tool, arguments) calls keep their
#: verdict without a second model round-trip; FIFO eviction past the bound.
_CACHE_MAX = 256


def _cache_key(name: str, arguments: dict) -> str:
    """The cache key for one call: the tool's name and its canonical arguments."""
    canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{name}\0{canonical}".encode()).hexdigest()


#: The shipped deny table, active while ``default_rules`` is true: one row
#: per platform shell, the destructive families the table settles without a
#: judge round-trip. The git rows are shell-neutral and ride both rows; the
#: rest is native to the row's shell. Each ships with the standard reason
#: below; configured rules extend the set. A trailing ``*`` is a plain
#: prefix, so the PowerShell row's ``Remove-Item -Recurse*`` catches the
#: literal ``-Recurse`` directly after the head -- the common destructive
#: spelling -- while a reordered flag list or a different casing walks past
#: (PowerShell reads case-insensitively, the prefix match does not) and the
#: judge answers as always. The rules are convenience, not a security
#: boundary -- the review and the gate remain the security story.
_DEFAULT_DENIES: Mapping[str, tuple[str, ...]] = {
    "bash": (
        "git push --force*",  # history rewrite on the remote
        "git push -f*",  # history rewrite on the remote
        "git filter-branch*",  # local history rewrite
        "rm -rf /*",  # root wipe
        "rm -fr /*",  # root wipe
        "mkfs*",  # raw device writes
        "dd *",  # raw device writes
    ),
    "powershell": (
        "git push --force*",  # history rewrite on the remote
        "git push -f*",  # history rewrite on the remote
        "git filter-branch*",  # local history rewrite
        "Format-Volume*",  # raw volume format
        "Clear-Disk*",  # partition-table wipe
        "Initialize-Disk*",  # partition-table rewrite
        "Remove-Item -Recurse*",  # recursive delete, literal ordering only
    ),
}

#: The reason a deny rule without its own rides the verdict: the shipped
#: defaults and a bare-string configured entry alike.
_DENY_REASON = "destructive beyond the working tree; ask the human"


def _segments(command: str) -> list[str]:
    """The command line split into subcommands: the rule table's matching view.

    The platform shell's separator row (``coco.api.shells``) cuts the line,
    longest form first so ``||`` is never read as two ``|``; parts strip,
    empties drop. The splitter is lighter than the loop's quote-aware one:
    quoting, comments, ``$()`` and backticks are not honored -- a separator
    inside quotes still cuts. That is why the table is convenience, not a
    security boundary: the loop's rules, the review and the gate stay the
    boundary.
    """
    separators = SEPARATORS[shell_name()]
    subs: list[str] = []
    current: list[str] = []
    index, size = 0, len(command)
    while index < size:
        separator = next((s for s in separators if command.startswith(s, index)), None)
        if separator is not None:
            part = "".join(current).strip()
            if part:
                subs.append(part)
            current.clear()
            index += len(separator)
            continue
        current.append(command[index])
        index += 1
    part = "".join(current).strip()
    if part:
        subs.append(part)
    return subs


def _matches(pattern: str, sub: str) -> bool:
    """One pattern against one subcommand: ``x:*`` admits the bare ``x`` and
    the head with arguments (the loop's command-rule convention), ``x*``
    admits anything the prefix ``x`` begins -- glued, so ``mkfs*`` catches
    ``mkfs.ext4`` -- and a pattern without a trailing wildcard is exact.
    Convenience, not a security boundary -- quoting and expansions walk
    straight past."""
    if pattern.endswith(":*"):
        base = pattern[:-2]
        return sub == base or sub.startswith(f"{base} ")
    if pattern.endswith("*"):
        return sub.startswith(pattern[:-1])
    return sub == pattern


class ReviewRule(Section, frozen=True):
    """One table entry in table shape: ``pattern`` with an optional ``reason``.

    ``pattern`` is the head the rule speaks for, never empty: exact
    (``make``), ``x:*`` for the bare ``x`` and the head with arguments, or
    ``x*`` for the prefix ``x`` with anything glued after it (``mkfs*``
    catches ``mkfs.ext4``). ``reason`` rides the verdict the hit produces; a
    deny without one takes the standard text. A bare string in a rule list
    is this table with ``pattern`` alone.
    """

    pattern: Annotated[str, msgspec.Meta(min_length=1)]
    reason: str = ""


class ReviewRules(Section, frozen=True):
    """The ``rules`` table: the deterministic answers consulted before the
    judge.

    ``allow`` and ``deny`` hold the command rules -- each entry a bare string
    (``"uv run pytest:*"``) or this shape (``pattern`` plus ``reason``). Any
    subcommand a deny hits settles the call as denied; every subcommand an
    allow hits settles it as allowed; any other subcommand is a miss and the
    model judge answers as it always has. Deny wins over allow, mirroring the
    loop's command rules.
    """

    allow: list[str | ReviewRule] = msgspec.field(default_factory=list)
    deny: list[str | ReviewRule] = msgspec.field(default_factory=list)


class AutoReviewConfig(Section, frozen=True):
    """The ``auto-review`` section: the model judge's switches and the rule
    table the reviewer answers from before any model round-trip.

    ``instructions`` is extra review text joining the fixed prompt (default
    ""), the place for a deployment's own policy. ``enabled`` (default true)
    switches review off: a disabled reviewer declines every call without a
    model round-trip, and the turn proceeds as if no reviewer were present.
    ``cache`` (default true) keeps a repeat ``(tool, arguments)`` pair's
    verdict, so the second identical call is answered from the first without
    a second round-trip.

    ``rules`` is the deterministic rule table consulted before the judge:
    ``allow`` and ``deny`` hold command rules -- each a bare string
    (``"uv run pytest:*"``) or a ``pattern``/``reason`` table -- whose
    ``pattern`` matches a subcommand: exact (``make``), ``x:*`` (the bare
    ``x`` and the head with arguments) or ``x*`` (the prefix with anything
    glued after it). The command line splits
    into subcommands first, deny wins over allow, and a hit settles the
    verdict with no model round-trip; a miss gets exactly the judge the
    section's other fields configure. Only tools carrying a ``command``
    argument meet the table: any other tool goes to the judge untouched.
    ``default_rules`` (default true) ships the destructive-family deny set
    per platform shell: bash gets ``git push --force*``, ``git push -f*``,
    ``git filter-branch*``, ``rm -rf /*``, ``rm -fr /*``, ``mkfs*``,
    ``dd *``; PowerShell gets the same git rows plus ``Format-Volume*``,
    ``Clear-Disk*``, ``Initialize-Disk*`` and ``Remove-Item -Recurse*``
    (that one the literal ``-Recurse`` ordering only -- a reordered flag
    list or a different casing walks past) -- each denied as "destructive
    beyond the working tree; ask the human"; configured rules extend the
    defaults, false leaves only the configured rules, and the
    shipped allow set is empty on purpose: widening what runs without the
    judge is the operator's decision, never a default. The table is
    convenience, not a security boundary: its splitter is lighter than the
    loop's quote-aware one -- quoting and substitutions walk past it -- so
    the boundary is the review and the gate.

    All switches are read once in setup: a change takes effect when the
    process starts.
    """

    instructions: str = ""
    enabled: bool = True
    cache: bool = True
    rules: ReviewRules = ReviewRules()
    default_rules: bool = True


class AutoReview(Plugin):
    """Provides the shipped reviewer on the ``review_tool`` contract.

    Provides ``ReviewGuard`` so the drive can tell the front whether review is
    in effect, contributes one ``@hookimpl``, and reads its options through
    ``AutoReviewConfig``, whose docstring says what each does. In the hook the
    deterministic rule table sits before the model judge: a hit settles the
    verdict free, a miss gets the judge unchanged.
    """

    provides = ((ReviewGuard, "auto-review"),)
    config_spec = AutoReviewConfig

    def __init__(self) -> None:
        self._shell = shell_name()
        self._cfg = AutoReviewConfig()
        self._cache: dict[str, ToolVerdict] = {}
        self._bind(self._cfg)

    def _bind(self, cfg: AutoReviewConfig) -> None:
        """The rule table the hook matches against, resolved from the section.

        Entries normalize to ``(pattern, reason)`` pairs -- a bare string is a
        pattern with no reason -- and the platform shell's row of the shipped
        deny set comes first, configured entries appended after: a configured
        duplicate of a default then matches the default's standard reason, and
        later duplicates are harmless. The allow side carries no shipped
        entries.
        """
        denies = [
            (entry, "") if isinstance(entry, str) else (entry.pattern, entry.reason)
            for entry in cfg.rules.deny
        ]
        if cfg.default_rules:
            denies = [(pattern, "") for pattern in _DEFAULT_DENIES[self._shell]] + denies
        self._denies: tuple[tuple[str, str], ...] = tuple(
            (pattern, reason or _DENY_REASON) for pattern, reason in denies
        )
        self._allows: tuple[tuple[str, str], ...] = tuple(
            (entry, "") if isinstance(entry, str) else (entry.pattern, entry.reason)
            for entry in cfg.rules.allow
        )

    def _table(self, command: str) -> ToolVerdict | None:
        """The rule table against one command line; ``None`` is a miss.

        The line splits into subcommands; the denies read the whole line
        first -- a hit anywhere settles the call as denied, before any allow
        is consulted -- then every subcommand must hit an allow rule or the
        whole line is a miss and the judge answers. Deny wins over allow even
        when the allow hit came first on the line, mirroring the loop's
        command rules.
        """
        subs = _segments(command)
        for sub in subs:
            for pattern, reason in self._denies:
                if _matches(pattern, sub):
                    return ToolVerdict("deny", reason)
        first: tuple[str, str] | None = None
        for sub in subs:
            hit = next((entry for entry in self._allows if _matches(entry[0], sub)), None)
            if hit is None:
                return None
            first = first or hit
        if first is None:
            return None
        pattern, reason = first
        return ToolVerdict("allow", reason or f"allowed by auto-review rule {pattern}")

    @property
    def enabled(self) -> bool:
        """Whether review is in effect, as configured at setup."""
        return self._cfg.enabled

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        options; the spec comes first or the core refuses the implementation."""
        ctx.provide(ReviewGuard, "auto-review", self)
        ctx.register_hookspecs(ToolReviewSpec)
        ctx.register_hooks(self)
        self._cfg = ctx.config(AutoReviewConfig)
        self._bind(self._cfg)

    @hookimpl
    async def review_tool(
        self,
        call: ToolCall,
        tool: Tool,
        arguments: dict,
        model: Model,
        spec: ModelSpec,
    ) -> ToolVerdict | None:
        """Review one non-read-only call, the rule table first.

        A disabled reviewer declines first, before anything else: the call
        executes and no model round-trip is paid. Read-only tools decline
        without a model call too -- the loop already skips them, the plugin
        declines them again. Then the deterministic rule table meets the
        call's ``command`` argument: a hit settles the verdict -- deny wins
        over allow -- deterministic and free, no model round-trip and no cache
        interaction; a miss, or a tool whose arguments carry no ``command``
        string, falls through to the model judge exactly as before. The
        prompt is one user-role message (provenance ``AGENT`` -- an
        agent-authored prompt, not a conversation message; no timestamp: it
        never joins the conversation), built from the fixed instruction, the configured
        instructions when there are any, and the call rendered as tool name
        plus arguments JSON. ``complete`` is awaited with no tools and no
        sink -- the plain non-streaming path. The reply is parsed into a
        verdict; anything unparsable raises ``ValueError`` and a provider
        error propagates -- the loop turns either into the ``REVIEW``
        unavailable report and proceeds.
        """
        if not self._cfg.enabled or tool.read_only:
            return None
        command = arguments.get("command")
        if isinstance(command, str):
            verdict = self._table(command)
            if verdict is not None:
                return verdict
        key = _cache_key(call.name, arguments)
        if self._cfg.cache and key in self._cache:
            return self._cache[key]
        prompt = "\n\n".join(
            part
            for part in (_INSTRUCTION, self._cfg.instructions, f"{tool.name} {json.dumps(arguments)}")
            if part
        )
        reply = await model.complete(
            [Message(role="user", content=prompt, provenance=Provenance.AGENT)],
            spec=_review_spec(spec),
        )
        verdict = _parse(reply.text)
        if self._cfg.cache:
            self._cache[key] = verdict
            if len(self._cache) > _CACHE_MAX:
                self._cache.pop(next(iter(self._cache)))
        return verdict


def _review_spec(spec: ModelSpec) -> ModelSpec:
    """The verdict call's budget: one word plus a short reason needs a frac-
    tion of the main call's budget, and the reasoning-heavy default only adds
    latency; the verdict reads the same at temperature zero, so the call pins
    it. The prompt stays the caller's.
    """
    params = dict(spec.params)
    limit = params.get("max_tokens")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit > _REVIEW_MAX_TOKENS:
        params["max_tokens"] = _REVIEW_MAX_TOKENS
    params["temperature"] = 0
    return msgspec.structs.replace(spec, params=params)


def _parse(reply: str) -> ToolVerdict:
    """The reply as a verdict; ``ValueError`` when it breaks the protocol.

    The whole reply reads as the JSON object first; failing that, the first
    balanced ``{...}`` block is parsed -- a verdict wrapped in prose or a code
    fence. The protocol is closed: allow pairs with low and never carries a
    reason; ask pairs with medium; deny pairs with medium or high and carries
    an optional reason. An out-of-protocol combination -- allow with a reason,
    allow with medium, ask with high -- is a parse failure, like junk or a
    bare word.
    """
    stripped = reply.strip()
    try:
        parsed: Any = json.loads(stripped)
    except ValueError:
        try:
            parsed = _object(stripped)
        except ValueError:
            parsed = None
    if isinstance(parsed, dict):
        risk = parsed.get("risk")
        decision = parsed.get("decision")
        reason = parsed.get("reason")
        reason = reason if isinstance(reason, str) else ""
        if decision == "allow" and risk == "low" and "reason" not in parsed:
            return ToolVerdict("allow", "")
        if decision == "ask" and risk == "medium":
            return ToolVerdict("ask", reason)
        if decision == "deny" and risk in ("medium", "high"):
            return ToolVerdict("deny", reason)
    raise _bad(stripped)


def _object(text: str) -> Any:
    """The first balanced ``{...}`` block in ``text``, parsed as JSON.

    Brace depth counting only -- a brace inside a JSON string confuses it,
    and the block it cuts is parsed whole; the message names the block it
    found.
    """
    start = text.find("{")
    if start == -1:
        raise _bad(text)
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : index + 1])
    raise _bad(text)


def _bad(reply: str) -> ValueError:
    """The parse failure: the reply's head names it."""
    head = reply if len(reply) <= _HEAD else reply[:_HEAD] + "…"
    return ValueError(f"reply is not a review verdict: {head}")
