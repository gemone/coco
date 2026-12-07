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

Before the judge sits a deterministic rule table: three configured tiers of
regex rules -- ``allow``, ``deny``, ``need_review`` -- plus a shipped deny set
of the same shape, active while ``default_rules`` is true. Matching is
mechanical: the ``command`` argument is split on the shell's separators --
``&&``, ``||``, ``;``, ``|``, ``&`` and a newline, quoted spans, comments and
stream redirects (``2>&1``) blanked first so a separator inside quotes or a
redirect cuts nothing -- and every pattern is ``re.search`` over each
segment. A deny, need_review or shipped rule hits when its pattern matches
ANY segment, so ``cd /tmp && git push --force`` denies like the bare push
would; an allow rule settles the call only when EVERY segment matches an
allow rule, so ``uv run pytest -q && git push --force`` under a pytest allow
is no allowed chain -- it falls past the allow tier to the shipped deny.
``^`` and ``$`` anchor the segment (a heredoc body line is a segment too), and
no shell is involved. A deny or allow hit settles the verdict with
zero model round-trips -- deny wins over allow -- a need_review hit sends the
call to the judge with a one-line hint riding the prompt, and a miss falls
through to the judge unchanged. The table is convenience, not a security
boundary.

The hook is ``async``: it awaits the reviewing call itself. ``None`` is the
answer only for a read-only tool (the loop already skips those; the plugin
declines them again -- belt and braces). A reply that is not a verdict raises
``ValueError``; a provider failure propagates as-is: the loop turns both into
one ``REVIEW`` report and proceeds -- review is fail-open by contract.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import ConfigError
from coco.api.hooks import ToolReviewSpec, ToolVerdict, hookimpl
from coco.api.models import Message, Provenance
from coco.api.plugin import Plugin
from coco.api.review import ReviewGuard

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


#: The separators a command is split on before the table reads it: the
#: shell's chain, pipe, background and newline operators, longest first so
#: ``&&`` is never two ``&`` and ``||`` never two ``|``.
_SEPARATORS = ("&&", "||", "|&", ";", "|", "&", "\n")

#: What the shell spells in more ways than one, read alike -- the coco-tools
#: command policy's own look, mirrored here because this package cannot
#: import it: a stream-only redirect (``2>&1``, ``2>&-``, anything onto
#: ``/dev/null``) blanks whole, and the ``&`` of ``&>``/``&>>`` and the
#: ``|`` of ``>|`` drop, leaving the ``>``/``>>`` they spell. So ``git push
#: 2>&1 --force`` is one segment and the push rule reads it like the bare
#: push.
_ALIKE = re.compile(r"[0-9]?(?:>&|<&)[0-9-]|[0-9&]?>>?[ \t]?/dev/null|&(?=>)|(?<=>)\|")


def _scanned(command: str, quotes: bool) -> list[str]:
    """``command``'s characters with what the shell takes as text -- a quoted
    span (while ``quotes`` is set), a comment -- replaced by spaces. A
    backslash steps over the character it quotes; a quote outside ``quotes``
    still holds its span together."""
    view = list(command)
    index, size = 0, len(command)
    while index < size:
        char = command[index]
        if char == "\\" and index + 1 < size:
            index += 2
            continue
        if char in "'\"":
            end = index + 1
            while end < size:
                here = command[end]
                end += 1
                if char == '"' and here == "\\" and end < size:
                    end += 1
                    continue
                if here == char:
                    break
            if quotes:
                view[index:end] = " " * (end - index)
            index = end
            continue
        if char == "#" and (index == 0 or command[index - 1].isspace()):
            end = command.find("\n", index)
            end = size if end == -1 else end
            view[index:end] = " " * (end - index)
            index = end
            continue
        index += 1
    return view


def _blanked(command: str, quotes: bool = True) -> str:
    """``command`` with what the shell takes as text -- a quoted span, a
    comment -- blanked to spaces, length preserved, and the look-alikes made
    alike (``_ALIKE``, read off the view with the quotes blanked, so a
    quoted ``2>&1`` stays text): the view the separators are read off, so
    ``echo "a && b"`` is one segment, a ``;`` inside a comment cuts nothing
    and ``git push 2>&1 --force`` is not cut at its ``&``. With ``quotes``
    false the quoted spans stay in place: that is the text the segments are
    cut from, the patterns reading the words as written."""
    view = _scanned(command, quotes)
    for match in _ALIKE.finditer("".join(view if quotes else _scanned(command, True))):
        start, stop = match.span()
        view[start:stop] = " " * (stop - start)
    return "".join(view)


def _segments(command: str) -> tuple[str, ...]:
    """The command split on the shell's separators, quote-aware: the pieces
    the table matches against, one search per piece.

    The separators are read off ``_blanked``'s view and each segment is cut
    out of the same text with the quotes kept, stripped; empty segments
    drop. A one-segment command is matched exactly as a bare command always
    was -- the shipped ``^`` anchors bind the segment, which is what makes a
    ``cd x &&`` prefix stop shielding the command after it. A newline is a
    separator, so a heredoc body's lines are segments like any other.
    Substitutions, arithmetic and escapes are not interpreted: the table
    stays convenience, not a security boundary.
    """
    view = _blanked(command)
    text = _blanked(command, quotes=False)
    segments: list[str] = []
    start, index = 0, 0
    while index < len(view):
        separator = next(
            (candidate for candidate in _SEPARATORS if view.startswith(candidate, index)),
            None,
        )
        if separator is None:
            index += 1
            continue
        piece = text[start:index].strip()
        if piece:
            segments.append(piece)
        index += len(separator)
        start = index
    piece = text[start:].strip()
    if piece:
        segments.append(piece)
    return tuple(segments)


def _hits(pattern: re.Pattern[str], segments: tuple[str, ...]) -> bool:
    """Whether ``pattern`` matches any one of the command's segments."""
    return any(pattern.search(segment) for segment in segments)


#: The shipped deny table, active while ``default_rules`` is true: a flat,
#: shell-agnostic tuple of REGEXES -- the destructive families the table
#: settles without a judge round-trip. Each ships with the standard reason
#: below. The configured tiers sit before it (see ``_bind``), so a user
#: allow covering every segment, or a need_review rule hitting any one,
#: carves exceptions out of this set while configured deny rules extend it.
#: The rules are convenience, not a security boundary -- the review and the
#: gate remain the security story.
_DEFAULT_DENY: tuple[str, ...] = (
    r"^git\s+push\b[^|;&]*\s(--force\b|-f\b)",  # remote history rewrite
    r"^git\s+filter-branch\b",  # local history rewrite
    r"^rm\b[^|;&]*\s/(?:[^\w]|$)",  # root wipe
    r"^mkfs",  # raw device writes
    r"\bdd\s+(if=|of=)",  # raw device writes
    r"^Format-Volume\b",  # raw volume format
    r"^Clear-Disk\b",  # partition-table wipe
    r"^Initialize-Disk\b",  # partition-table rewrite
    r"^Remove-Item\b[^|;&]*-Recurse",  # recursive deletes, any flag order
)

#: The reason a deny rule without its own rides the verdict: the shipped
#: defaults and a bare-string configured entry alike.
_DENY_REASON = "destructive beyond the working tree; ask the human"


class _Hint(NamedTuple):
    """A need_review hit: the pattern text and the rule's reason.

    A hit is not a verdict -- it hands the judge the call plus a hint line
    built from these two strings (``_hint_line``), so the judge re-weighs
    the call explicitly instead of answering from the table.
    """

    pattern: str
    reason: str


def _compile(entries: Iterable[str | ReviewRule]) -> tuple[tuple[re.Pattern[str], str], ...]:
    """The rule entries as ``(compiled pattern, reason)`` pairs, compiled once.

    A bare string is a pattern with no reason; a table entry brings its own.
    Every pattern compiles plain -- it is searched over one segment at a
    time (``_segments``), so ``^`` and ``$`` anchor that segment -- and an
    un-compilable pattern is a loud setup failure naming the pattern and the
    regex engine's complaint.
    """
    pairs: list[tuple[re.Pattern[str], str]] = []
    for entry in entries:
        pattern, reason = (entry, "") if isinstance(entry, str) else (entry.pattern, entry.reason)
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"auto-review rule {pattern!r} is not a valid regex: {exc}") from exc
        pairs.append((compiled, reason))
    return tuple(pairs)


def _hint_line(hint: _Hint | None) -> str:
    """The need_review hint as one prompt line; empty when there is no hit.

    The line names the rule so the judge knows what matched and reads as an
    attention marker, not a verdict: the judge still decides, the rule only
    makes sure the call gets its explicit attention. The reason rides after
    the pattern when the rule carries one.
    """
    if hint is None:
        return ""
    line = f"a NEED_REVIEW rule matched ({hint.pattern}): give this call your explicit attention"
    return f"{line} reason: {hint.reason}" if hint.reason else line


class ReviewRule(Section, frozen=True):
    """One table entry in table shape: ``pattern`` with an optional ``reason``.

    ``pattern`` is a REGEX, never empty: ``re.search`` over each segment of
    the ``command`` text -- split on ``&&``, ``||``, ``;``, ``|``, ``&`` and
    newlines -- with ``^`` and ``$`` anchoring the segment, the source as
    written (``mkfs``, ``dd\\s+(if=|of=)``, ``^curl``); an un-compilable
    pattern is a loud setup failure naming the pattern. ``reason`` rides the
    verdict the hit produces; a deny without one takes the standard text. A
    bare string in a rule list is this table with ``pattern`` alone.
    """

    pattern: Annotated[str, msgspec.Meta(min_length=1)]
    reason: str = ""


class ReviewRules(Section, frozen=True):
    """The ``rules`` table: the deterministic answers consulted before the
    judge.

    ``allow``, ``deny`` and ``need_review`` hold the regex rules -- each
    entry a bare string (``"^uv\\s+run\\s+pytest\\b"``) or this shape
    (``pattern`` plus ``reason``). A deny hit settles the call as denied, an
    allow hit settles it as allowed -- both with zero model round-trips,
    deny wins conflicts -- and a need_review hit hands the call to the judge
    with a hint line naming the rule, so the judge re-weighs it explicitly.
    A deny or need_review rule hits on any segment of the command; an allow
    rule settles the call only when every segment matches one, so an
    allowed command chained with anything else still meets the other tiers
    and the judge.
    """

    allow: list[str | ReviewRule] = msgspec.field(default_factory=list)
    deny: list[str | ReviewRule] = msgspec.field(default_factory=list)
    need_review: list[str | ReviewRule] = msgspec.field(default_factory=list)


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
    ``allow``, ``deny`` and ``need_review`` hold REGEX rules -- each a bare
    string (``"^uv\\s+run\\s+pytest\\b"``) or a ``pattern``/``reason`` table
    -- matched against the raw ``command`` argument text mechanically, no
    shell involved: the text is split on ``&&``, ``||``, ``;``, ``|``, ``&``
    and newlines (a separator inside quotes or a comment is text, not a
    cut, and a stream redirect such as ``2>&1`` is blanked, so ``git push
    2>&1 --force`` is one segment), and every pattern is ``re.search`` over
    each segment. A deny or need_review rule hits when its pattern matches
    any one segment, so ``cd /tmp && git push --force`` hits like the bare
    push and a ``cd`` prefix hides nothing; an allow rule settles the call
    only when every segment matches an allow rule -- ``uv run pytest -q &&
    git push --force`` under a pytest allow is not an allowed chain: it
    falls past the allow tier, here to the shipped deny. ``^`` and ``$``
    anchor the segment. The tiers read in the verdict order: a deny hit
    settles the call as denied, an allow hit settles it as allowed (the
    entry's ``reason``, or ``allowed by auto-review rule <pattern>`` when
    the entry is a bare string; a chain covered by several rules names each),
    a need_review hit sends the call to the judge with the prompt carrying
    one line -- ``a NEED_REVIEW rule matched (<pattern>): give this call
    your explicit attention`` -- plus ``reason: <reason>`` when the rule
    carries one, and only a miss through all three gets exactly the judge
    the section's other fields configure. Deny wins: the deny tier reads
    first, so the same pattern in ``deny`` and ``allow`` denies. Only tools
    carrying a ``command`` argument meet the table; any other tool goes to
    the judge untouched.

    ``default_rules`` (default true) ships the destructive-family deny set,
    one flat shell-agnostic tuple of regexes: ``^git\\s+push\\b[^|;&]*\\s(--force\\b|-f\\b)``
    (remote history rewrite -- conservative, ``--force-with-lease`` denies
    too), ``^git\\s+filter-branch\\b`` (local history rewrite),
    ``^rm\\b[^|;&]*\\s/(?:[^\\w]|$)`` (root wipe), ``^mkfs`` and
    ``\\bdd\\s+(if=|of=)`` (raw device writes), ``^Format-Volume\\b``,
    ``^Clear-Disk\\b``, ``^Initialize-Disk\\b`` (whole destructive cmdlet
    families) and ``^Remove-Item\\b[^|;&]*-Recurse`` (recursive deletes,
    any flag order); each ``^`` anchors a segment, so the rule hits wherever
    the command sits in the line. Each denied as "destructive
    beyond the working tree; ask the human". The configured tiers sit
    before this set, so a user allow covering every segment, or a
    need_review rule hitting any one, carves exceptions out of it (a
    need_review ``dd\\s+if=.*\\.iso`` turns the shipped ``dd`` deny into a
    judged call) and configured deny rules extend it; false
    leaves only the configured rules, and the shipped allow set is empty on
    purpose: widening what runs without the judge is the operator's
    decision, never a default. The table is convenience, not a security
    boundary: regex over raw text reads quoting, comments and substitutions
    as literal characters, so the boundary is the review and the gate.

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
    deterministic rule table sits before the model judge: a deny or allow hit
    settles the verdict free, a need_review hit hands the judge a hint, and a
    miss gets the judge unchanged.
    """

    provides = ((ReviewGuard, "auto-review"),)
    config_spec = AutoReviewConfig

    def __init__(self) -> None:
        self._cfg = AutoReviewConfig()
        self._cache: dict[str, ToolVerdict] = {}
        self._bind(self._cfg)

    def _bind(self, cfg: AutoReviewConfig) -> None:
        """The rule tiers the hook matches against, resolved and compiled.

        Entries normalize to ``(pattern, reason)`` pairs -- a bare string is
        a pattern with the tier's default reason -- and every pattern
        compiles here, in setup: an un-compilable pattern is a loud
        ``ConfigError`` naming the pattern, never a silent half-table. The
        shipped deny set joins only while ``default_rules`` is true, and it
        sits last: the configured tiers read first, so a user allow
        covering every segment, or a need_review rule hitting any one,
        carves exceptions out of the defaults.
        """
        self._denies = tuple((pattern, reason or _DENY_REASON) for pattern, reason in _compile(cfg.rules.deny))
        self._allows = _compile(cfg.rules.allow)
        self._needs = _compile(cfg.rules.need_review)
        self._shipped = (
            tuple((pattern, _DENY_REASON) for pattern, _ in _compile(_DEFAULT_DENY)) if cfg.default_rules else ()
        )

    def _table(self, command: str) -> ToolVerdict | _Hint | None:
        """The table against one command; ``None`` is a miss.

        The command is split on the shell's separators first (``_segments``)
        and every pattern is searched over each segment: a deny, need_review
        or shipped rule hits when its pattern matches any one of them, so
        ``cd /tmp && git push --force`` meets the shipped push rule exactly
        as the bare push does -- a prefix hides nothing. An allow rule
        settles the call only when every segment is covered (``_allowing``):
        ``uv run pytest -q && git push --force`` is not an allowed chain
        because its second segment is no allowed command. The tiers read in
        the verdict order -- configured deny, configured allow, configured
        need_review, the shipped deny set -- and the first hit settles the
        outcome: a deny or allow hit is the verdict itself, a need_review
        hit is the hint the judge's prompt carries, and only a miss through
        all four reaches ``None``. So the unallowed chain above falls past
        the allow tier to the shipped deny and is denied. Deny wins
        conflicts between tiers by construction: the deny tier reads first.
        Matching is mechanical -- no shell involvement: quoting, comments
        and substitutions read as literal characters, which is why the
        table is convenience, not a security boundary.
        """
        segments = _segments(command)
        for pattern, reason in self._denies:
            if _hits(pattern, segments):
                return ToolVerdict("deny", reason)
        allowing = self._allowing(segments)
        if allowing is not None:
            return ToolVerdict(
                "allow",
                "; ".join(
                    reason or f"allowed by auto-review rule {pattern.pattern}"
                    for pattern, reason in allowing
                ),
            )
        for pattern, reason in self._needs:
            if _hits(pattern, segments):
                return _Hint(pattern.pattern, reason)
        for pattern, reason in self._shipped:
            if _hits(pattern, segments):
                return ToolVerdict("deny", reason)
        return None

    def _allowing(self, segments: tuple[str, ...]) -> list[tuple[re.Pattern[str], str]] | None:
        """The allow rules that together cover every segment -- the first
        rule matching each one, repeats dropped, in configured order -- or
        ``None`` when some segment matches none (an empty command matches
        none either): one unallowed segment takes the whole call past the
        allow tier."""
        covering: list[tuple[re.Pattern[str], str]] = []
        for segment in segments:
            rule = next((pair for pair in self._allows if pair[0].search(segment)), None)
            if rule is None:
                return None
            if rule not in covering:
                covering.append(rule)
        return covering or None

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
        call's ``command`` argument: a deny or allow hit settles the verdict
        -- deny wins over allow -- deterministic and free, no model
        round-trip and no cache interaction; a need_review hit, a miss, or a
        tool whose arguments carry no ``command`` string, falls through to
        the model judge exactly as before -- with one difference on a
        need_review hit: the prompt gains one line naming the rule (``_hint_line``)
        so the judge re-weighs the call explicitly. The prompt is one
        user-role message (provenance ``AGENT`` -- an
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
        hint: _Hint | None = None
        command = arguments.get("command")
        if isinstance(command, str):
            outcome = self._table(command)
            if isinstance(outcome, ToolVerdict):
                return outcome
            hint = outcome
        key = _cache_key(call.name, arguments)
        if self._cfg.cache and key in self._cache:
            return self._cache[key]
        prompt = "\n\n".join(
            part
            for part in (
                _INSTRUCTION,
                self._cfg.instructions,
                _hint_line(hint),
                f"{tool.name} {json.dumps(arguments)}",
            )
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
