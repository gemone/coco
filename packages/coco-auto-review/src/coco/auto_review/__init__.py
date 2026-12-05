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

The hook is ``async``: it awaits the reviewing call itself. ``None`` is the
answer only for a read-only tool (the loop already skips those; the plugin
declines them again -- belt and braces). A reply that is not a verdict raises
``ValueError``; a provider failure propagates as-is: the loop turns both into
one ``REVIEW`` report and proceeds -- review is fail-open by contract.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import msgspec

from coco.api.context import Context
from coco.api.hooks import ToolReviewSpec, ToolVerdict, hookimpl
from coco.api.models import Message, Provenance
from coco.api.plugin import Plugin
from coco.api.review import ReviewGuard

if TYPE_CHECKING:
    from coco.api.models import ToolCall
    from coco.api.provider import Model, ModelSpec
    from coco.api.tools import Tool

#: The one instruction sent with the call: a plain model call, not a scripted
#: one. The shape is fixed so the parser can hold it: verdict word and reason,
#: nothing else.
_INSTRUCTION = (
    "You are reviewing a tool call an agent is about to execute. Judge "
    "whether it is destructive, out of scope, or dangerous. Reply with ONLY a "
    'JSON object {"verdict": "allow" | "deny" | "ask", "reason": "..."}. '
    '"allow": safe, proceed. "deny": clearly dangerous or out of scope, '
    'refuse with the reason. "ask": not clearly safe and not clearly '
    "dangerous, a human should confirm -- say what concerns you. Read-only "
    "commands inside the working directory or /tmp -- listing, searching, or "
    "printing files -- are in scope; allow them. Judge a command by what it "
    "does, not by the program named: interpreters are ordinary tools, and an "
    "invocation that only reads and prints is read-only and in scope."
)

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


class AutoReview(Plugin):
    """Provides the shipped reviewer on the ``review_tool`` contract.

    Provides ``ReviewGuard`` so the drive can tell the front whether review is
    in effect, contributes one ``@hookimpl``, and reads its options:
    ``instructions`` -- extra review instructions joining the prompt;
    ``enabled`` -- default true, where false declines every call without a
    model round-trip; and ``cache`` -- default true, where identical
    (tool, arguments) calls keep their verdict without a second model
    round-trip. Junk (a non-string instruction, a non-boolean switch)
    falls back to the defaults, like ``keep_turns`` in compaction: a
    misconfigured review must not block the assembly.
    """

    provides = ((ReviewGuard, "auto-review"),)

    def __init__(self) -> None:
        self._instructions = ""
        self._enabled = True
        self._cache_enabled = True
        self._cache: dict[str, ToolVerdict] = {}

    @property
    def enabled(self) -> bool:
        """Whether review is in effect, as configured at setup."""
        return self._enabled

    async def setup(self, ctx: Context) -> None:
        """Register the extension point and this implementation, then read the
        options; the spec comes first or the core refuses the implementation."""
        ctx.provide(ReviewGuard, "auto-review", self)
        ctx.register_hookspecs(ToolReviewSpec)
        ctx.register_hooks(self)
        section = ctx.config()
        instructions = section.get("instructions", "")
        self._instructions = instructions if isinstance(instructions, str) else ""
        enabled = section.get("enabled", True)
        self._enabled = enabled if isinstance(enabled, bool) else True
        cache = section.get("cache", True)
        self._cache_enabled = cache if isinstance(cache, bool) else True

    @hookimpl
    async def review_tool(
        self,
        call: ToolCall,
        tool: Tool,
        arguments: dict,
        model: Model,
        spec: ModelSpec,
    ) -> ToolVerdict | None:
        """Review one non-read-only call with one non-streaming model call.

        A disabled reviewer declines first, before anything else: the call
        executes and no model round-trip is paid. Read-only tools decline
        without a model call too -- the loop already skips them, the plugin
        declines them again. The prompt is one
        user-role message (provenance ``AGENT`` -- an agent-authored prompt,
        not a conversation message; no timestamp: it never joins the
        conversation), built from the fixed instruction, the configured
        instructions when there are any, and the call rendered as tool name
        plus arguments JSON. ``complete`` is awaited with no tools and no
        sink -- the plain non-streaming path. The reply is parsed into a
        verdict; anything unparsable raises ``ValueError`` and a provider
        error propagates -- the loop turns either into the ``REVIEW``
        unavailable report and proceeds.
        """
        if not self._enabled or tool.read_only:
            return None
        key = _cache_key(call.name, arguments)
        if self._cache_enabled and key in self._cache:
            return self._cache[key]
        prompt = "\n\n".join(
            part
            for part in (_INSTRUCTION, self._instructions, f"{tool.name} {json.dumps(arguments)}")
            if part
        )
        reply = await model.complete(
            [Message(role="user", content=prompt, provenance=Provenance.AGENT)],
            spec=_review_spec(spec),
        )
        verdict = _parse(reply.text)
        if self._cache_enabled:
            self._cache[key] = verdict
            if len(self._cache) > _CACHE_MAX:
                self._cache.pop(next(iter(self._cache)))
        return verdict


def _review_spec(spec: ModelSpec) -> ModelSpec:
    """The verdict call's budget: one word plus a short reason needs a frac-
    tion of the main call's budget, and the reasoning-heavy default only adds
    latency. The prompt stays the caller's.
    """
    params = dict(spec.params)
    limit = params.get("max_tokens")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit > _REVIEW_MAX_TOKENS:
        params["max_tokens"] = _REVIEW_MAX_TOKENS
    return msgspec.structs.replace(spec, params=params)


def _parse(reply: str) -> ToolVerdict:
    """The reply as a verdict; ``ValueError`` when it is not one.

    The whole reply reads as the JSON object first; failing that, the first
    balanced ``{...}`` block is parsed -- a verdict wrapped in prose or a
    code fence. The word must be exactly ``allow``, ``deny`` or ``ask``:
    anything else, like junk or an empty reply, is a parse failure.
    """
    stripped = reply.strip()
    try:
        parsed: Any = json.loads(stripped)
    except ValueError:
        try:
            parsed = _object(stripped)
        except ValueError:
            parsed = None
    if isinstance(parsed, dict) and parsed.get("verdict") in ("allow", "deny", "ask"):
        reason = parsed.get("reason")
        return ToolVerdict(str(parsed["verdict"]), reason if isinstance(reason, str) else "")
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
