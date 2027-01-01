"""The agent loop: one turn from the user's message to the assistant's reply."""

import contextlib
import difflib
import json
import os
import re
import shlex
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import msgspec
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import anyio

from coco.agent.capabilities import ApprovalSeat, Loop, ResourceFront, Toolset
from coco.agent.command_result import parse_exit_header
from coco.agent.resources import AgentProjection
from coco.agent.resources.catalog import CatalogProjection
from coco.api import tracing
from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import CONTEXT_OVERFLOW, CocoError, ProviderError
from coco.api.hooks import (
    TOOL_REFUSAL_PREFIXES,
    TRIGGER_OVERFLOW,
    TRIGGER_PRESSURE,
    CommandRuleSpec,
    FinishSpec,
    HistorySpec,
    RoundCall,
    ToolObservation,
    ToolVerdict,
    TurnSnapshot,
    TurnSpec,
    TurnVerdict,
)
from coco.api.models import (
    CACHE_CREATION_INPUT_TOKENS,
    CACHE_READ_INPUT_TOKENS,
    CACHED_INPUT_TOKENS,
    Event,
    EventKind,
    Message,
    Provenance,
    Session,
    ToolCall,
    estimate_prompt_tokens,
    usage_cache_creation_tokens,
    usage_cache_read_tokens,
    usage_prompt_tokens,
)
from coco.api.sessions import Sessions
from coco.api.shells import (
    SEPARATORS,
    TOKEN_BREAKS,
    _backtick_end,
    family,
    invoked_views,
    segments,
    shell_name,
    substitution_end,
    work_dir,
    working_root,
)
from coco.api.plugin import Plugin
from coco.api.provider import (
    Delta,
    DeltaCoalescer,
    DeltaSink,
    Model,
    ModelSpec,
    complete_with_policy,
)
from coco.api.text import digest
from coco.api.tools import Tool, ToolGuidanceSpec

#: Subscriber payloads -- event details and gate previews -- are clipped to
#: this many characters; the model always sees the full text. A tool result
#: keeps more: the transcript is where a human checks what the tool actually
#: returned. REVIEW and guard texts stay here; tool arguments keep more
#: (``_ARGS_CLIP``), enough that a front parses the event's JSON back into
#: the call it names.
_CLIP = 200
_RESULT_CLIP = 4000

#: Arguments on a TOOL_STARTED event: a front re-parses this JSON to name
#: the call, so it keeps what survives that parse.
_ARGS_CLIP = 2000

#: An approval preview may run longer than an event detail: the operator is
#: deciding on the call itself, so the command line or argument summary stays
#: readable. Head-and-tail clipped like a result.
_APPROVAL_CLIP = 600

#: One argument value's length cap inside a summary, so a long block does not
#: crowd out the remaining keys.
_PREVIEW_VALUE_CHARS = 80

#: The round-budget capilogue: when the budget is spent and the reply still
#: carries tool calls, the hanging calls get their limit marker and the model
#: gets one last call with no tools, asked to land the turn in plain text.
_CAPILOGUE_PROMPT = (
    "Round budget exhausted. Do not call tools; reply now with your best "
    "final answer. If genuinely unfinished, still give your best guess in "
    "one short line."
)

#: The same closing round under ``strict_final_answer``: the bare value is
#: asked for up front, and a reply that still arrives wrapped earns one more
#: corrective call.
_STRICT_CAPILOGUE_PROMPT = (
    "Round budget exhausted. Do not call tools; reply now with only the "
    "final answer: one line, no markdown, no units, no explanation."
)

#: The default corrective prompt for a guard's nudge when its verdict carries
#: no text of its own.
_GUARD_NUDGE = (
    "You are repeating work without making progress. Change approach: use a "
    "different tool or different arguments, or give your best final answer."
)

#: The turn's close when a work guard stopped it and the capilogue produced
#: nothing to commit.
_WORK_GUARD_STOP = "(work guard stopped)"

#: The turn's close when the round budget is spent and the capilogue produced
#: nothing to commit.
_ROUND_LIMIT = "(round limit reached)"

#: The truncated-reply nudge: a reply that came back empty with
#: ``finish_reason="length"`` produced nothing usable, so the model gets a
#: corrective call to call a tool or answer in one line.
_TRUNCATED_NUDGE = (
    "Your reply was cut off mid-generation. Continue: call a tool, or give "
    "the final answer in one short line."
)

#: The length-continuation prompt: a tool-less reply cut at the output limit
#: is the prefix of the answer, not the answer. The partial text rides the
#: next call as the assistant turn and this call-time-only prompt follows it,
#: asking for the rest -- never landed in the ledger.
_LENGTH_CONTINUE_PROMPT = (
    "Your reply was cut off at the output limit. Continue from exactly where "
    "the output stopped; do not repeat text already written or start over."
)

#: The close marker an exhausted continuation chain appends to its joined
#: partial text, so the turn never closes on a silent prefix.
_LENGTH_LIMIT_MARKER = "(length limit reached)"

#: The empty-reply nudge: a reply with no body and no tool call leaves the
#: turn with nothing to show or run, whatever its finish reason -- a clean
#: ``stop`` can arrive empty too. A corrective call asks for a tool call or
#: a one-line answer.
_EMPTY_NUDGE = (
    "Your reply carried no answer and no tool call. Continue: either call a "
    "tool, or give the final answer in one short line."
)

#: The unparsed-tool-call nudge: the model emitted a tool-call template as
#: body text instead of a structured call, so the call was lost. A
#: corrective call asks it to re-send the call or answer in one line.
_UNPARSED_NUDGE = (
    "Your tool call was emitted as text, not as a structured tool call. "
    "Re-send it as a tool call, or give the final answer in one short line."
)

#: The final-answer nudge, for turns configured ``strict_final_answer``: the
#: reply carries the answer but wraps it in prose, markdown or several lines.
#: One corrective turn asks for the bare value.
_FINAL_ANSWER_NUDGE = (
    "Reply with only the final answer: one line, no markdown, no units, "
    "no explanation."
)

#: Distinctive fragments of a tool-call template that leaked into the reply
#: text instead of arriving as a structured ``tool_calls`` entry. Ordinary
#: prose never carries these; ``to=`` alone does, so it is deliberately not a
#: marker.
_UNPARSED_MARKERS = (
    "<|constrain|>",
    "<|channel|>",
    "to=run_command",
    "<rfl:parameter",
    "to=read_file",
    "to=write_file",
    # A second template family some providers leak as text: the call wrapped
    # in XML-ish tags with one arg_key/arg_value pair per parameter.
    "<tool_call>",
    "<arg_key>",
    # A third family wraps the call in ``<call>`` with a ``<function=name>``
    # body and one ``<parameter=k>v</parameter>`` per argument. ``<call>``
    # alone is ordinary prose; the function and parameter tags are the tell.
    "<function=",
    "<parameter=",
)

#: The degenerate-reply nudge: a tool-less reply whose body collapsed into
#: repeated lines is junk generation, not an answer. A corrective call asks
#: for the one-line answer.
_DEGENERATE_NUDGE = (
    "Your reply degraded into repeated lines. Give the final answer in one "
    "short line."
)

#: The result of a dropped call after the reply's first: the first dropped
#: call carries the explanation (``_cap_exceeded``), and a reply carrying a
#: thousand calls still needs a thousand tool messages -- one explanation
#: per reply is enough.
_REPLY_CAP_DROPPED = "(error: dropped — reply exceeded the tool-call limit)"

#: The corrective line the next model call carries after a capped reply:
#: call-time-only like a guard's nudge, never landed in the ledger.
_REPLY_CAP_NUDGE = (
    "Your reply was truncated at {cap} tool calls; the calls beyond them did "
    "not run. Re-plan the remaining work."
)

#: The note a duplicate call's reused result ends with, naming the call whose
#: result it repeats.
_DUPLICATE_NOTE = "(duplicate of call {id}: result reused)"


def _cap_exceeded(cap: int, dropped: int) -> str:
    """The first dropped call's result: the cap, how many calls the reply
    carried beyond it, and where the work continues."""
    calls = "call" if cap == 1 else "calls"
    count = "1 call was" if dropped == 1 else f"{dropped} calls were"
    return (
        f"(error: the reply carried more than {cap} tool {calls}; {count} dropped "
        "— continue in the next round with the rest)"
    )

#: The turn's reply when the corrective calls also produced no answer and no
#: tool call: the ledger keeps no empty assistant message, and the turn's
#: close names the drop instead of ending on empty text.
_EMPTY_REPLY_MARKER = "(empty reply)"

#: The turn's reply when a degenerate retry still repeats: named, not silent.
_DEGENERATE_REPLY_MARKER = "(degenerate reply)"

#: The turn's reply when a corrective reply again carried a tool-call
#: template as text: the call never became structured, so the narration is
#: not an answer; the ledger keeps no assistant message and the close names
#: the lost call.
_UNPARSED_REPLY_MARKER = "(unparsed tool call)"

#: The close marker for each guard reason: used when no usable reply is
#: committed -- the attempt pair's retry budget is spent.
_REPLY_MARKERS = {
    "truncated_empty": _EMPTY_REPLY_MARKER,
    "empty_reply": _EMPTY_REPLY_MARKER,
    "unparsed_tool_call": _UNPARSED_REPLY_MARKER,
    "degenerate_reply": _DEGENERATE_REPLY_MARKER,
}


def _clip(text: str, limit: int = _CLIP) -> str:
    """``text``, head-clipped for subscriber payloads when it runs long."""
    if len(text) <= limit:
        return text
    return text[:limit] + "…(clipped)"


def _denied_by_operator(note: str = "") -> str:
    """The operator's denial result text: the fixed refusal, with the note.

    A note that is blank after trimming yields the bare ``(denied by
    operator)``; any other note rides inside the parentheses, clipped like
    the other tool-result text. Both forms keep the ``(denied`` prefix so
    the refusal classification is unchanged.
    """
    text = note.strip()
    if not text:
        return "(denied by operator)"
    return f"(denied by operator: {_ledger_result(text, _RESULT_CLIP)})"


#: The ledger cap for one tool result, in characters: the model re-derives
#: almost nothing useful from a 260k-character HTML dump, while the context
#: cost compounds every later round. ``tool_result_chars: 0`` disables it.
_TOOL_RESULT_CHARS = 16_000

#: How many tool calls one reply may carry (``reply_tool_calls``). The round
#: budget bounds model rounds, not the calls one reply carries, and a free
#: model was seen to answer with 1165 identical ``read_file`` calls: 144
#: concurrent reads raised, and the turn died in the tool nursery. A call
#: past the cap does not resolve -- its result text says so, and the next
#: model call carries one line asking for a re-plan.
_REPLY_TOOL_CAP = 32

#: How many times one model call retries after a rate limit (HTTP 429), and
#: the first wait in seconds; the delay doubles per wait. A rate limit is the
#: provider saying *later*, not *never*: the turn waits it out instead of
#: aborting. ``rate_limit_retries: 0`` disables the wait.
_RATE_LIMIT_RETRIES = 4
_RATE_LIMIT_BASE_SECONDS = 2.0


def _ledger_result(text: str, limit: int) -> str:
    """``text``, head-and-tail-clipped for the session ledger when it runs long.

    Both edges survive; the middle is dropped. A tool result's useful part is
    as often its end as its start -- a test run's summary, a build's final
    metrics, a JSON document's closing fields -- so a head-only clip throws
    away exactly the lines a turn needs. The marker names how many characters
    the elision swallowed, so a truncated result never reads as a short one.
    """
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f"{text[:head]}\n…(clipped {len(text) - head - tail} chars)\n{text[-tail:]}"


#: The quotes a scanner walks past: separators inside them are command text.
_QUOTES = ("'", '"')


class CommandRule(Section, frozen=True):
    """One shell-command rule, as ``allow`` and ``deny`` list them.

    ``command`` is the head the rule speaks for, never empty: exact (``make``)
    or an ``x:*`` prefix, which admits the bare head and the head with
    arguments. ``path`` scopes the rule to one directory -- ``.`` is the
    project subtree, ``~`` and ``$VAR`` expand, a relative path walks from
    the project directory; empty, the default, is every directory. A bare
    string in a rule list is this table with ``command`` alone.
    """

    command: Annotated[str, msgspec.Meta(min_length=1)]
    path: str = ""


#: The commands the loop approves without a reviewer or the operator: the
#: read-only inspection set per shell, global (no path scope). An ``x:*``
#: rule admits the bare head and the head with arguments; a redirect that
#: writes a file, an input redirection or a substitution never matches an
#: allow rule -- the harmless stream moves are stripped from the matching
#: view first, and the rest can write or run what the rule never saw. The set
#: is convenience, not a security boundary: ``sed -n:*`` reads ``-e`` expressions and
#: ``pylint --init-hook`` executes code -- the boundary is the review and
#: the gate. ``find`` is absent on
#: purpose: ``-delete``/``-exec`` write, and the loop does not parse flags.
#: The PowerShell row names cmdlets, not aliases: alias tables are dynamic
#: (``rm`` names ``Remove-Item``), so an alias allowance would approve what
#: the rule never saw. PS aliases may still be configured by hand.
_BUILTIN_ALLOWS: Mapping[str, tuple[CommandRule, ...]] = {
    "bash": (
        CommandRule(command="ls:*"), CommandRule(command="cat:*"), CommandRule(command="head:*"),
        CommandRule(command="tail:*"),
        CommandRule(command="grep:*"), CommandRule(command="rg:*"), CommandRule(command="wc:*"),
        CommandRule(command="which:*"),
        CommandRule(command="diff:*"), CommandRule(command="stat:*"), CommandRule(command="du:*"),
        CommandRule(command="pwd"),
        CommandRule(command="cd:*"), CommandRule(command="echo:*"), CommandRule(command="sed -n:*"),
        CommandRule(command="git status:*"), CommandRule(command="git diff:*"),
        CommandRule(command="git log:*"),
        CommandRule(command="git show:*"), CommandRule(command="git blame:*"),
        CommandRule(command="uv run pytest:*"), CommandRule(command="uv run ruff:*"),
        CommandRule(command="pyright:*"), CommandRule(command="mypy:*"),
        CommandRule(command="pylint:*"), CommandRule(command="flake8:*"),
        CommandRule(command="uv run pyright:*"), CommandRule(command="uv run mypy:*"),
        CommandRule(command="uv run pylint:*"), CommandRule(command="uv run flake8:*"),
    ),
    "powershell": (
        CommandRule(command="Get-Content:*"), CommandRule(command="Get-ChildItem:*"),
        CommandRule(command="Select-String:*"),
        CommandRule(command="Get-Item:*"), CommandRule(command="Get-Process:*"),
        CommandRule(command="Get-Location"),
        CommandRule(command="Test-Path:*"), CommandRule(command="Measure-Object:*"),
        CommandRule(command="Get-Command:*"),
        CommandRule(command="git status:*"), CommandRule(command="git diff:*"),
        CommandRule(command="git log:*"),
        CommandRule(command="git show:*"), CommandRule(command="git blame:*"),
        CommandRule(command="uv run pytest:*"), CommandRule(command="uv run ruff:*"),
        CommandRule(command="pyright:*"), CommandRule(command="mypy:*"),
        CommandRule(command="pylint:*"), CommandRule(command="flake8:*"),
        CommandRule(command="uv run pyright:*"), CommandRule(command="uv run mypy:*"),
        CommandRule(command="uv run pylint:*"), CommandRule(command="uv run flake8:*"),
    ),
}

#: Redirects that only move a stream out of the way, one row per shell family:
#: they write nothing the rule could not see. The splitter skips them while
#: scanning at unquoted, unescaped positions -- it would otherwise cut
#: ``2>&1`` at its ``&`` -- so only the rules' view changes; a redirect inside
#: quotes or an escape is text, and every other redirect, an input
#: redirection or a substitution still disqualifies the allow match.
#: PowerShell reads ``2>&1``/``*>&1`` and any redirect onto ``$null``
#: (``2>$null``, ``>$null``, its NUL) as the same harmless stream move.
_HARMLESS_REDIRECTS: Mapping[str, re.Pattern[str]] = {
    "bash": re.compile(
        r"(?:2>&1|2>[ \t]?/dev/null|&>[ \t]?/dev/null|>[ \t]?/dev/null)(?=\s|[;|&)]|$)"
    ),
    "powershell": re.compile(
        r"(?:[0-9*]?>&[0-9]|[0-9*]?>>?[ \t]*\$null)(?=\s|[;|&)]|$)",
        re.IGNORECASE,
    ),
}


def _subcommands(command: str, separators: tuple[str, ...] | None = None, shell: str | None = None) -> list[str]:
    """The compound command split on one shell's separator row, quote-aware.

    Separators inside single or double quotes are text; an escaped byte is
    text (``find -exec x \\;`` stays one command); a ``$()`` or backtick body
    is opaque -- skipped whole, and it marks its subcommand as
    substitution-bearing; an unquoted ``#`` at the start of a word (line
    start, after whitespace, or after a token-breaking character such as
    ``;``, ``|`` or ``&``) begins a comment that drops only its own line,
    matching what the shell itself would run. Empty parts drop, parts strip.
    The separator row and the lexing rule are the family's
    (``coco.api.shells``): PowerShell reads a backtick as the escape,
    ``''``/``""`` inside quotes as a literal quote, and no backslash,
    ``$()`` or backtick-substitution lexing.
    """
    if shell is not None:
        name = family(shell)
    elif separators is None:
        name = shell_name()
    else:
        name = next(
            (row_name for row_name, row in SEPARATORS.items() if row == separators),
            "bash",
        )
    if separators is None:
        separators = SEPARATORS[name]
    if name == "powershell":
        return _powershell_subcommands(command, separators)
    return _bash_subcommands(command, separators)


def _bash_subcommands(command: str, separators: tuple[str, ...]) -> list[str]:
    """The bash-family splitter: backslash escapes, ``$'...'`` ANSI-C
    quoting, ``$()``/backtick bodies opaque, comments and the row's
    separators."""
    subs: list[str] = []
    current: list[str] = []
    index, size = 0, len(command)
    at_token_start = True

    def flush() -> None:
        part = "".join(current).strip()
        if part:
            subs.append(part)
        current.clear()

    while index < size:
        char = command[index]
        if char == "\\" and index + 1 < size:
            current.append(command[index : index + 2])
            index += 2
            at_token_start = False
            continue
        if char == "$" and index + 1 < size and command[index + 1] == "'":
            current.append(command[index : index + 2])
            index += 2
            while index < size:
                if command[index] == "\\" and index + 1 < size:
                    current.append(command[index : index + 2])
                    index += 2
                    continue
                here = command[index]
                current.append(here)
                index += 1
                if here == "'":
                    break
            at_token_start = False
            continue
        if char in _QUOTES:
            current.append(char)
            index += 1
            while index < size:
                if char == '"' and command[index] == "\\" and index + 1 < size:
                    current.append(command[index : index + 2])
                    index += 2
                    continue
                if char == '"' and command.startswith("$(", index):
                    end = substitution_end(command, index)
                    current.append(command[index:end])
                    index = end
                    continue
                if char == '"' and command[index] == "`":
                    end = _backtick_end(command, index)
                    current.append(command[index:end])
                    index = end
                    continue
                here = command[index]
                current.append(here)
                index += 1
                if here == char:
                    break
            at_token_start = False
            continue
        if command.startswith("$(", index):
            end = substitution_end(command, index)
            current.append(command[index:end])
            index = end
            at_token_start = False
            continue
        if char == "`":
            end = command.find("`", index + 1)
            end = size if end == -1 else end + 1
            current.append(command[index:end])
            index = end
            at_token_start = False
            continue
        if char == "#" and at_token_start:
            # A comment drops its own line only: the next line is a new
            # subcommand and still meets the rules.
            end = command.find("\n", index)
            index = size if end == -1 else end
            at_token_start = True
            continue
        redirect = _HARMLESS_REDIRECTS["bash"].match(command, index)
        if redirect is not None:
            index = redirect.end()
            at_token_start = False
            continue
        separator = next((s for s in separators if command.startswith(s, index)), None)
        if separator is not None:
            flush()
            index += len(separator)
            at_token_start = True
            continue
        current.append(char)
        at_token_start = char.isspace() or char in TOKEN_BREAKS
        index += 1
    flush()
    return subs


def _powershell_subcommands(command: str, separators: tuple[str, ...]) -> list[str]:
    """The PowerShell-family splitter: backtick escapes, doubled quotes
    inside a quoted span, comments and the row's separators -- no bash
    backslash, ``$()`` or backtick-substitution lexing."""
    subs: list[str] = []
    current: list[str] = []
    index, size = 0, len(command)
    at_token_start = True

    def flush() -> None:
        part = "".join(current).strip()
        if part:
            subs.append(part)
        current.clear()

    while index < size:
        char = command[index]
        if char == "`" and index + 1 < size:
            current.append(command[index : index + 2])
            index += 2
            at_token_start = False
            continue
        if char == "'":
            current.append(char)
            index += 1
            while index < size:
                here = command[index]
                if here == "'":
                    if index + 1 < size and command[index + 1] == "'":
                        current.append(command[index : index + 2])
                        index += 2
                        continue
                    current.append(here)
                    index += 1
                    break
                current.append(here)
                index += 1
            at_token_start = False
            continue
        if char == '"':
            current.append(char)
            index += 1
            while index < size:
                here = command[index]
                if here == "`" and index + 1 < size:
                    current.append(command[index : index + 2])
                    index += 2
                    continue
                if here == '"':
                    if index + 1 < size and command[index + 1] == '"':
                        current.append(command[index : index + 2])
                        index += 2
                        continue
                    current.append(here)
                    index += 1
                    break
                current.append(here)
                index += 1
            at_token_start = False
            continue
        if char == "#" and at_token_start:
            # Comments are line-scoped: the next line is a new subcommand.
            end = command.find("\n", index)
            index = size if end == -1 else end
            at_token_start = True
            continue
        redirect = _HARMLESS_REDIRECTS["powershell"].match(command, index)
        if redirect is not None:
            index = redirect.end()
            at_token_start = False
            continue
        separator = next((s for s in separators if command.startswith(s, index)), None)
        if separator is not None:
            flush()
            index += len(separator)
            at_token_start = True
            continue
        current.append(char)
        at_token_start = char.isspace() or char in TOKEN_BREAKS
        index += 1
    flush()
    return subs


def _module_form(sub: str) -> str:
    """``python -m X`` as ``X`` and ``uv run python -m X`` as ``uv run X``;
    anything else unchanged.

    Only the rules' view of the subcommand changes; the command that runs is
    the one the model wrote, and the rule hooks still receive the raw
    command.
    """
    if sub.startswith("uv run python -m "):
        return "uv run " + sub[len("uv run python -m "):]
    if sub.startswith("python -m "):
        return sub[len("python -m "):]
    return sub


def _rule_matches(rule: str, sub: str, *, caseless: bool = False) -> bool:
    """One rule head against one subcommand: ``x:*`` admits the bare ``x``
    and the head with arguments; a rule without it is exact. ``caseless``
    matches under PowerShell, whose cmdlets and parameters are
    case-insensitive. These rules are convenience, not a security boundary
    -- quoting, expansions and anything the splitter cannot see walk
    straight past them."""
    if caseless:
        rule = rule.casefold()
        sub = sub.casefold()
    if rule.endswith(":*"):
        base = rule[:-2]
        return sub == base or sub.startswith(f"{base} ")
    return sub == rule


def _rules(rules: Sequence[str | CommandRule]) -> tuple[CommandRule, ...]:
    """The configured rule list as the loop matches against: a bare string is
    a global rule, a table carries its ``path`` scope. Nothing is dropped or
    rewritten here -- the section's conversion already refused every entry
    that does not read as a rule."""
    return tuple(CommandRule(command=rule) if isinstance(rule, str) else rule for rule in rules)


def _resolve(target: str, cwd: Path | None) -> Path | None:
    """One ``cd`` target as an absolute path: ``~`` and ``$VAR`` expand, a
    relative target walks from the current directory -- or answers ``None``
    when that is unknown. A target still naming a variable stays unknown."""
    expanded = os.path.expandvars(target)
    if "$" in expanded:
        return None
    path = Path(expanded).expanduser()
    if not path.is_absolute():
        if cwd is None:
            return None
        path = cwd / path
    return Path(os.path.normpath(path))


def _walk_dirs(sub: str, cwd: Path | None, *, caseless: bool = False) -> Path | None:
    """The directory one subcommand leaves the walk in: ``cd x`` moves,
    anything else keeps it. Bare ``cd`` goes home; ``cd -`` and an
    unresolvable target answer ``None`` -- the walk continues, but no
    path-scoped rule can match until the next resolvable ``cd``.
    ``caseless`` reads ``cd`` case-insensitively under PowerShell."""
    head = sub.casefold() if caseless else sub
    if not head.startswith("cd ") and head != "cd":
        return cwd
    target = sub[3:].strip()
    if not target:
        return Path.home()
    if target == "-":
        return None
    return _resolve(target, cwd)


def _in_scope(path: str | None, cwd: Path | None, home: Path) -> bool:
    """Whether the walk's current directory satisfies a rule's path scope: no
    scope is every directory; ``.`` is the project subtree; ``~`` and
    ``$VAR`` expand; a relative scope walks from the project directory. An
    unknown current directory matches nothing scoped."""
    if path is None:
        return True
    if cwd is None:
        return False
    if path == ".":
        base = home
    else:
        expanded = os.path.expandvars(path)
        if "$" in expanded:
            return False
        base = Path(expanded).expanduser()
        if not base.is_absolute():
            base = home / base
        base = Path(os.path.normpath(base))
    return cwd == base or base in cwd.parents


def _readable(name: str, arguments: Mapping[str, Any]) -> str | None:
    """The call spoken the way the operator would say it: ``run_command ·
    rm -rf build/`` -- the tool's name, then the value of the first known
    scalar argument that carries the whole call in one string (``command``,
    ``path``, ``pattern``, ``query``, ``url``); None when no argument fits,
    leaving the preview to the argument summary."""
    for key in ("command", "path", "pattern", "query", "url"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return f"{name} · {' '.join(value.split())}"
    return None


def _preview_value(value: Any) -> str:
    """One argument value on a single concise line for the preview summary."""
    text = " ".join(value.split()) if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) > _PREVIEW_VALUE_CHARS:
        text = text[: _PREVIEW_VALUE_CHARS - 1] + "…"
    return text


def _arguments_summary(name: str, arguments: Mapping[str, Any]) -> str:
    """The call as ``name · key=value, …`` for arguments with no known scalar."""
    if not arguments:
        return name
    parts = [f"{key}={_preview_value(value)}" for key, value in arguments.items()]
    return f"{name} · " + ", ".join(parts)


def _approval_preview(name: str, arguments: Mapping[str, Any], raw: str) -> str:
    """The gate's decision text: the call, made readable for the operator.

    The preview is one concise form shared by every surface that shows it:
    an edit (arguments carrying ``old_string`` and ``new_string``) keeps its
    ``name`` line over a unified diff so the operator sees the change itself;
    any other call speaks its known scalar argument (``run_command · rm -rf
    build/``) or a short ``key=value`` summary. The result is clipped once,
    head-and-tail at ``_APPROVAL_CLIP``.
    """
    del raw
    body = _edit_diff(name, arguments)
    if body is not None:
        return _ledger_result(f"{name}\n{body}", _APPROVAL_CLIP)
    return _ledger_result(
        _readable(name, arguments) or _arguments_summary(name, arguments),
        _APPROVAL_CLIP,
    )


def _edit_diff(name: str, arguments: Mapping[str, Any]) -> str | None:
    """The change an edit calls for, as a unified diff; None for other calls.

    Keyed on the argument names rather than the tool name: any tool taking
    ``old_string`` and ``new_string`` means the same thing, and the preview
    stays a property of the arguments. ``path`` labels the file when present.
    """
    old = arguments.get("old_string")
    new = arguments.get("new_string")
    if not isinstance(old, str) or not isinstance(new, str):
        return None
    path = arguments.get("path")
    label = path if isinstance(path, str) and path else name
    lines = difflib.unified_diff(
        old.splitlines(),
        new.splitlines(),
        fromfile=f"a/{label}",
        tofile=f"b/{label}",
        lineterm="",
        n=2,
    )
    return "\n".join(lines) or "(no change)"


def _missing_arguments(tool: Tool, arguments: Mapping[str, Any]) -> str | None:
    """Why the loop refuses a call that omits a schema-required argument, or
    ``None`` when nothing required is missing.

    Left to the tool, the missing key surfaces as ``(error: 'new_string')``
    -- the KeyError's repr, naming nothing. The loop reads the schema
    instead: the refusal names the tool, each argument absent from the call
    and its schema description -- the fix, in one line -- and still fires
    the started/finished pair, so the next call can be correct. Only
    ``required`` properties are enforced -- an optional argument stays
    optional, and a schema without ``required`` checks nothing.
    """
    required = tool.parameters.get("required")
    if not isinstance(required, (list, tuple)):
        return None
    properties = tool.parameters.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    missing = [name for name in required if isinstance(name, str) and name not in arguments]
    if not missing:
        return None
    named = []
    for name in missing:
        prop = properties.get(name)
        described = prop.get("description") if isinstance(prop, Mapping) else None
        named.append(f"{name} — {described}" if described else name)
    return f"(error: {tool.name} needs {' and '.join(named)})"


def _unknown_argument(tool: Tool, arguments: Mapping[str, Any]) -> str | None:
    """Why the loop refuses a call carrying an argument outside the tool's
    schema, or ``None`` when every key is one of its ``properties``.

    A tool reads the keys it knows and ignores the rest, so a key the model
    invented -- ``dry_run`` for ``run_command`` -- ran the call as if it had
    not been sent. A declared alias was mapped onto its canonical name
    first (``_with_aliases``), so it never reaches this check as an invented
    key. The refusal names the key; the schema is already in the model's
    context, so it is the fix and no list of the real arguments rides along.
    A schema without ``properties`` names nothing to check against and the
    call goes on as it did."""
    properties = tool.parameters.get("properties")
    if not isinstance(properties, Mapping):
        return None
    unknown = [name for name in arguments if name not in properties]
    if not unknown:
        return None
    return f"(error: {tool.name} does not take {' and '.join(unknown)} — its schema lists the arguments)"


def _json_type_name(value: Any) -> str:
    """The JSON type name of a parsed argument value (``json.loads`` can
    only produce these seven)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _invalid_argument_type(tool: Tool, arguments: Mapping[str, Any]) -> str | None:
    """Why the loop refuses a call whose argument value contradicts the type
    its schema property declares, or ``None`` when every supplied argument
    matches.

    The key checks only read property *names*: once a key passes, whatever
    the model put in it reaches the tool as-is, and a truthy string for a
    schema-typed boolean (``"false"`` for ``run_command.background``) runs
    the opposite of what was asked. The loop reads each declared ``type``
    (a string or a list of strings) and checks the parsed JSON value against
    it before the tool runs; a mismatch is a readable refusal naming the
    argument, the declared type and the JSON type received, on the same
    refusal path as the key checks. A property without ``type``, or a schema
    without ``properties``, checks nothing -- earlier behavior is kept."""
    properties = tool.parameters.get("properties")
    if not isinstance(properties, Mapping):
        return None
    for name, value in arguments.items():
        prop = properties.get(name)
        if not isinstance(prop, Mapping):
            continue
        declared = prop.get("type")
        if isinstance(declared, str):
            declared = [declared]
        if not isinstance(declared, (list, tuple)):
            continue
        got = _json_type_name(value)
        # ``number`` accepts integers too; every other declared name matches
        # its exact JSON type. An unrecognized declared name checks nothing.
        if any(got == t or (t == "number" and got == "integer") for t in declared):
            continue
        return (
            f"(error: {tool.name} {name} must be a "
            f"{' or '.join(t for t in declared if isinstance(t, str))} — got {got})"
        )
    return None


def _with_aliases(tool: Tool, arguments: dict[str, Any]) -> dict[str, Any]:
    """``arguments`` with every alias the tool declares mapped onto its
    canonical name, in call order.

    ``aliases`` (``Tool``) names the keys a model's prior sends instead of
    the schema's: ``run_command`` takes ``work_path``, ``workdir`` and
    ``pwd`` for ``cwd``. The
    mapping runs before the schema checks, so an alias is neither an unknown
    key nor a second name the checks must know, and everything downstream --
    ``run()``, the rule hooks, the review, the gate preview -- reads the
    canonical name. Given both names, the canonical value wins and the alias
    is dropped. A tool that declares nothing, or whose call carries none of
    its aliases, gets its dictionary back untouched."""
    aliases = getattr(tool, "aliases", {})
    if not aliases or not any(name in aliases for name in arguments):
        return arguments
    resolved: dict[str, Any] = {}
    for name, value in arguments.items():
        canonical = aliases.get(name, name)
        if canonical in resolved and canonical != name:
            continue
        resolved[canonical] = value
    return resolved


#: Result prefixes that carry no information for a turn guard: the shared
#: refusal and failure wrappers (including the auto-review denied, escalated
#: and unavailable results), plus the legacy bare timeout and refusal markers.
#: A real timeout result's trailing ``(timed out after ...)`` note is stripped
#: by ``parse_exit_header``, so it classifies through the exit header instead.
_NO_INFO_PREFIXES = (*TOOL_REFUSAL_PREFIXES, "(timed out", "(refused")

#: Whole results that carry no information: no matches or no output at all.
_NO_INFO_RESULTS = ("(no matches)", "(no output)")

#: Tool-side rejections and failures: no new information. A model that
#: misnames a tool or sends bad arguments is stuck on the tool surface, and
#: the loop counts a round of only these as no progress like any other
#: empty round: a free model answered one refusal with five identical ones,
#: and the guard never saw a streak.
_NEUTRAL_PREFIXES = ("(invalid arguments", "(unknown tool", "(error:")

#: The digest line a repeat read answers with: the call cost nothing and
#: taught the model nothing new. It neither counts as progress nor as a
#: repeated call.
_UNCHANGED_PREFIX = "(unchanged since your earlier read"

#: How many unchanged-digest reads of the same call are exempt from the
#: repeat record before they count again: re-orienting a few times is not
#: a stall, a hundred re-reads of the same file is.
_UNCHANGED_EXEMPT = 3


def _no_info(text: str) -> bool:
    """Whether the already-stripped ``result`` tells a turn guard nothing new.

    Empty text, the loop's own refusal and failure markers -- the shared
    ``TOOL_REFUSAL_PREFIXES`` plus a timeout or legacy refusal -- and a command
    that ran to completion with no output (``run_command``'s ``exit 0`` header,
    with or without the timeout-cap notice and the `` (in <path>)`` suffix,
    and the bare legacy form) are all no-ops: another round repeating them has
    learned nothing.
    """
    if not text or text in _NO_INFO_RESULTS or text.startswith(_NO_INFO_PREFIXES):
        return True
    exit_code, output = parse_exit_header(text)
    return exit_code == 0 and not output


def _neutral(text: str) -> bool:
    """Whether the already-stripped ``result`` is a tool-side rejection or
    failure: invalid arguments, an unknown tool, or a tool error."""
    return text.startswith(_NEUTRAL_PREFIXES)


def _replayable(reply: Message) -> Message:
    """A reply safe to replay: every tool call carries JSON-object arguments.

    ``_resolve`` refuses a call whose arguments are not a JSON object, but the
    assistant message itself would otherwise land in the ledger verbatim and
    the provider converters reject the malformed text on the next model call.
    Such a call lands with empty arguments instead: the tool_use/tool_result
    pairing stays intact and the ledger stays replayable.
    """
    calls = []
    for call in reply.tool_calls:
        try:
            ok = isinstance(json.loads(call.arguments), dict)
        except ValueError:
            ok = False
        calls.append(call if ok else msgspec.structs.replace(call, arguments="{}"))
    if calls == list(reply.tool_calls):
        return reply
    return msgspec.structs.replace(reply, tool_calls=tuple(calls))


def _failed_exit(text: str) -> bool:
    """Whether the already-stripped ``result`` is a command run that exited
    non-zero with no output beyond its exit header.

    The header may carry the timeout-cap notice before the exit line and the
    `` (in <path>)`` suffix after it. A failed command that printed something
    taught the turn something: its new output is progress even though the
    exit was non-zero.
    """
    exit_code, output = parse_exit_header(text)
    return exit_code is not None and exit_code != 0 and not output


#: Programs that check work rather than produce it. A round counts as a
#: verification round only when every segment runs one of these (or changes
#: directory) and at least one runs a check.
_CHECK_PROGRAMS = frozenset(
    {"pytest", "ruff", "mypy", "pyright", "lint-imports", "eslint", "tsc", "xmllint"}
)
_NAVIGATION = frozenset({"cd", "pushd", "popd"})
_PYTHON = re.compile(r"python(?:\d+(?:\.\d+)*)?")
_CHECK_MODULES = frozenset({"pytest", "ruff", "mypy", "pyright"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")

#: Prefix options that take the following word as their value.
_ENV_VALUED = frozenset({"-u", "--unset", "-C", "--chdir"})
_SUDO_VALUED = frozenset(
    {
        "-u",
        "--user",
        "-g",
        "--group",
        "-C",
        "--chdir",
        "-p",
        "--prompt",
        "-r",
        "--role",
        "-t",
        "--type",
        "-U",
        "--other-user",
        "-T",
        "--command-timeout",
        "-D",
        "-h",
        "--host",
    }
)
_UV_RUN_VALUED = frozenset(
    {
        "--with",
        "--with-editable",
        "--with-requirements",
        "--extra",
        "--group",
        "--python",
        "-p",
        "--directory",
        "--project",
        "--package",
        "--env-file",
        "--index",
        "--default-index",
        "--index-url",
        "--extra-index-url",
        "--find-links",
        "-f",
        "--index-strategy",
        "--keyring-provider",
        "--resolution",
        "--prerelease",
        "--exclude-newer",
        "--backend",
        "--link-mode",
        "--config-file",
    }
)


def _program(word: str) -> str:
    """The executable a word names: basename, ``.exe`` dropped, casefolded."""
    return word.replace("\\", "/").rsplit("/", 1)[-1].casefold().removesuffix(".exe")


def _skip_options(
    words: list[str], index: int, valued: frozenset[str], *, assignments: bool = False
) -> int:
    """The index of the first word after leading options, ``--``, and (with
    ``assignments``) ``NAME=value`` assignments; a valued option takes the
    next word with it."""
    while index < len(words):
        word = words[index]
        if word == "--":
            return index + 1
        if assignments and _ASSIGNMENT.match(word):
            index += 1
            continue
        if not word.startswith("-") or word == "-":
            return index
        index += 1
        if "=" not in word and word in valued and index < len(words):
            index += 1
    return index


def _command_words(words: list[str]) -> list[str]:
    """``words`` from the wrapped command word on, with leading assignments
    and ``env``, ``sudo`` and ``uv run`` prefixes (and their options) removed."""
    index = 0
    while index < len(words):
        word = words[index]
        if _ASSIGNMENT.match(word):
            index += 1
        elif _program(word) == "env":
            index = _skip_options(words, index + 1, _ENV_VALUED, assignments=True)
        elif _program(word) == "sudo":
            index = _skip_options(words, index + 1, _SUDO_VALUED, assignments=True)
        elif (
            _program(word) == "uv"
            and index + 1 < len(words)
            and words[index + 1] == "run"
        ):
            index = _skip_options(words, index + 2, _UV_RUN_VALUED)
        else:
            return words[index:]
    return []


def _python_check(words: list[str]) -> bool:
    """Whether a python invocation's options select a check module via ``-m``."""
    for index, word in enumerate(words):
        if word == "-m":
            return index + 1 < len(words) and words[index + 1] in _CHECK_MODULES
        if word == "-c" or (
            word.startswith("-") and not word.startswith("--") and "c" in word[1:]
        ):
            return False
    return False


def _words(text: str) -> list[str]:
    """``text`` split into words; a truncated or unbalanced quote falls back
    to whitespace words so a long check still reads its program position."""
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _segment_kind(text: str) -> str:
    """``"check"`` for a segment that runs a checker, ``"navigation"`` for a
    directory change, and ``"other"`` for everything else."""
    words = _command_words(_words(text))
    if not words:
        return "other"
    program = _program(words[0])
    if program in _NAVIGATION:
        return "navigation"
    if program in _CHECK_PROGRAMS:
        return "check"
    if _PYTHON.fullmatch(program):
        return "check" if _python_check(words[1:]) else "other"
    if program == "node":
        return "check" if "--check" in words[1:] else "other"
    return "other"


def _verifies(command: str) -> bool:
    """Whether a command line is verification only: every segment runs a
    checker or changes directory, and at least one runs a checker."""
    kinds = [
        _segment_kind(segment.text)
        for segment in segments(command, shell=shell_name())
    ]
    return "check" in kinds and all(kind in ("check", "navigation") for kind in kinds)


#: A final reply is judged by its shape, not its wording: one short line with
#: no markdown. Anything longer is asked for again once.
_FINAL_ANSWER_MAX_CHARS = 200
_FINAL_ANSWER_MARKS = ("**", "__", "```", "`")


def _final_answer_problem(text: str) -> str | None:
    """Why ``text`` is not a bare final answer, or ``None`` when it is.

    An empty reply is the incomplete guard's business, not this one. Otherwise
    the reply is a problem when it spans lines, runs long, carries markdown
    emphasis or code, or opens like a list or heading.
    """
    stripped = text.strip()
    if not stripped:
        return None
    lines = [line for line in stripped.splitlines() if line.strip()]
    if len(lines) > 1:
        return "multiline"
    line = lines[0]
    if len(line) > _FINAL_ANSWER_MAX_CHARS:
        return "too_long"
    if any(mark in line for mark in _FINAL_ANSWER_MARKS):
        return "markdown"
    if line.startswith(("#", "-", "*", ">")) or (
        line[:1].isdigit() and ". " in line[:4]
    ):
        return "list"
    return None


def _guard_detail(verdict: TurnVerdict, snapshot: TurnSnapshot) -> Mapping[str, Any]:
    """The GUARD event's detail: the applied verdict and the snapshot's counts."""
    detail: dict[str, Any] = {
        "action": verdict.action,
        "reason": verdict.reason,
        "rounds": snapshot.rounds,
        "model_calls": snapshot.model_calls,
        "tool_calls": snapshot.tool_calls,
        "elapsed_seconds": round(snapshot.elapsed_seconds, 3),
        "no_progress_streak": snapshot.no_progress_streak,
        "max_repeat": snapshot.max_repeat,
        "input_tokens": snapshot.input_tokens,
        "output_tokens": snapshot.output_tokens,
    }
    if snapshot.cache_read_input_tokens or snapshot.cache_creation_input_tokens:
        detail["cache_read_input_tokens"] = snapshot.cache_read_input_tokens
        detail["cache_creation_input_tokens"] = snapshot.cache_creation_input_tokens
    return detail


def _finished_detail(reply: Message, spec: ModelSpec) -> dict[str, Any]:
    """One committed call's finish detail: the reply, the model it ran on,
    plus its token accounting when the provider reported any. A reply still
    marked ``length`` (an exhausted continuation chain, or a continuation the
    configuration disabled) carries ``truncated`` so consumers can tell."""
    detail: dict[str, Any] = {"reply": reply.text, "model": spec.id}
    if reply.finish_reason == "length":
        detail["truncated"] = True
    if reply.usage:
        detail["input_tokens"] = usage_prompt_tokens(reply.usage)
        detail["output_tokens"] = int(reply.usage.get("output_tokens", 0))
        read = reply.usage.get(
            CACHE_READ_INPUT_TOKENS, reply.usage.get(CACHED_INPUT_TOKENS)
        )
        if read is not None:
            detail["cache_read_input_tokens"] = int(read)
        creation = reply.usage.get(CACHE_CREATION_INPUT_TOKENS)
        if creation is not None:
            detail["cache_creation_input_tokens"] = int(creation)
    return detail


def _cache_keyed_spec(session: Session, spec: ModelSpec) -> ModelSpec:
    """Give an enabled prompt-cache policy the session's stable cache key when
    it has none, so every call in one session routes to the same cache."""
    policy = spec.cache
    if policy is None or not policy.enabled or policy.key:
        return spec
    return msgspec.structs.replace(
        spec, cache=msgspec.structs.replace(policy, key=session.id)
    )


def _turn_trace(session: Session, turn: int) -> tracing.Trace:
    """The causal chain for one turn: the session, its turn number and a
    fresh token, so a fresh session at the same turn count -- or a later turn
    whose label repeats after compaction -- never reuses the trace id."""
    return tracing.Trace(
        f"{session.id}:turn-{turn}:{uuid.uuid4().hex}", "agent.loop"
    )


def _length_cut(reply: Message) -> bool:
    """Whether a tool-less reply was cut at the output limit after writing a
    body: the prefix of an answer, not an answer."""
    return (
        not reply.tool_calls
        and bool(reply.text.strip())
        and reply.finish_reason == "length"
    )


def _incomplete(reply: Message, reasoning: str) -> str | None:
    """Why ``reply`` cannot end the turn, or ``None`` when it can.

    A reply carrying tool calls continues the turn normally. A tool-less
    reply with no body -- whatever its finish reason -- produced nothing to
    commit. A tool-less reply whose body, or the thinking streamed beside the
    same call, carries a tool-call template lost its call to the text
    channel: the structured ``tool_calls`` stayed empty, so the narration
    would otherwise be mistaken for the final answer. Any other reply is a
    usable answer.
    """
    if reply.tool_calls:
        return None
    if not reply.text.strip():
        return "empty_reply"
    if any(
        marker in reply.text or marker in (reply.reasoning or reasoning)
        for marker in _UNPARSED_MARKERS
    ):
        return "unparsed_tool_call"
    if _degenerate(reply.text):
        return "degenerate_reply"
    return None


def _classified(reply: Message, reasoning: str) -> tuple[str | None, Message]:
    """The reply's unusable reason, and the reply itself.

    The ``length`` truncation that left no body keeps its own reason. A lost
    call whose template carries every parameter is restored to structured
    calls and returned as usable: the work behind it runs instead of being
    thrown away behind a corrective retry. Every other verdict passes
    through.
    """
    reason = _incomplete(reply, reasoning)
    if reason == "empty_reply" and reply.finish_reason == "length":
        reason = "truncated_empty"
    if reason == "unparsed_tool_call":
        restored = _restored_calls(reply.text, reply.reasoning or reasoning)
        if restored:
            reply = msgspec.structs.replace(
                reply, content="", tool_calls=tuple(restored)
            )
            reason = None
    return reason, reply


def _degenerate(text: str) -> bool:
    """Whether a reply body collapsed into repeating lines.

    Junk generation prints one line four times or more -- the observed
    failure burned a full output budget repeating one ``echo`` line. Four
    or more identical non-empty lines cannot be an answer.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 4:
        return False
    return max(Counter(lines).values()) >= 4


def _restored_calls(text: str, reasoning: str) -> list[ToolCall]:
    """The structured calls inside a leaked tool-call template, if any.

    Three template families leak when the provider emits channel markup as
    text instead of structured ``tool_calls`` entries. A ``to=<tool>`` marker
    followed by complete ``<rfl:parameter name="...">value</rfl:parameter>``
    blocks is the first: one call, each block one argument, verbatim. The
    second wraps each call in ``<tool_call>name<arg_key>k</arg_key>
    <arg_value>v</arg_value></tool_call>`` and a reply may carry several. The
    third wraps each call in ``<call><function=name>`` with one
    ``<parameter=k>v</parameter>`` per argument; its values are padded with
    spacing, so they are trimmed. An unterminated call restores nothing -- a
    half-received command is worse than the corrective retry.
    """
    blob = f"{text}\n{reasoning}"
    restored: list[ToolCall] = []
    for call in re.finditer(
        r"<tool_call>\s*([A-Za-z_][A-Za-z0-9_]*)(.*?)</tool_call>", blob, re.DOTALL
    ):
        params = re.findall(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
            call.group(2),
            re.DOTALL,
        )
        if params:
            arguments = json.dumps({key.strip(): value for key, value in params})
            restored.append(
                ToolCall(
                    id=f"restored-{digest(arguments)[:8]}",
                    name=call.group(1),
                    arguments=arguments,
                )
            )
    if restored:
        return restored
    for call in re.finditer(
        r"<call>\s*<function=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</function>\s*</call>",
        blob,
        re.DOTALL,
    ):
        params = re.findall(
            r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</parameter>",
            call.group(2),
            re.DOTALL,
        )
        arguments = json.dumps({key: value.strip() for key, value in params})
        restored.append(
            ToolCall(
                id=f"restored-{digest(arguments)[:8]}",
                name=call.group(1),
                arguments=arguments,
            )
        )
    if restored:
        return restored
    markers = list(re.finditer(r"to=([A-Za-z_][A-Za-z0-9_]*)", blob))
    for index, marker in enumerate(markers):
        window = blob[marker.end() : markers[index + 1].start() if index + 1 < len(markers) else len(blob)]
        params = re.findall(
            r'<rfl:parameter name="([^"]+)">(.*?)</rfl:parameter>', window, re.DOTALL
        )
        if params:
            arguments = json.dumps(dict(params))
            restored.append(
                ToolCall(
                    id=f"restored-{digest(arguments)[:8]}",
                    name=marker.group(1),
                    arguments=arguments,
                )
            )
    return restored


@dataclass(frozen=True, slots=True)
class _Plan:
    """One approved call, staged by the resolution phase for the execution
    phase: the call itself for events and the ledger, the tool, the parsed
    arguments."""

    call: ToolCall
    tool: Tool
    arguments: dict[str, Any]


class _Batch:
    """One round's in-flight ledger state, shared between ``run_turn`` and the
    repair pass in its ``finally``. While a round runs, ``calls`` is the batch
    in call order and ``results`` holds one slot per call in that same order
    -- phase-1 refusals, dropped-call markers and executed results alike; once
    the round's ledger lands, both empty out, so the repair has nothing to
    recover. A plain list is safe: trio tasks are single-threaded, so no
    result write overlaps the repair.
    """

    def __init__(self) -> None:
        self.calls: tuple[ToolCall, ...] = ()
        self.results: list[str | None] = []


class LoopConfig(Section, frozen=True):
    """The ``agent-loop`` section: how far one turn runs, and what it may do unasked.

    ``max_rounds`` bounds the tool rounds of one turn (default 40, at least
    1); a reply that still wants tools at the limit gets one closing round
    without them. ``permissions`` maps a tool name to ``"allow"``, ``"ask"``
    or ``"deny"``: a tool with no entry behaves as ``"allow"`` when
    read-only, as ``"ask"`` otherwise. ``allow`` and ``deny`` hold the
    shell-command rules for tools that run one, each a bare string or a
    ``command``/``path`` table (see ``CommandRule``): the compound command
    splits on the shell's separator row, quote-aware, every subcommand must
    match an allow rule in its own directory, and any deny match refuses --
    deny first, even under an ``allow`` policy. Under PowerShell a
    subcommand also matches in its invoked view -- any leading call or
    dot-source operator and the first token's quotes stripped -- and every
    rule matches case-insensitively, as PowerShell cmdlets and parameters
    are; bash matches as written, case-sensitively. ``builtin_rules``
    (default true) adds the built-in read-only inspection set to the allow
    side; false leaves only the configured rules. The rules sit before the
    review
    -- an allow rule is the approval, a deny refuses without a reviewer
    round-trip -- and are convenience, not a security boundary: the built-in
    set admits ``pylint --init-hook`` the way ``sed -n:*`` already could, so
    the boundary is the review and the gate. ``strict_final_answer``
    (default false) makes the loop ask once for a bare one-line answer when
    the final reply arrives wrapped in prose or markdown. ``reply_retries``
    (default 2, at least 0) bounds the corrective calls one attempt pair may
    spend on an unusable tool-less reply -- no body, a ``length`` truncation
    with nothing to show, a leaked tool-call template, or degenerate
    repetition; every committed round re-arms the budget, and ``0`` closes on
    the marker at the first such reply. ``length_continuations`` (default 2,
    at least 0) bounds the continuation calls one attempt pair may spend on a
    tool-less reply cut at the output limit (``finish_reason="length"``) with
    a non-empty body: the partial text is kept, the next call carries it as
    the assistant turn and a call-time-only continuation prompt, and the
    continuation's text is joined onto it until a reply ends on another finish
    reason, comes back unusable, or the budget is spent -- then the joined
    text lands with an explicit length-limit marker and the truncated state
    kept. Every committed round re-arms the budget, and ``0`` disables
    continuation. ``finish_retries`` (default 1, at least 0) bounds the
    corrective calls the final-answer gate
    (``FinishSpec.review_finish``) may spend on rejected tool-less replies:
    a rejection never lands, and the model is asked again with the gate's
    text; every committed round re-arms the budget, and ``0`` disables the
    gate. The capilogue's closing reply is offered with ``closing=True`` and
    spends nothing from this budget -- a rejection closes the turn on its
    marker, and ``0`` skips the closing consultation too.
    ``tool_result_chars`` (default 16000, at least 0) clips one tool result
    into the ledger, keeping its head and tail around a marker that names
    the dropped count; ``0`` disables it. ``rate_limit_retries`` (default 4,
    at least 0) bounds the waits one model call makes after a rate limit,
    each a doubling delay that starts at ``rate_limit_base_seconds``
    (default 2, at least 0) and never exceeds 60 seconds; ``0`` retries
    disables the waits. ``call_timeout_seconds`` (default 0, at least 0)
    bounds one model call end to end, streaming included: ``0`` disables the
    wall. The provider's own timeout is a request/read timeout, and a stream
    that keeps producing chunks never trips it; this wall cancels the call and
    aborts the turn with a ``timeout`` provider failure instead.
    ``call_timeout_retries`` (default 0, at least 0) makes a cut call start
    over, each attempt bounded by the same wall, one ``RETRY`` event per retry;
    ``0`` aborts at the first timeout. ``reply_tool_calls`` (default 32, at least 1) caps
    the tool calls one reply may carry, since the round budget bounds
    rounds, not calls: a call past the cap does not run -- its result text
    says so, and the next model call carries one line asking for a
    re-plan. An exact repeat of an earlier call in the same reply, same
    name and arguments, never runs again either, whatever the cap: it
    reuses that call's result with a note naming it. The reuse is not
    configurable -- mechanical containment, like the tools' digest guard.
    ``tools_exclude`` names tools the profile removes from the aggregated
    toolset (default empty): a name the aggregation does not carry is
    ignored, and a call to an excluded tool in the ledger answers as an
    unknown tool. Exclusion hides the tool from the model; another tool's
    internal use of it is untouched -- ``run_command`` keeps serving reads
    through its own file tools whatever the model is shown. ``tool_guidance``
    (default true) controls the ``# tool guidance`` fragment; contributors
    receive the effective tool names after ``tools_exclude``, so guidance for
    an excluded tool is left out and no heading appears when no line survives.
    False leaves the contributed lines out entirely.
    """

    max_rounds: Annotated[int, msgspec.Meta(ge=1)] = 40
    tools_exclude: tuple[str, ...] = ()
    tool_guidance: bool = True
    permissions: dict[str, Literal["allow", "ask", "deny"]] = msgspec.field(default_factory=dict)
    allow: list[str | CommandRule] = msgspec.field(default_factory=list)
    deny: list[str | CommandRule] = msgspec.field(default_factory=list)
    builtin_rules: bool = True
    strict_final_answer: bool = False
    reply_retries: Annotated[int, msgspec.Meta(ge=0)] = 2
    length_continuations: Annotated[int, msgspec.Meta(ge=0)] = 2
    finish_retries: Annotated[int, msgspec.Meta(ge=0)] = 1
    tool_result_chars: Annotated[int, msgspec.Meta(ge=0)] = _TOOL_RESULT_CHARS
    rate_limit_retries: Annotated[int, msgspec.Meta(ge=0)] = _RATE_LIMIT_RETRIES
    rate_limit_base_seconds: Annotated[float, msgspec.Meta(ge=0)] = _RATE_LIMIT_BASE_SECONDS
    call_timeout_seconds: Annotated[float, msgspec.Meta(ge=0)] = 0.0
    call_timeout_retries: Annotated[int, msgspec.Meta(ge=0)] = 0
    reply_tool_calls: Annotated[int, msgspec.Meta(ge=1)] = _REPLY_TOOL_CAP


def _check_registered(message: object) -> None:
    """Refuse a history registration that would corrupt or mislabel the ledger.

    A registered message is conversation input, so it must be a user-role text
    message with no tool plumbing -- an assistant tool-call or a tool reply
    without its pair breaks the wire shape every provider expects. Human
    provenance is refused too: text a plugin contributes is not the operator's
    own words, and the transcript must keep that distinction. A violation is a
    broken implementation, loud like every other contributor failure.
    """
    if not isinstance(message, Message):
        raise ValueError("history_messages registered a value that is not a message")
    if message.role != "user" or message.tool_calls or message.tool_call_id is not None:
        raise ValueError(
            "history_messages registers user-role text messages only; "
            f"got role {message.role!r} with tool plumbing"
        )
    if not isinstance(message.content, str) or not message.text.strip():
        raise ValueError("history_messages registers non-empty text content")
    if message.provenance == Provenance.HUMAN:
        raise ValueError(
            "history_messages may not register human-provenance text; "
            "build the message with Message.context()"
        )


def _parsed_arguments(call: ToolCall) -> dict[str, Any]:
    """The call's arguments as a mapping, empty when they do not parse."""
    try:
        parsed = json.loads(call.arguments)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class AgentLoop(Plugin, Loop):
    """Provides ``Loop`` as ``"simple"``: events, model calls, tool rounds.

    The turn is one causal chain: the trace pushed around the body makes every
    event -- and anything the provider emits -- join one flow. The loop does
    no I/O; reading the user and printing replies belong to the driver.

    The driver owns the model: every turn names the ``Model`` adapter to call
    and the resolved ``ModelSpec`` to hand it, so a session can switch
    adapters without being reassembled. The loop stores neither.

    Its ``agent-loop`` section is ``LoopConfig``, whose docstring says what
    each field does: the round budget, the excluded tool names and the tool
    guidance switch, the per-tool permission policies, the
    shell-command rules and their built-in inspection set, the strict final
    answer, the ledger clip, the rate-limit waits and the per-reply tool-call
    cap. Rule hooks
    (``CommandRuleSpec``) answer between the static rules and the review,
    for the commands a plugin knows. When a
    ``review_tool`` implementation is assembled, every non-read-only call is
    reviewed before the gate: an ``allow`` verdict is the approval, so the
    operator prompt is skipped; a ``deny`` verdict becomes the call's result
    text; an ``ask`` verdict re-consults the operator with the reviewer's
    reason, whatever the policy -- no gate attached, the call refuses; no
    verdict at all (no reviewer, a declining one) falls through to the normal
    gate, and a failed review reports and falls through the same way --
    review is fail-open, it never approves for the operator. When a
    ``review_finish`` implementation is assembled, every tool-less reply is
    offered to it before committing: a non-empty correction keeps the reply
    out of the ledger and asks again, bounded by ``finish_retries``; a failed
    review reports an ``ERROR`` with category ``finish_gate`` and accepts.
    The capilogue's close is offered too, with ``closing=True``, an empty or
    unusable reply included: a correction rejects the close -- the reply does
    not land, the turn's marker does -- and no repair round follows.
    """

    provides = ((Loop, "simple"), (Toolset, "simple"))
    config_spec = LoopConfig
    resource_files = ("resources/*.yaml",)

    def __init__(self) -> None:
        self._max_rounds = 40
        self._tools_exclude: frozenset[str] = frozenset()
        self._tool_guidance = True
        self._permissions: dict[str, str] = {}
        self._root: Path | None = None
        self._shell: str | None = None
        self._allows: tuple[CommandRule, ...] = ()
        self._denies: tuple[CommandRule, ...] = ()
        self._builtin_rules = True
        self._strict_final_answer = False
        self._reply_retries = 2
        self._length_continuations = 2
        self._finish_retries = 1
        self._tool_result_chars = _TOOL_RESULT_CHARS
        self._rate_limit_retries = _RATE_LIMIT_RETRIES
        self._rate_limit_base = _RATE_LIMIT_BASE_SECONDS
        self._call_timeout = 0.0
        self._call_timeout_retries = 0
        self._reply_tool_calls = _REPLY_TOOL_CAP
        #: The resource projection registered for this assembly, if any.
        self._projection: AgentProjection | None = None
        #: The catalog resource projection (Model/Provider/Profile/Command).
        self._catalog: CatalogProjection | None = None
        #: Tools the operator approved with ``always`` in this process,
        #: keyed by session and tool name.
        self._always: set[tuple[str, str]] = set()

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Loop, "simple", self)
        # The effective toolset is the loop's own: a listing that goes through
        # the tool hook alone would name the tools the profile excluded.
        ctx.provide(Toolset, "simple", self)
        # The turn-guard extension point is the loop's own: registration is
        # re-entrant, so a guard plugin declaring it too is harmless, and a
        # turn with no guard calls a hook with zero implementations.
        ctx.register_hookspecs(TurnSpec)
        ctx.register_hookspecs(CommandRuleSpec)
        ctx.register_hookspecs(ToolGuidanceSpec)
        ctx.register_hookspecs(HistorySpec)
        ctx.register_hookspecs(FinishSpec)
        cfg = ctx.config(LoopConfig)
        self._max_rounds = cfg.max_rounds
        self._tools_exclude = frozenset(cfg.tools_exclude)
        self._tool_guidance = cfg.tool_guidance
        self._permissions = dict(cfg.permissions)
        root = getattr(ctx, "root", None)
        self._root = Path(root) if root is not None else None
        self._shell = shell_name()
        self._allows = _rules(cfg.allow)
        self._denies = _rules(cfg.deny)
        self._builtin_rules = cfg.builtin_rules
        self._strict_final_answer = cfg.strict_final_answer
        self._reply_retries = cfg.reply_retries
        self._length_continuations = cfg.length_continuations
        self._finish_retries = cfg.finish_retries
        self._tool_result_chars = cfg.tool_result_chars
        self._rate_limit_retries = cfg.rate_limit_retries
        self._rate_limit_base = cfg.rate_limit_base_seconds
        self._call_timeout = cfg.call_timeout_seconds
        self._call_timeout_retries = cfg.call_timeout_retries
        self._reply_tool_calls = cfg.reply_tool_calls
        self._always = set()
        owner = ctx.plugin or "agent-loop"
        projection = AgentProjection(ctx, owner)
        for kind, controller in projection.controllers().items():
            ctx.register_resource_controller(kind, controller)
        self._projection = projection
        catalog = CatalogProjection(ctx, owner)
        for kind, controller in catalog.controllers().items():
            ctx.register_resource_controller(kind, controller)
        self._catalog = catalog

        async def clear_deleted_session(event: Event) -> None:
            session_id = str((event.detail or {}).get("id", "") or "")
            if session_id:
                projection.reset_session(session_id)

        async def clear_deleted_resource(event: Event) -> None:
            detail = event.detail or {}
            namespace = str(detail.get("namespace", "") or "")
            kind = str(detail.get("kind", "") or "")
            projected = {
                projection.kind[name]
                for name in (
                    "Turn",
                    "Approval",
                    "ToolCall",
                    "Change",
                    "SessionUsage",
                    "UsageRecord",
                )
            }
            if namespace and kind in projected:
                projection.reset_session(namespace)

        with contextlib.suppress(Exception):
            ctx.subscribe(
                clear_deleted_session,
                kinds=("sessions.deleted",),
                name="agent-projection-cleanup",
            )
            ctx.subscribe(
                clear_deleted_resource,
                kinds=(EventKind.RESOURCE_DELETED,),
                name="agent-projection-resource-cleanup",
            )

        async def project_catalog() -> None:
            while ctx.try_select(ResourceFront, "ui") is None:
                await anyio.sleep(0.02)
            with contextlib.suppress(Exception):
                await catalog.sync()

        coro = project_catalog()
        try:
            ctx.task(coro)
        except Exception:
            coro.close()

    @property
    def finish_retries(self) -> int:
        """The finish-gate budget; a scenario plugin that spends it reads this."""
        return self._finish_retries

    @property
    def strict_final_answer(self) -> bool:
        """Whether a wrapped final answer earns a bare-value correction."""
        return self._strict_final_answer

    def tool_policy(self, name: str, tool: Tool) -> str:
        """The permission policy for one tool, with the read-only default.

        The same rule ``_resolve`` applies: an explicit ``permissions`` entry
        wins, and a tool with none is ``allow`` when read-only, ``ask``
        otherwise. Public because a scenario plugin's reviewer needs the same
        policy for the tools it may show itself.
        """
        policy = self._permissions.get(name)
        return policy if policy is not None else ("allow" if tool.read_only else "ask")

    def command_verdict(
        self, command: str, cwd: Path | None = None, *, root: Path | None = None
    ) -> tuple[str, str] | None:
        """Public read-only view of the static shell-command rules.

        A scenario plugin's reviewer consults the same rules the loop applies
        to a tool call, so a check command is approved -- or refused -- by the
        deployment's table, not by the reviewer's own reading. ``cwd`` is the
        directory the command runs in and ``root`` the project base a relative
        ``path`` scope resolves against; both default to the assembly root,
        then the process working directory.
        """
        base = (
            Path(root)
            if root is not None
            else (
                Path(cwd)
                if cwd is not None
                else (self._root if self._root is not None else Path.cwd())
            )
        )
        directory = Path(cwd) if cwd is not None else base
        return self._command_verdict(command, cwd=directory, root=base)

    async def seed_usage(self, session: Session) -> None:
        """Seed the session's usage projection from its stored transcript.

        The driver calls this on session activation, before the context
        window is set, so a resumed session's totals, call numbering and
        headroom continue from the messages it was loaded with.
        """
        projection = self._projection
        if projection is None:
            return
        await projection.seed_usage(session)

    def set_usage_context(
        self, session_id: str, context_window: int | None
    ) -> None:
        """Record the selected model's context window on the session usage.

        The driver calls this when a model selection changes or a session is
        activated; ``None``/0 means the model declares no window.
        """
        projection = self._projection
        if projection is None:
            return
        window = 0 if context_window is None else max(0, int(context_window))
        projection.set_usage_context(session_id, window)

    def _usage_context_window(
        self,
        ctx: Context,
        session: Session,
        spec: ModelSpec,
        explicit: int | None,
    ) -> int:
        """The context window for this turn: explicit argument, else the
        projected ``Model`` resource's ``spec.meta.context_window``."""
        if explicit is not None:
            return max(0, int(explicit))
        resources = getattr(ctx, "resources", None)
        catalog = getattr(self, "_catalog", None)
        if resources is None or catalog is None:
            return 0
        model_kind = catalog.kind.get("Model")
        if not model_kind:
            return 0
        try:
            rows, _ = resources.list(model_kind, namespace="")
        except Exception:
            return 0
        candidate = None
        if session.model:
            candidate = next(
                (row for row in rows if row.metadata.name == session.model), None
            )
        if candidate is None and spec.id:
            matches = [
                row
                for row in rows
                if str(row.spec.get("wire_id", "")) == spec.id
            ]
            if len(matches) == 1:
                candidate = matches[0]
        if candidate is None:
            return 0
        meta = candidate.spec.get("meta")
        if not isinstance(meta, Mapping):
            return 0
        value = meta.get("context_window")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return 0

    async def run_turn(
        self,
        ctx: Context,
        session: Session,
        *,
        model: Model,
        spec: ModelSpec,
        context_window: int | None = None,
    ) -> None:
        """One turn: model calls and tool rounds until a plain reply.

        ``model`` is the adapter the driver selected; ``spec`` is the resolved
        call handed to it -- both are per-turn, never stored. The provider
        sees the spec carrying the turn's system prompt, joined from the
        ``system_context`` contributors; the driver's spec is left untouched
        when they contribute nothing.

        The turn exits with a balanced ledger -- every assistant tool_calls
        segment has its tool replies -- so the next provider call never sees
        dangling tool_use. A round's tool messages land in call order even
        though approved calls execute concurrently. The round limit answers
        the hanging calls with ``(round limit reached)`` and then runs one
        capilogue round -- a corrective prompt and a final tool-less call
        whose reply is the turn's; an interrupted turn repairs the ledger with
        ``(turn interrupted)``, keeping whatever completed before the break.
        However the turn leaves -- plain reply, capilogue, failure, cancel --
        it closes with ``TURN_FINISHED``, so the front's ribbon never keeps a
        clock running for a turn that is already over.

        The ledger is the committed conversation; the events are the full
        audit. The loop's scaffolding runs as transactions: the incomplete-
        reply retry and the capilogue stage their corrective prompt as a
        call-time-only message (``base = session.fork()`` supplies the
        committed history), so the prompt never lands, and a reply the ledger
        must not keep -- the incomplete one, an empty capilogue -- is
        discarded. The trace keeps the scaffolding as ``CORRECTION``/``RETRY``/
        ``ROLLBACK`` events, so what a front shows and what the transcript
        keeps are two views of one turn. The final-answer gate is the same
        kind of transaction: a rejected tool-less reply never lands, and the
        gate's text rides the next call only.

        Every model call streams: its thinking arrives as
        ``ASSISTANT_REASONING`` events and its body text as
        ``ASSISTANT_DELTA`` events, coalesced per kind by the sink. A
        committed reply closes with one ``ASSISTANT_FINISHED`` carrying the
        authoritative ``reply.text``; an attempt a transaction discards emits
        deltas only, except the capilogue's rejected reply, which emits one
        empty finish before its ``ROLLBACK``. A turn closed on a marker emits
        one ``ASSISTANT_FINISHED`` with an empty reply, so the front can close
        the live block its discarded calls opened. The reply
        that lands carries the call's thinking in ``reply.reasoning`` -- the
        sink's full accumulation, ``None`` when none streamed -- so the
        transcript keeps what the model thought. A call that raises or is
        cancelled flushes what it streamed, emits the finish with an empty
        reply so the front can close its live block, and re-raises.
        """
        turn = (
            sum(
                1
                for m in session.messages
                if m.role == "user" and m.provenance is Provenance.HUMAN
            )
            + 1
        )
        token = tracing.push(_turn_trace(session, turn))
        batch = _Batch()
        finished = False
        projection = self._projection
        pending_usage: list[tuple[str, int, int, int, int, float]] = []
        try:
            spec = _cache_keyed_spec(session, spec)
            self._register_history(ctx, session, spec)
            spec = self._system(ctx, session, spec)
            ctx.emit(
                Event(
                    kind=EventKind.TURN_STARTED,
                    detail={"session": session.id, "model": spec.id},
                )
            )
            if projection is not None:
                with contextlib.suppress(Exception):
                    await projection.begin_turn(ctx, session, spec.id)
            # The declared context window (0 when the model declares none):
            # the pressure threshold and the overflow fold budget come from it.
            window = self._usage_context_window(ctx, session, spec, context_window)
            if projection is not None:
                projection.set_usage_context(session.id, window)
            rounds = 0
            # The incomplete-reply retries, bounded per attempt pair: every
            # committed round re-arms the budget, so one unusable reply late
            # in a turn still gets its corrective calls; the capilogue reply's
            # text once the round budget is spent; and the turn's explicit
            # marker when the retries produced nothing to commit.
            retries = 0
            final_retry = False
            finish_used = 0
            capilogue = ""
            final_marker = ""
            # The turn guard's cumulative counters and the latest round's
            # observations. Every model call -- main, retry, capilogue -- is
            # counted; the guard sees the count as of the snapshot. Token
            # totals sum every returned call's accounting, discarded attempts
            # included, so a cost guard is never fed an undercount.
            started = time.monotonic()
            model_calls = 0
            tool_calls = 0
            input_tokens = 0
            output_tokens = 0
            cache_read_tokens = 0
            cache_creation_tokens = 0
            # The previous round's executed calls, for the notes hooks: empty
            # before the first call, so a trigger on the spec alone fires there.
            last_round: tuple[RoundCall, ...] = ()
            nudged = False
            pending_nudge = ""
            seen: dict[tuple[str, str], int] = {}
            unchanged_seen: dict[tuple[str, str], int] = {}
            result_digests: set[str] = set()
            streak = 0
            verify_streak = 0
            guard_caller = getattr(ctx.hook, "turn_guard", None)
            guard_active = bool(
                getattr(guard_caller, "get_hookimpls", lambda: ())()
            )
            snapshot: TurnSnapshot | None = None

            def count_model_call() -> None:
                nonlocal model_calls
                model_calls += 1
                if projection is not None:
                    projection.turn_state(
                        session.id, counts=(rounds, model_calls, tool_calls)
                    )

            def add_usage(message: Message) -> None:
                """Sum one returned call's accounting; a call reporting none
                contributes zero. Runs right after every ``_complete`` return,
                so discarded attempts count too."""
                nonlocal input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens
                if message.usage:
                    prompt_tokens = usage_prompt_tokens(message.usage)
                    call_out = int(message.usage.get("output_tokens", 0))
                    call_read = usage_cache_read_tokens(message.usage)
                    call_creation = usage_cache_creation_tokens(message.usage)
                    input_tokens += prompt_tokens
                    output_tokens += call_out
                    cache_read_tokens += call_read
                    cache_creation_tokens += call_creation
                    pending_usage.append(
                        (
                            spec.id,
                            prompt_tokens,
                            call_out,
                            call_read,
                            call_creation,
                            time.time(),
                        )
                    )

            async def flush_usage() -> None:
                if projection is None:
                    pending_usage.clear()
                    return
                while pending_usage:
                    (
                        model_id,
                        call_in,
                        call_out,
                        call_read,
                        call_creation,
                        stamp,
                    ) = pending_usage.pop(0)
                    with contextlib.suppress(Exception):
                        await projection.record_usage(
                            ctx,
                            session,
                            model_id,
                            call_in,
                            call_out,
                            stamp,
                            cache_read_input_tokens=call_read,
                            cache_creation_input_tokens=call_creation,
                        )

            def make_feed(target: DeltaCoalescer) -> DeltaSink:
                def feed(delta: Delta) -> None:
                    target.feed(delta)
                    if projection is not None:
                        projection.turn_state(session.id, state="streaming")

                return feed

            while True:
                # Before every model call -- the first call of the turn and
                # between tool rounds -- fold when the prompt estimate crosses
                # the model's context window minus the strategies' reserve.
                await self._maybe_fold_for_pressure(ctx, session, model, spec, window)
                tools = self._toolset(ctx, session, spec)
                sink = DeltaCoalescer(ctx)
                try:
                    # One-shot guidance rides the nudge seam: the notes hooks
                    # read the previous round's calls before the outgoing list
                    # is built, and their text leads any nudge already staged
                    # -- one user-role call-time message (agent provenance, not
                    # the operator's own words), this call only.
                    notes = self._consult_notes(ctx, session, spec, calls=last_round)
                    if notes:
                        pending_nudge = f"{notes}\n\n{pending_nudge}" if pending_nudge else notes
                    # A nudge staged by the guard rides the next main call only:
                    # it is call-time state, never appended to the ledger.
                    nudge = Message.context(pending_nudge) if pending_nudge else None
                    outgoing = [*session.messages, nudge] if nudge is not None else list(session.messages)
                    reply = await self._complete(
                        ctx,
                        model,
                        outgoing,
                        spec=spec,
                        tools=tools,
                        on_delta=make_feed(sink),
                        on_call=count_model_call,
                        on_timeout_retry=sink.reset,
                        session=session,
                        scaffold=(nudge,) if nudge is not None else (),
                        context_window=window,
                    )
                    add_usage(reply)
                    await flush_usage()
                    pending_nudge = ""
                    sink.flush()
                    # The incomplete-reply guard: a tool-less reply that came
                    # back with no body, or whose body/thinking carries a
                    # tool-call template instead of a structured call, would
                    # otherwise end the turn with nothing usable. A
                    # transaction: the corrective prompt is a call-time-only
                    # message and the incomplete reply never lands, so the
                    # ledger keeps the retry's reply, never the failed
                    # attempt. The budget is ``reply_retries`` per attempt
                    # pair -- a committed round re-arms it -- with the toolset
                    # as usual. The "length" path keeps its own nudge and
                    # reason; any other finish reason that lands empty is the
                    # ``empty_reply`` guard's.
                    reason, reply = _classified(reply, sink.reasoning)
                    while reason is not None and retries < self._reply_retries:
                        # The pair's next corrective call, a fresh sink: the
                        # discarded attempt's thinking was already emitted, so
                        # the reply that lands carries only the retry's.
                        retries += 1
                        nudge = {
                            "truncated_empty": _TRUNCATED_NUDGE,
                            "empty_reply": _EMPTY_NUDGE,
                            "unparsed_tool_call": _UNPARSED_NUDGE,
                            "degenerate_reply": _DEGENERATE_NUDGE,
                        }[reason]
                        base = session.fork()
                        correction = Message.context(nudge)
                        ctx.emit(
                            Event(
                                kind=EventKind.CORRECTION,
                                detail={"text": nudge, "reason": reason},
                            )
                        )
                        ctx.emit(
                            Event(
                                kind=EventKind.RETRY,
                                detail={"reason": reason, "attempt": str(retries)},
                            )
                        )
                        if projection is not None:
                            projection.turn_state(
                                session.id,
                                state="retrying",
                                retry_reason=reason,
                                retry_attempt=retries,
                            )
                        sink = DeltaCoalescer(ctx)
                        reply = await self._complete(
                            ctx,
                            model,
                            [*base.messages, correction],
                            spec=spec,
                            tools=tools,
                            on_delta=make_feed(sink),
                            on_call=count_model_call,
                            on_timeout_retry=sink.reset,
                            session=session,
                            scaffold=(correction,),
                            context_window=window,
                        )
                        add_usage(reply)
                        await flush_usage()
                        sink.flush()
                        reason, reply = _classified(reply, sink.reasoning)
                    if reason is not None:
                        # The budget is spent and the latest reply is still
                        # unusable: nothing is committed, and the close names
                        # the drop with the matching marker.
                        final_marker = _REPLY_MARKERS[reason]
                    if (
                        not final_marker
                        and self._length_continuations > 0
                        and _length_cut(reply)
                    ):
                        # A tool-less reply cut at the output limit is only
                        # the prefix of the answer: continue it within the
                        # per-pair budget, with the partial text riding the
                        # continuation calls only -- never the ledger until
                        # the chain lands its joined message.
                        reply, sink = await self._continue_length(
                            ctx,
                            session,
                            model,
                            spec,
                            partial=reply,
                            base=session.messages,
                            tools=tools,
                            on_call=count_model_call,
                            on_reply=add_usage,
                            context_window=window,
                        )
                        await flush_usage()
                except BaseException:
                    # Best-effort: events the bus refuses must never replace
                    # the exception being unwound.
                    with contextlib.suppress(Exception):
                        sink.flush()
                    with contextlib.suppress(Exception):
                        ctx.emit(
                            Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""})
                        )
                    raise
                if final_marker:
                    # The guard left nothing usable: no assistant message
                    # lands, and the turn's close names the drop.
                    ctx.emit(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}))
                    break
                if (
                    not reply.tool_calls
                    and self._strict_final_answer
                    and not final_retry
                    and reply.finish_reason != "length"
                ):
                    problem = _final_answer_problem(reply.text)
                    if problem is not None:
                        # The answer arrived wrapped in prose or markdown:
                        # one corrective call asks for the bare value, and the
                        # verbose reply never lands. A retry that is unusable
                        # keeps the verbose reply -- it still carries the
                        # answer, where the marker carries none.
                        final_retry = True
                        reason = f"final_answer_{problem}"
                        ctx.emit(
                            Event(
                                kind=EventKind.CORRECTION,
                                detail={"text": _FINAL_ANSWER_NUDGE, "reason": reason},
                            )
                        )
                        ctx.emit(
                            Event(
                                kind=EventKind.RETRY,
                                detail={"reason": reason, "attempt": "1"},
                            )
                        )
                        if projection is not None:
                            projection.turn_state(
                                session.id,
                                state="retrying",
                                retry_reason=reason,
                                retry_attempt=1,
                            )
                        base = session.fork()
                        retry_sink = DeltaCoalescer(ctx)
                        retry_prompt = Message.context(_FINAL_ANSWER_NUDGE)
                        retry_reply = await self._complete(
                            ctx,
                            model,
                            [*base.messages, retry_prompt],
                            spec=spec,
                            tools=tools,
                            on_delta=make_feed(retry_sink),
                            on_call=count_model_call,
                            on_timeout_retry=retry_sink.reset,
                            session=session,
                            scaffold=(retry_prompt,),
                            context_window=window,
                        )
                        add_usage(retry_reply)
                        await flush_usage()
                        retry_sink.flush()
                        if _incomplete(retry_reply, retry_sink.reasoning) is None:
                            reply = retry_reply
                            sink = retry_sink
                if not reply.tool_calls and finish_used < self._finish_retries:
                    # The finish gate: a candidate final answer is offered to
                    # the extension point before it lands. A rejection is a
                    # transaction -- the reply is discarded and the gate's
                    # text rides the next main call only -- so the ledger
                    # keeps the reply that passes. The budget is per attempt
                    # pair, like ``reply_retries``; once it is spent the gate
                    # is not consulted, and the reply commits.
                    correction = await self._review_finish(ctx, session, spec, reply, model)
                    if correction is not None:
                        finish_used += 1
                        # The replacement is a fresh candidate: it earns its
                        # own strict-final pass, whatever the rejected answer
                        # spent.
                        final_retry = False
                        ctx.emit(
                            Event(
                                kind=EventKind.CORRECTION,
                                detail={"text": correction, "reason": "finish_gate"},
                            )
                        )
                        ctx.emit(
                            Event(
                                kind=EventKind.RETRY,
                                detail={"reason": "finish_gate", "attempt": str(finish_used)},
                            )
                        )
                        if projection is not None:
                            projection.turn_state(
                                session.id,
                                state="retrying",
                                retry_reason="finish_gate",
                                retry_attempt=finish_used,
                            )
                        pending_nudge = (
                            f"{pending_nudge}\n{correction}"
                            if pending_nudge
                            else correction
                        )
                        continue
                # The reply's clock: when it joined the conversation, so the
                # transcript can order by time later. Providers never send the
                # field; the loop owns the stamp. The call's thinking rides on
                # the same stamp: the coalescer holds every reasoning fragment
                # whole, so the reply lands carrying it for the transcript.
                reply = msgspec.structs.replace(
                    reply, reasoning=sink.reasoning or None, timestamp=time.time()
                )
                session.append(_replayable(reply))
                ctx.emit(
                    Event(
                        kind=EventKind.ASSISTANT_FINISHED,
                        detail=_finished_detail(reply, spec),
                    )
                )
                if not reply.tool_calls:
                    break
                if rounds >= self._max_rounds:
                    # The budget is spent on a reply that still wants tools.
                    # The hanging calls get their marker first -- the ledger
                    # stays balanced and wire-shaped, tool replies directly
                    # after their calls -- then one capilogue round with no
                    # tools lands the turn; an empty capilogue reply falls
                    # back to the marker as the turn's reply, so the drop is
                    # explicit, never silent empty narration.
                    self._fill(session, _ROUND_LIMIT)
                    base = session.fork()
                    if projection is not None:
                        projection.turn_state(session.id, closing=True)
                    capilogue = await self._capilogue(
                        ctx,
                        session,
                        model,
                        spec,
                        base=base,
                        on_call=count_model_call,
                        on_reply=add_usage,
                        context_window=window,
                    )
                    await flush_usage()
                    break
                if projection is not None:
                    projection.turn_state(session.id, state="tool_running")
                batch_calls = await self._run_batch(
                    ctx, session, reply.tool_calls, tools, batch, model, spec
                )
                rounds += 1
                tool_calls += len(batch_calls)
                if projection is not None:
                    projection.turn_state(
                        session.id,
                        state="thinking",
                        counts=(rounds, model_calls, tool_calls),
                    )
                last_round = tuple(RoundCall(call=c, result=r) for c, r in batch_calls)
                if len(reply.tool_calls) > self._reply_tool_calls:
                    # A capped reply: the dropped calls already say so in the
                    # ledger; the next main call also carries one call-time
                    # line asking for a re-plan, on the guard's nudge seam.
                    pending_nudge = _REPLY_CAP_NUDGE.format(cap=self._reply_tool_calls)
                    ctx.emit(
                        Event(
                            kind=EventKind.CORRECTION,
                            detail={"text": pending_nudge, "reason": "reply_tool_calls"},
                        )
                    )
                # A committed round is progress: the incomplete-reply retry
                # budget re-arms, so the guard tracks attempt pairs rather
                # than the whole turn. Consecutive failures still close the
                # turn -- the retries get no further chance within the pair.
                # The finish gate's budget re-arms with it, and the
                # strict-final pass too, so a later candidate answer is
                # judged afresh.
                retries = 0
                finish_used = 0
                final_retry = False
                if guard_active:
                    # A turn waiting on a background job is working, not
                    # stuck: its streak neither grows nor resets, and the calls
                    # it makes while waiting leave the repeat record alone.
                    # Polling the same running task is the intended way to
                    # watch it; counted, those polls would reach the repeat
                    # stop while the job still runs -- and trip it the moment
                    # the job ends, just as its output became readable.
                    background_caller = getattr(ctx.hook, "background_jobs", None)
                    background_running = (
                        sum(background_caller()) if background_caller else 0
                    )
                    batch_observations = self._observe(
                        batch_calls,
                        seen,
                        result_digests,
                        unchanged_seen,
                        waiting=background_running > 0,
                    )
                    if background_running == 0:
                        if not batch_observations or any(
                            o.ok for o in batch_observations
                        ):
                            streak = 0
                        elif not all(o.unchanged for o in batch_observations):
                            # A round of only unchanged re-reads is a model
                            # re-orienting, not a stall: the streak holds
                            # instead of growing. Every other round that
                            # made no progress grows it, refusals included.
                            streak += 1
                    verifying = bool(batch_observations) and all(
                        o.tool == "run_command" and _verifies(o.command)
                        for o in batch_observations
                    )
                    verify_streak = verify_streak + 1 if verifying else 0
                    snapshot = TurnSnapshot(
                        rounds=rounds,
                        model_calls=model_calls,
                        tool_calls=tool_calls,
                        max_rounds=self._max_rounds,
                        elapsed_seconds=time.monotonic() - started,
                        nudged=nudged,
                        no_progress_streak=streak,
                        max_repeat=max(seen.values(), default=0),
                        background_running=background_running,
                        observations=tuple(batch_observations),
                        verification_streak=verify_streak,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cache_read_input_tokens=cache_read_tokens,
                        cache_creation_input_tokens=cache_creation_tokens,
                    )
                    verdict = self._consult_guard(ctx, snapshot)
                else:
                    verdict = None
                if verdict is not None and verdict.action == "stop":
                    assert snapshot is not None
                    ctx.emit(
                        Event(
                            kind=EventKind.GUARD,
                            detail=_guard_detail(verdict, snapshot),
                        )
                    )
                    # A stop gets the same closing call as the round limit,
                    # under its own reason: the ledger is already balanced
                    # here, so the capilogue is the whole of the close.
                    if projection is not None:
                        projection.turn_state(session.id, closing=True)
                    capilogue = await self._capilogue(
                        ctx,
                        session,
                        model,
                        spec,
                        base=session.fork(),
                        reason="work_guard_stop",
                        on_call=count_model_call,
                        on_reply=add_usage,
                        context_window=window,
                    )
                    await flush_usage()
                    break
                if verdict is not None and verdict.action == "nudge" and not nudged:
                    assert snapshot is not None
                    ctx.emit(
                        Event(
                            kind=EventKind.GUARD,
                            detail=_guard_detail(verdict, snapshot),
                        )
                    )
                    nudged = True
                    # A capped reply's note may already be staged for this
                    # call: both ride as one message, each with its own line.
                    guard_nudge = verdict.text or _GUARD_NUDGE
                    pending_nudge = f"{pending_nudge}\n{guard_nudge}" if pending_nudge else guard_nudge
                    ctx.emit(
                        Event(
                            kind=EventKind.CORRECTION,
                            detail={"text": guard_nudge, "reason": "work_guard_nudge"},
                        )
                    )
            last_reply = next(
                (m for m in reversed(session.messages) if m.role == "assistant"), None
            )
            reply_text = capilogue or final_marker or (
                last_reply.text if last_reply is not None else ""
            )
            turn_detail: dict[str, Any] = {"reply": reply_text}
            if (
                last_reply is not None
                and last_reply.text == reply_text
                and not last_reply.tool_calls
                and last_reply.finish_reason == "length"
            ):
                # The committed reply still ends on ``length`` (an exhausted
                # continuation chain, or continuation disabled): consumers can
                # tell the answer was cut.
                turn_detail["truncated"] = True
            ctx.emit(Event(kind=EventKind.TURN_FINISHED, detail=turn_detail))
            if projection is not None:
                projection.turn_end(session.id, "done")
            finished = True
        except ProviderError as exc:
            # A provider failure aborts the turn. A rate limit was already
            # backed off inside the call; one that reaches here outlasted its
            # waits, and every other category -- auth, billing, a 5xx --
            # heals by nothing this loop can do. The failure keeps its own
            # ERROR line with the provider's full message -- a console line
            # may clip it -- and the turn closes with its category, so a
            # failed turn is never mistaken for a normal empty reply.
            # ``finished`` suppresses the generic close in the finally.
            category = exc.reason or "provider"
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.ERROR,
                        detail={
                            "category": category,
                            "text": str(exc),
                            **({"status": str(exc.status)} if exc.status else {}),
                        },
                    )
                )
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.TURN_FINISHED,
                        detail={"reply": "", "error": category},
                    )
                )
            if projection is not None:
                projection.turn_end(
                    session.id,
                    "error",
                    error_category=category,
                    error_text=str(exc),
                )
            finished = True
            raise
        finally:
            self._repair(session, batch)
            if not finished:
                self._close_unanswered(session)
                # Best-effort like the failure path above: the front must
                # leave its live state even when the turn was cancelled, and a
                # bus that refuses the event must not mask the unwinding
                # exception.
                with contextlib.suppress(Exception):
                    ctx.emit(Event(kind=EventKind.TURN_FINISHED, detail={"reply": ""}))
                if projection is not None:
                    projection.turn_end(session.id, "stopped")
            tracing.pop(token)

    async def _complete(
        self,
        ctx: Context,
        model: Model,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None,
        on_delta: DeltaSink | None = None,
        on_call: Callable[[], None] | None = None,
        on_timeout_retry: Callable[[], None] | None = None,
        session: Session | None = None,
        scaffold: Sequence[Message] = (),
        context_window: int = 0,
    ) -> Message:
        """One model call: rate limits backed off, an overflow recovered once.

        The wait and timeout policy is :meth:`_attempt`'s. When the provider
        refuses the call for exceeding the model's context limit
        (``CONTEXT_OVERFLOW``), the conversation is offered to
        ``session_context`` once with the overflow trigger and the call is
        retried once on the folded list (the call-time ``scaffold`` messages
        -- a corrective prompt or a guard nudge -- rejoin the folded ledger).
        If the hook declines or fails, or the retry overflows again, the
        original provider error propagates unchanged and the turn ends: one
        recovery attempt per call, never a loop.
        """
        try:
            return await self._attempt(
                ctx,
                model,
                messages,
                spec=spec,
                tools=tools,
                on_delta=on_delta,
                on_call=on_call,
                on_timeout_retry=on_timeout_retry,
            )
        except ProviderError as exc:
            if exc.reason != CONTEXT_OVERFLOW or session is None:
                raise
            original = exc
        folded = await self._recover_overflow(
            ctx, session, model, spec, context_window=context_window
        )
        if folded is None:
            raise original
        # The refused attempt's stream state must not ride into the retry's
        # committed reply: mark the attempt boundary with a RETRY and re-arm
        # the caller's sink, so ``reasoning`` holds only the retry's thinking
        # and the live block resets -- the same boundary every other retry in
        # the loop emits before starting over.
        ctx.emit(
            Event(
                kind=EventKind.RETRY,
                detail={"reason": "context_overflow", "attempt": "1"},
            )
        )
        if on_timeout_retry is not None:
            on_timeout_retry()
        retry_messages = [*session.messages, *scaffold]
        try:
            return await self._attempt(
                ctx,
                model,
                retry_messages,
                spec=spec,
                tools=tools,
                on_delta=on_delta,
                on_call=on_call,
                on_timeout_retry=on_timeout_retry,
            )
        except ProviderError as retry_exc:
            if retry_exc.reason == CONTEXT_OVERFLOW:
                raise original from None
            raise

    async def _attempt(
        self,
        ctx: Context,
        model: Model,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Sequence[Tool] | None,
        on_delta: DeltaSink | None = None,
        on_call: Callable[[], None] | None = None,
        on_timeout_retry: Callable[[], None] | None = None,
    ) -> Message:
        """One model call, a rate limit backed off instead of raised.

        The wait policy lives in the contract
        (:func:`coco.api.provider.complete_with_policy`); this method binds the
        loop's configuration to it. A 429 waits a doubling delay and tries
        again, up to ``rate_limit_retries`` waits, one ``RETRY`` event per wait
        naming ``rate_limited``. Any other provider failure -- auth, billing, a
        5xx -- propagates unchanged: waiting heals none of those. A configured
        ``call_timeout_seconds`` cuts a call that is still streaming when the
        wall passes and raises a ``timeout`` provider failure. Before a
        timeout retry starts the call over, ``on_timeout_retry`` re-arms the
        caller's sink, so the discarded attempt's stream state never reaches
        the reply that lands. Every attempt
        counts against the turn guard's model-call budget, the first try
        included.
        """

        def announce(waits: int) -> None:
            ctx.emit(
                Event(
                    kind=EventKind.RETRY,
                    detail={"reason": "rate_limited", "attempt": str(waits)},
                )
            )

        async def call() -> Message:
            return await complete_with_policy(
                model,
                messages,
                spec=spec,
                tools=tools,
                on_delta=on_delta,
                retries=self._rate_limit_retries,
                base_seconds=self._rate_limit_base,
                on_attempt=on_call,
                on_wait=announce,
            )

        if not self._call_timeout:
            return await call()
        attempts = 1 + self._call_timeout_retries
        for attempt in range(1, attempts + 1):
            try:
                with anyio.fail_after(self._call_timeout):
                    return await call()
            except TimeoutError as exc:
                # The wall cut the stream. A configured retry starts the call
                # over with the same messages, bounded again; the last attempt
                # aborts the turn on the loop's existing provider-failure path,
                # with its own category so a hung call is not mistaken for a
                # provider outage or a normal empty reply.
                if attempt < attempts:
                    ctx.emit(
                        Event(
                            kind=EventKind.RETRY,
                            detail={"reason": "timeout", "attempt": str(attempt)},
                        )
                    )
                    if on_timeout_retry is not None:
                        # The discarded attempt's fragments must not ride
                        # into the retry: re-arm the caller's sink so the
                        # reply that lands carries only the retry's stream.
                        on_timeout_retry()
                    continue
                raise ProviderError(
                    f"model call exceeded {self._call_timeout:g}s",
                    reason="timeout",
                ) from exc
        raise AssertionError("unreachable: every attempt returns or raises")

    @staticmethod
    def _session_context_caller(ctx: Context) -> Any:
        """The ``session_context`` hook relay, or ``None`` when undeclared."""
        hook = getattr(ctx, "hook", None)
        return getattr(hook, "session_context", None) if hook is not None else None

    def _session_reserve(self, ctx: Context) -> int:
        """The reserve the context strategies ask for, in prompt tokens.

        Every ``session_reserve`` implementation answers an ``int`` or
        ``None`` to decline; the largest answer wins, so the earliest
        strategy threshold is respected (a strategy below its own reserve
        declines its own trigger). No implementation -- or a broken one --
        means 0: the pressure trigger fires only at the window itself.
        """
        hook = getattr(ctx, "hook", None)
        caller = getattr(hook, "session_reserve", None) if hook is not None else None
        if caller is None:
            return 0
        try:
            values = caller()
        except Exception:
            return 0
        reserves = [
            int(value)
            for value in values
            if isinstance(value, int) and not isinstance(value, bool) and value > 0
        ]
        return max(reserves, default=0)

    async def _maybe_fold_for_pressure(
        self,
        ctx: Context,
        session: Session,
        model: Model,
        spec: ModelSpec,
        window: int,
    ) -> None:
        """Fold the ledger before a call when its token estimate crosses the line.

        Runs before every model call of the turn -- the first call and each
        call between tool rounds. Only a model that declares a
        ``context_window`` has a line: the threshold is the window minus the
        strategies' ``session_reserve`` (0 when none asks for one). The
        ``session_context`` implementations are consulted with the pressure
        trigger and the threshold as their budget; the first fold replaces
        the ledger, persists a compact landing, emits a ``NOTICE`` and is
        what the call sends. A decline leaves the ledger as it was; a fold
        that raises is reported as a ``compaction`` error and the call goes
        ahead on the unfolded ledger.
        """
        if window <= 0 or self._session_context_caller(ctx) is None:
            return
        budget = max(0, window - self._session_reserve(ctx))
        if (
            estimate_prompt_tokens(
                session.messages, anchor_from=session.usage_anchor_from
            )
            <= budget
        ):
            return
        try:
            await self._fold_context(
                ctx, session, model, spec, trigger=TRIGGER_PRESSURE, budget=budget
            )
        except Exception as exc:
            self._report_compaction_error(ctx, exc)

    async def _recover_overflow(
        self,
        ctx: Context,
        session: Session,
        model: Model,
        spec: ModelSpec,
        *,
        context_window: int,
    ) -> list[Message] | None:
        """One overflow fold, or ``None`` when no strategy answered.

        With a declared window the budget is the window minus the reserve
        (so the retried prompt has headroom); without one no budget is
        passed and the strategy applies its standard fold. A failure from the
        hook is reported and treated as a decline: the caller surfaces the
        original provider error unchanged.
        """
        budget: int | None = None
        if context_window > 0:
            budget = max(0, context_window - self._session_reserve(ctx))
        try:
            return await self._fold_context(
                ctx, session, model, spec, trigger=TRIGGER_OVERFLOW, budget=budget
            )
        except Exception as exc:
            self._report_compaction_error(ctx, exc)
            return None

    async def _fold_context(
        self,
        ctx: Context,
        session: Session,
        model: Model,
        spec: ModelSpec,
        *,
        trigger: str,
        budget: int | None,
    ) -> list[Message] | None:
        """Offer the ledger to ``session_context``; apply the first fold.

        The implementations are awaited one at a time in pluggy's delivery
        order; the first non-``None`` list wins and every later coroutine is
        closed so none is left un-awaited. ``None`` means every
        implementation declined. A fold replaces ``session.messages`` and
        excludes its messages from anchoring the prompt estimate (the kept
        tail still carries the usage of calls made over the pre-fold ledger),
        lands a compact line through the assembled ``Sessions`` store
        (best-effort: a refusing store is reported and the in-memory ledger
        stays folded), emits the ``NOTICE`` event, and returns the folded
        list. A failure from an implementation propagates to the caller.
        """
        caller = self._session_context_caller(ctx)
        if caller is None:
            return None
        before = len(session.messages)
        answers = list(
            caller(
                messages=list(session.messages),
                model=model,
                spec=spec,
                trigger=trigger,
                budget=budget,
                anchor_from=session.usage_anchor_from,
            )
        )
        folded: list[Message] | None = None
        try:
            while answers:
                answer = answers.pop(0)
                folded = await answer
                if folded is not None:
                    break
        finally:
            for leftover in answers:
                leftover.close()
        if folded is None:
            return None
        session.apply_fold(folded)
        self._persist_compact(ctx, session)
        self._emit_compaction_notice(ctx, trigger, before, len(folded))
        return folded

    def _persist_compact(self, ctx: Context, session: Session) -> None:
        """Land a fold as a compact line through the assembled session store."""
        store: Sessions | None = ctx.try_select(Sessions)
        if store is None:
            return
        try:
            store.turn_done(session, compact=True)
        except (CocoError, OSError) as exc:
            self._report_compaction_error(ctx, exc)

    def _emit_compaction_notice(
        self, ctx: Context, trigger: str, before: int, after: int
    ) -> None:
        """Emit the user-visible ``NOTICE`` for an automatic fold."""
        reason = "auto_compact" if trigger == TRIGGER_PRESSURE else "overflow_compact"
        text = f"context compacted automatically ({trigger}): {before} -> {after} messages"
        with contextlib.suppress(Exception):
            ctx.emit(
                Event(
                    kind=EventKind.NOTICE,
                    detail={
                        "text": text,
                        "reason": reason,
                        "trigger": trigger,
                        "before": before,
                        "after": after,
                    },
                )
            )

    def _report_compaction_error(self, ctx: Context, exc: BaseException) -> None:
        """Report a failed automatic fold without masking the call it guarded."""
        with contextlib.suppress(Exception):
            ctx.emit(
                Event(
                    kind=EventKind.ERROR,
                    detail={"category": "compaction", "text": _clip(str(exc))},
                )
            )

    def _feed(self, session: Session, target: DeltaCoalescer) -> DeltaSink:
        """A delta sink feeding ``target`` and marking the turn streaming."""
        projection = self._projection

        def feed(delta: Delta) -> None:
            target.feed(delta)
            if projection is not None:
                projection.turn_state(session.id, state="streaming")

        return feed

    async def _continue_length(
        self,
        ctx: Context,
        session: Session,
        model: Model,
        spec: ModelSpec,
        *,
        partial: Message,
        base: Sequence[Message],
        tools: Sequence[Tool] | None,
        on_call: Callable[[], None] | None = None,
        on_reply: Callable[[Message], None] | None = None,
        context_window: int = 0,
    ) -> tuple[Message, DeltaCoalescer]:
        """Continue a tool-less reply cut at the output limit.

        ``partial`` carries the so-far text; each continuation call sends the
        accumulated text as the assistant turn followed by the call-time-only
        ``_LENGTH_CONTINUE_PROMPT``, and the reply's text is appended. The
        chain ends on a reply that finishes on another reason -- the joined
        text lands as one message carrying that reply's finish reason -- or on
        a reply that asks for tools, which lands with the joined text beside
        its calls. When the ``length_continuations`` budget is spent, or a
        continuation comes back unusable, the chain closes on the joined text
        with ``_LENGTH_LIMIT_MARKER`` appended and the ``length`` finish reason
        kept, never on a silent prefix. Every continuation call emits one
        ``CORRECTION``/``RETRY`` pair naming ``length_continuation``. The
        caller guarantees a positive budget; a call that raises flushes its
        stream and re-raises, and the caller's own failure path emits the
        empty finish.
        """
        joined = partial.text
        last = partial
        sink = DeltaCoalescer(ctx)
        for attempt in range(1, self._length_continuations + 1):
            ctx.emit(
                Event(
                    kind=EventKind.CORRECTION,
                    detail={
                        "text": _LENGTH_CONTINUE_PROMPT,
                        "reason": "length_continuation",
                    },
                )
            )
            ctx.emit(
                Event(
                    kind=EventKind.RETRY,
                    detail={
                        "reason": "length_continuation",
                        "attempt": str(attempt),
                    },
                )
            )
            if self._projection is not None:
                self._projection.turn_state(
                    session.id,
                    state="retrying",
                    retry_reason="length_continuation",
                    retry_attempt=attempt,
                )
            scaffold = (
                Message.agent(joined),
                Message.human(_LENGTH_CONTINUE_PROMPT),
            )
            sink = DeltaCoalescer(ctx)
            try:
                reply = await self._complete(
                    ctx,
                    model,
                    [*base, *scaffold],
                    spec=spec,
                    tools=tools,
                    on_delta=self._feed(session, sink),
                    on_call=on_call,
                    on_timeout_retry=sink.reset,
                    session=session,
                    scaffold=scaffold,
                    context_window=context_window,
                )
                if on_reply is not None:
                    on_reply(reply)
            except BaseException:
                with contextlib.suppress(Exception):
                    sink.flush()
                raise
            sink.flush()
            reason, reply = _classified(reply, sink.reasoning)
            if reason is not None:
                # A continuation with nothing usable does not extend the
                # answer: the marker closes the text written so far.
                last = reply
                break
            joined += reply.text
            if reply.tool_calls or reply.finish_reason != "length":
                return (
                    msgspec.structs.replace(
                        reply,
                        content=joined,
                        reasoning=sink.reasoning or None,
                    ),
                    sink,
                )
            last = reply
        return (
            msgspec.structs.replace(
                last,
                content=f"{joined}\n\n{_LENGTH_LIMIT_MARKER}",
                finish_reason="length",
                reasoning=sink.reasoning or None,
            ),
            sink,
        )

    async def _capilogue(
        self,
        ctx: Context,
        session: Session,
        model: Model,
        spec: ModelSpec,
        *,
        base: Session,
        reason: str = "round_limit",
        on_call: Callable[[], None] | None = None,
        on_reply: Callable[[Message], None] | None = None,
        context_window: int = 0,
    ) -> str:
        """The turn's closing round: one last call with no tools.

        ``reason`` names what ended the turn -- the round budget
        (``round_limit``) or a work guard's stop (``work_guard_stop``) -- and
        rides the ``CORRECTION`` event. ``on_call`` runs immediately before
        the model call, so the caller's ``model_calls`` counter sees this call
        even though the capilogue owns the await; ``on_reply`` runs with each
        returned reply, so the caller's token accounting covers both the close
        and its strict-final retry.

        A transaction, like the incomplete-reply retry: ``base`` is the ledger
        before the round, the corrective prompt is call-time-only, and only a
        non-empty reply is committed. On the budget path the hanging calls
        already carry ``(round limit reached)`` -- the caller filled them
        first, so the ledger stays balanced and wire-shaped. A reply with no
        text emits an empty finish, is discarded (``ROLLBACK``), and the turn
        falls back to the reason's marker, so it never ends in silent empty
        narration. Every close is offered to the finish gate with
        ``closing=True``, an empty or unusable reply included: a non-None
        correction rejects the close -- the reply does not land, one empty
        finish and a ``ROLLBACK`` naming ``review_rejected`` record the verdict,
        and the turn closes on its marker. There is no budget left for a repair
        round, and ``finish_retries: 0`` skips the consultation. A call that
        raises or is cancelled flushes what it streamed, emits the finish with
        an empty reply, and re-raises, like the loop's own calls.
        """
        marker = _WORK_GUARD_STOP if reason == "work_guard_stop" else _ROUND_LIMIT
        prompt = _STRICT_CAPILOGUE_PROMPT if self._strict_final_answer else _CAPILOGUE_PROMPT
        correction = Message.context(prompt)
        ctx.emit(
            Event(
                kind=EventKind.CORRECTION,
                detail={"text": prompt, "reason": reason},
            )
        )
        sink = DeltaCoalescer(ctx)
        try:
            reply = await self._complete(
                ctx,
                model,
                [*base.messages, correction],
                spec=spec,
                tools=(),
                on_delta=sink.feed,
                on_call=on_call,
                on_timeout_retry=sink.reset,
                session=session,
                scaffold=(correction,),
                context_window=context_window,
            )
            if on_reply is not None:
                on_reply(reply)
        except BaseException:
            with contextlib.suppress(Exception):
                sink.flush()
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""})
                )
            raise
        sink.flush()
        reply = msgspec.structs.replace(
            reply, reasoning=sink.reasoning or None, timestamp=time.time()
        )
        if (
            self._length_continuations > 0
            and _length_cut(reply)
            and _incomplete(reply, sink.reasoning) is None
        ):
            # A close cut at the output limit is only the prefix of the
            # final answer: continue it on the same transaction, with the
            # partial text riding the continuation calls only.
            try:
                reply, sink = await self._continue_length(
                    ctx,
                    session,
                    model,
                    spec,
                    partial=reply,
                    base=base.messages,
                    tools=(),
                    on_call=on_call,
                    on_reply=on_reply,
                    context_window=context_window,
                )
            except BaseException:
                with contextlib.suppress(Exception):
                    sink.flush()
                with contextlib.suppress(Exception):
                    ctx.emit(
                        Event(
                            kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}
                        )
                    )
                raise
            reply = msgspec.structs.replace(reply, timestamp=time.time())
        problem = (
            _final_answer_problem(reply.text)
            if self._strict_final_answer and reply.finish_reason != "length"
            else None
        )
        if problem is not None:
            # The closing round still arrived wrapped: one more corrective
            # call asks for the bare value. A retry that is unusable keeps the
            # wrapped reply -- it still carries the answer.
            retry_reason = f"final_answer_{problem}"
            ctx.emit(
                Event(
                    kind=EventKind.CORRECTION,
                    detail={"text": _FINAL_ANSWER_NUDGE, "reason": retry_reason},
                )
            )
            ctx.emit(
                Event(
                    kind=EventKind.RETRY,
                    detail={"reason": retry_reason, "attempt": "1"},
                )
            )
            retry_sink = DeltaCoalescer(ctx)
            try:
                retry_nudge = Message.context(_FINAL_ANSWER_NUDGE)
                retry = await self._complete(
                    ctx,
                    model,
                    [*base.messages, retry_nudge],
                    spec=spec,
                    tools=(),
                    on_delta=retry_sink.feed,
                    on_call=on_call,
                    on_timeout_retry=retry_sink.reset,
                    session=session,
                    scaffold=(retry_nudge,),
                    context_window=context_window,
                )
                if on_reply is not None:
                    on_reply(retry)
            except BaseException:
                with contextlib.suppress(Exception):
                    retry_sink.flush()
                with contextlib.suppress(Exception):
                    ctx.emit(
                        Event(
                            kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}
                        )
                    )
                raise
            retry_sink.flush()
            if _incomplete(retry, retry_sink.reasoning) is None:
                reply = msgspec.structs.replace(
                    retry,
                    reasoning=retry_sink.reasoning or None,
                    timestamp=time.time(),
                )
                # The retry replaced the reply, so its stream is the one the
                # unusable-reply classification below must read.
                sink = retry_sink
        unusable = _incomplete(reply, sink.reasoning)
        if unusable is None and reply.tool_calls:
            # The closing call offered no tools; structured calls in its
            # reply are an unusable close, not a continuation.
            unusable = "unparsed_tool_call"
        if self._finish_retries > 0:
            # Every close is offered to the finish gate, an empty or unusable
            # reply included: the reviewer can still judge the actual work and
            # record gaps, even though such a reply was never going to land.
            # A correction rejects the close; there is no budget left for a
            # repair round, so the marker closes the turn.
            gate_correction = await self._review_finish(
                ctx, session, spec, reply, model, closing=True
            )
            if gate_correction is not None:
                ctx.emit(
                    Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""})
                )
                ctx.emit(
                    Event(
                        kind=EventKind.ROLLBACK,
                        detail={"reason": "review_rejected"},
                    )
                )
                return marker
        ctx.emit(
            Event(
                kind=EventKind.ASSISTANT_FINISHED,
                detail=(
                    _finished_detail(reply, spec)
                    if reply.text and unusable is None
                    else {"reply": reply.text}
                ),
            )
        )
        if not reply.text or unusable is not None:
            # The closing round must land a final answer; a leaked tool-call
            # template is not one -- it is the model still reaching for a
            # tool this round no longer offers.
            reason = (
                "empty_capilogue" if not reply.text else (unusable or "empty_capilogue")
            )
            ctx.emit(Event(kind=EventKind.ROLLBACK, detail={"reason": reason}))
            return marker
        session.append(_replayable(reply))
        return reply.text

    def _register_history(self, ctx: Context, session: Session, spec: ModelSpec) -> None:
        """Register every ``history_messages`` contribution into the ledger.

        Each implementation returns messages to register; the loop validates
        each one, skips a message the session already carries verbatim -- the
        idempotence that lets an implementation resend its whole contribution
        every turn -- and appends the rest, in delivery order. The tail is the
        only safe place: the session store lands the session's delta from a
        count of already-landed messages, and a mid-list insert would shift
        that cursor, replaying an old message and dropping the registered one.
        The ledger is the contract, so a malformed message raises instead of
        being dropped; a turn with no contributor registers nothing. The one
        event carries the counts a journal can audit; the messages themselves
        are ordinary history from then on.
        """
        caller = getattr(ctx.hook, "history_messages", None)
        if caller is None:
            return
        incoming: list[Message] = []
        for batch in caller(session=session, spec=spec):
            if batch is None:
                continue
            if isinstance(batch, (str, bytes)) or not isinstance(batch, Iterable):
                raise ValueError(
                    "history_messages returns an iterable of messages, or None"
                )
            for message in batch:
                _check_registered(message)
                if message in session.messages or message in incoming:
                    continue
                incoming.append(message)
        if not incoming:
            return
        session.messages.extend(incoming)
        ctx.emit(
            Event(
                kind=EventKind.HISTORY_REGISTERED,
                detail={
                    "count": len(incoming),
                    "chars": sum(len(message.text) for message in incoming),
                },
            )
        )

    def _system(self, ctx: Context, session: Session, spec: ModelSpec) -> ModelSpec:
        """The turn's spec, carrying the joined system prompt.

        Every ``system_context`` implementation contributes one fragment; the
        non-``None`` fragments join with a blank line, in the order pluggy
        delivers them. The spec is frozen, so a contributing turn gets a copy
        and a turn with no contributors keeps the driver's spec untouched --
        the loop stores neither, exactly as it stores no other per-turn state.
        The working directory is the session's ``cwd`` when set, else the
        assembly root, else the process working directory -- the same tree
        the turn's tools and command rules resolve against.

        ``tool_guidance`` implementations receive the effective tool names
        after ``tools_exclude``, so guidance for an excluded tool can be left
        out; the surviving lines join into the final ``# tool guidance``
        fragment, and no fragment is added when none survives.
        """
        caller = getattr(ctx.hook, "system_context", None)
        root = working_root(session.cwd or "", getattr(ctx, "root", None))
        fragments = (
            [fragment for fragment in caller(root=root, session=session, spec=spec) if fragment]
            if caller is not None
            else []
        )
        guidance = getattr(ctx.hook, "tool_guidance", None)
        if guidance is not None and self._tool_guidance:
            tool_names = frozenset(
                tool.name for tool in self._toolset(ctx, session, spec)
            )
            lines = [
                line
                for batch in guidance(session=session, spec=spec, tools=tool_names)
                for line in batch
                if line.strip()
            ]
            if lines:
                fragments.append("# tool guidance\n\n" + "\n".join(lines))
        if not fragments:
            return spec
        return msgspec.structs.replace(spec, system="\n\n".join(fragments))

    def tools(
        self, ctx: Context, session: Session, spec: ModelSpec
    ) -> tuple[Tool, ...]:
        """The tools a turn's model may call: the aggregation with the
        profile's exclusions applied.

        The ``Toolset`` capability. A listing of the tools goes through here,
        so it names what the model can call rather than what the tool plugins
        contribute.
        """
        return self._toolset(ctx, session, spec)

    def _toolset(
        self, ctx: Context, session: Session, spec: ModelSpec
    ) -> tuple[Tool, ...]:
        """The aggregated toolset for one model call, read fresh each round.

        Not cached: tool plugins may set up after the loop, and aggregation
        must see the final state. ``session`` and ``spec`` are the call's
        conversation and resolved model, so a contributor may specialize its
        tools on either. A pluggy call is cheap; flattening keeps the callers
        on plain tuples instead of one list per contributor. Names in
        ``tools_exclude`` are dropped after aggregation: a name nothing
        contributes is ignored, and the model never sees the tool's schema.
        """
        caller = getattr(ctx.hook, "tools", None)
        if caller is None:
            return ()
        return tuple(
            tool
            for ts in caller(session=session, spec=spec)
            for tool in ts
            if tool.name not in self._tools_exclude
        )

    def _consult_guard(self, ctx: Context, snapshot: TurnSnapshot) -> TurnVerdict | None:
        """Fold every turn guard's verdict into the turn's one decision.

        Composition is the loop's job: ``"stop"`` beats every ``"nudge"``,
        ``"nudge"`` beats ``None``, and ``None`` declines. The scan returns on
        the first stop wherever it sits in the delivery order; otherwise the
        first nudge is the answer. A hook with no implementations declines.
        """
        caller = getattr(ctx.hook, "turn_guard", None)
        if caller is None:
            return None
        chosen: TurnVerdict | None = None
        for verdict in caller(snapshot=snapshot):
            if verdict is None:
                continue
            if verdict.action == "stop":
                return verdict
            if chosen is None and verdict.action == "nudge":
                chosen = verdict
        return chosen

    def _consult_notes(
        self, ctx: Context, session: Session, spec: ModelSpec, *, calls: Sequence[RoundCall]
    ) -> str:
        """Gather every notes hook's guidance for the call about to be made.

        Every implementation sees the session, the spec the call runs with and
        the previous round's executed calls -- empty before the first call --
        and answers a text or ``None``; the non-``None`` texts join with a
        blank line, in the order pluggy delivers them, and an empty string
        means nothing rides. A relay nobody declared is absent, so an assembly
        with no notes contributor stages no note. The caller stages the result
        on the nudge seam -- guidance first, then a nudge already waiting --
        as one user-role call-time message (agent provenance) the next call
        alone sees; it never reaches the ledger.
        """
        caller = getattr(ctx.hook, "turn_notes", None)
        if caller is None:
            return ""
        return "\n\n".join(filter(None, caller(session=session, spec=spec, calls=calls)))

    def _observe(
        self,
        calls: Sequence[tuple[ToolCall, str]],
        seen: dict[tuple[str, str], int],
        result_digests: set[str],
        unchanged_seen: dict[tuple[str, str], int],
        *,
        waiting: bool = False,
    ) -> list[ToolObservation]:
        """One batch's turn-guard observations, advancing the repeat record.

        Each call is compared with what the turn already saw -- the same
        ``(tool, arguments)`` pair, the same result text -- before the
        observation joins the record, so a first occurrence is never flagged
        as a repeat. Returns the observations in call order.

        ``waiting`` says a background job was live when the batch landed: the
        round was the turn waiting on work, so the batch is observed but does
        not advance the record. The same ``task status`` poll repeated while
        a job runs is the intended way to watch it, not a stall; recorded, it
        would raise the repeat count to the guard's stop threshold while the
        job still runs, and trip it the moment the job ended. A read answered
        with the unchanged-digest line is the same kind of call -- the tool
        charged nothing for it -- but only for ``_UNCHANGED_EXEMPT`` reads of
        one call: beyond that the model is re-reading in a loop, and the
        record counts again.
        """
        observations: list[ToolObservation] = []
        for call, result in calls:
            stripped = result.strip()
            args_digest = digest(f"{call.name}\0{call.arguments}")
            try:
                arguments = json.loads(call.arguments)
            except ValueError:
                arguments = None
            command = ""
            if isinstance(arguments, dict) and isinstance(arguments.get("command"), str):
                command = arguments["command"][:200]
            result_digest = digest(result)
            count = seen.get((call.name, args_digest), 0)
            repeat = count > 0
            duplicate_result = result_digest in result_digests
            no_info = _no_info(stripped)
            unchanged = stripped.startswith(_UNCHANGED_PREFIX)
            exempt = False
            if unchanged:
                uses = unchanged_seen.get((call.name, args_digest), 0) + 1
                unchanged_seen[(call.name, args_digest)] = uses
                exempt = uses <= _UNCHANGED_EXEMPT
            neutral = _neutral(stripped) or unchanged
            ok = not (
                repeat
                or duplicate_result
                or no_info
                or _failed_exit(stripped)
                or neutral
            )
            if not waiting and not exempt:
                seen[(call.name, args_digest)] = count + 1
                result_digests.add(result_digest)
            observations.append(
                ToolObservation(
                    tool=call.name,
                    args_digest=args_digest,
                    result_digest=result_digest,
                    result_head=_clip(result),
                    repeat=repeat,
                    duplicate_result=duplicate_result,
                    no_info=no_info,
                    ok=ok,
                    neutral=neutral,
                    unchanged=unchanged,
                    command=command,
                )
            )
        return observations

    async def _run_batch(
        self,
        ctx: Context,
        session: Session,
        calls: Sequence[ToolCall],
        tools: Sequence[Tool],
        batch: _Batch,
        model: Model,
        spec: ModelSpec,
    ) -> list[tuple[ToolCall, str]]:
        """One tool round, in two phases: resolve every call in order -- policy,
        arguments, gate, review -- then run the approved ones together.

        The reply's containment comes first, before any call resolves: a call
        past ``reply_tool_calls`` is dropped -- its result text says so, the
        first dropped call at length -- and an exact repeat of an earlier call
        in the same reply, same name and arguments, never resolves or runs
        again; it reuses the original's result, a note naming the call
        appended, composed once the original has landed. Dropped calls and
        repeats get their started/finished pair like any refusal, so the rail
        and the trace stay complete. A turn interrupted before a repeat's text
        composes fills it like any unanswered call.

        Phase 1 is strictly serial, so approvals and reviews never overlap:
        each refusal lands in the batch ledger right away, each approval yields
        a plan. Phase 2 runs the plans as task-group children; every child
        emits its own started/finished events and lands its result in its
        call's slot, and the group closes only once every child has stopped.
        When it does, the batch lands in call order -- refusals and results
        interleaved by the call's position, whoever finished first -- and the
        batch state empties, so the turn's repair pass later finds nothing in
        flight. Returns every call with its final result -- refusals included
        -- so the turn guard sees the round whole.
        """
        batch.calls = tuple(calls)
        batch.results = [None] * len(batch.calls)
        plans: list[tuple[int, _Plan]] = []
        # The reply's containment, before any call resolves. A call past the
        # cap is dropped outright. An exact repeat of an earlier call -- same
        # name, same arguments -- never resolves or runs again: it reuses that
        # call's result, so a reply carrying one call a thousand times runs it
        # once. ``firsts`` maps each pair to its first call's position;
        # ``reuses`` pairs each repeat position with its original's, in call
        # order, their texts composed once the originals have landed.
        cap = self._reply_tool_calls
        dropped = max(len(calls) - cap, 0)
        firsts: dict[tuple[str, str], int] = {}
        reuses: list[tuple[int, int]] = []
        for position, call in enumerate(batch.calls):
            resolved: str | _Plan
            if position >= cap:
                resolved = _cap_exceeded(cap, dropped) if position == cap else _REPLY_CAP_DROPPED
            elif (first_position := firsts.get((call.name, call.arguments))) is not None:
                reuses.append((position, first_position))
                continue
            else:
                firsts[(call.name, call.arguments)] = position
                resolved = await self._resolve(ctx, session, call, tools, model, spec)
            if isinstance(resolved, str):
                # A refusal -- or a dropped call's marker -- is still an event
                # the front must show: the call happened, and the operator saw
                # (or caused) its answer.
                await self._settled(ctx, session, call, resolved, "denied")
                batch.results[position] = _ledger_result(resolved, self._tool_result_chars)
            else:
                plans.append((position, resolved))
        if plans:
            async with anyio.create_task_group() as tg:
                for position, plan in plans:
                    tg.start_soon(self._run_one, ctx, session, plan, position, batch.results)
        for position, first_position in reuses:
            # The repeat's text is its original's result with the note
            # appended: what the model would have seen again, and why this is
            # a copy rather than a second run.
            first = batch.calls[first_position]
            original = batch.results[first_position]
            assert original is not None, "the original call's result has landed"
            reused = f"{original}\n{_DUPLICATE_NOTE.format(id=first.id)}"
            await self._settled(ctx, session, batch.calls[position], reused, "succeeded")
            batch.results[position] = reused
        landed: list[tuple[ToolCall, str]] = []
        for call, result in zip(batch.calls, batch.results, strict=True):
            assert result is not None, "every call in a delivered batch has a result"
            session.append(
                msgspec.structs.replace(
                    Message.tool(call.id, result), timestamp=time.time()
                )
            )
            landed.append((call, result))
        batch.calls = ()
        batch.results = []
        return landed

    async def _run_one(
        self,
        ctx: Context,
        session: Session,
        plan: _Plan,
        position: int,
        results: list[str | None],
    ) -> None:
        """One approved call as a task-group child: its events, its run, its
        result. The tool's exception becomes the result text, never an escape.
        After the run returns there is no further checkpoint, so cancellation
        cannot split the finish from the store: a TOOL_FINISHED always has its
        result in ``results``. Single-threaded trio tasks make the shared
        slots safe without locks."""
        call = plan.call
        started = time.monotonic()
        projection = self._projection
        if projection is not None:
            with contextlib.suppress(Exception):
                await projection.tool_started(ctx, session, call, plan.arguments)
        ctx.emit(
            Event(
                kind=EventKind.TOOL_STARTED,
                detail={"call": call.id, "tool": call.name, "args": _clip(call.arguments, _ARGS_CLIP)},
            )
        )
        try:
            answer = await plan.tool.run(plan.arguments)
        except anyio.get_cancelled_exc_class():
            if projection is not None:
                projection.mark_tool_interrupted(session.id, call.id, plan.arguments)
            raise
        except Exception as exc:
            answer = f"(error: {exc})"
        result = str(answer)
        duration = round(time.monotonic() - started, 3)
        ctx.emit(
            Event(
                kind=EventKind.TOOL_FINISHED,
                detail={
                    "call": call.id,
                    "tool": call.name,
                    "result": _clip(result, _RESULT_CLIP),
                    "duration": duration,
                },
            )
        )
        if projection is not None:
            phase = "failed" if result.startswith("(error: ") else "succeeded"
            with contextlib.suppress(Exception):
                await projection.tool_finished(
                    ctx, session, call, plan.arguments, result, duration, phase
                )
        results[position] = _ledger_result(result, self._tool_result_chars)

    async def _settled(
        self, ctx: Context, session: Session, call: ToolCall, result: str, phase: str
    ) -> None:
        """One call answered without running -- a refusal, a dropped call, a
        duplicate's reused result -- still gets its started/finished pair: the
        call happened, and the operator must see its answer like any refusal's.
        Nothing is timed: nothing ran."""
        ctx.emit(
            Event(
                kind=EventKind.TOOL_STARTED,
                detail={"call": call.id, "tool": call.name, "args": _clip(call.arguments, _ARGS_CLIP)},
            )
        )
        ctx.emit(
            Event(
                kind=EventKind.TOOL_FINISHED,
                detail={"call": call.id, "tool": call.name, "result": _clip(result, _RESULT_CLIP)},
            )
        )
        projection = self._projection
        if projection is not None:
            arguments = _parsed_arguments(call)
            with contextlib.suppress(Exception):
                await projection.tool_finished(
                    ctx, session, call, arguments, result, None, phase
                )

    async def _resolve(
        self,
        ctx: Context,
        session: Session,
        call: ToolCall,
        tools: Sequence[Tool],
        model: Model,
        spec: ModelSpec,
    ) -> str | _Plan:
        """One call through policy, review and gate, without running anything
        -- the serial phase of a batch. Every refusal -- unknown name, bad,
        missing or unknown arguments, policy deny, ``ask`` with no gate, the
        operator's
        no, a ``deny`` review, an ``ask`` review refused or escalated with no gate
        -- comes back as the final result text. An alias the tool declares is
        mapped onto its canonical name before the argument checks, so a call
        a model sent under the prior's name runs like the canonical one. A
        reviewer's pass is the
        approval: it short-circuits the gate, so an ``ask``-policy call runs
        with no operator prompt. Anything short of a pass -- no reviewer, a
        failing one -- falls through to the gate. A call that passes
        everything returns the plan the execution phase runs. Reviews and
        gate asks happen here, strictly one call at a time."""
        tool = next((t for t in tools if t.name == call.name), None)
        if tool is None:
            return f"(unknown tool: {call.name})"
        try:
            arguments = json.loads(call.arguments)
        except ValueError as exc:
            return f"(invalid arguments: {exc})"
        if not isinstance(arguments, dict):
            return "(invalid arguments: the arguments must be a JSON object)"
        arguments = _with_aliases(tool, arguments)
        refusal = (
            _missing_arguments(tool, arguments)
            or _unknown_argument(tool, arguments)
            or _invalid_argument_type(tool, arguments)
        )
        if refusal is not None:
            return refusal
        policy = self.tool_policy(call.name, tool)
        if policy == "deny":
            return f"(denied: {call.name})"
        command = arguments.get("command")
        if isinstance(command, str):
            root = working_root(session.cwd, getattr(ctx, "root", None))
            try:
                command_dir = work_dir(arguments, root)
            except ValueError:
                command_dir = root
            verdict = self._command_verdict(command, cwd=command_dir, root=root)
            if verdict is not None:
                action, rule = verdict
                if action == "deny":
                    return f"(denied: {call.name} by rule {rule})"
                self._report_review(ctx, call, f"allowed by rule {rule}")
                return _Plan(call=call, tool=tool, arguments=arguments)
            hooked = await self._command_hook(ctx, call, tool, arguments, command)
            if hooked is not None:
                return hooked
        # Review comes before the gate: a reviewer that clears the call is the
        # approval, so no operator prompt follows. Anything short of a clear
        # -- no verdict, an unavailable reviewer -- falls back to the normal
        # approval path below; only the reviewer's own ask consults the gate
        # itself, carrying its reason.
        if not tool.read_only:
            cleared = await self._review(ctx, session, call, tool, arguments, model, spec)
            if isinstance(cleared, str):
                return cleared
            if cleared:
                return _Plan(call=call, tool=tool, arguments=arguments)
        if policy == "ask":
            scope = (session.id, call.name)
            if scope in self._always:
                return _Plan(call=call, tool=tool, arguments=arguments)
            question = _approval_preview(call.name, arguments, call.arguments)
            seat = ctx.try_select(ApprovalSeat)
            projection = self._projection
            pending = None
            if seat is None and projection is not None:
                with contextlib.suppress(Exception):
                    pending = await projection.request_approval(
                        ctx,
                        session,
                        call,
                        question,
                        read_only=bool(tool.read_only),
                    )
            if seat is not None or pending is not None:
                self._report_review(ctx, call, f"approval required: {call.name}")
                if seat is not None:
                    reply = await seat.ask(call.name, question)
                    decision = "allowed" if reply.decision in ("allow", "always") else "denied"
                    note = reply.note if reply.decision == "deny" else ""
                else:
                    assert pending is not None and projection is not None
                    projection.turn_state(session.id, state="waiting_approval")
                    await pending.event.wait()
                    projection.turn_state(session.id, state="thinking")
                    decision = pending.decision
                    note = pending.note if decision == "denied" else ""
                if decision in ("allowed", "always"):
                    if decision == "always":
                        self._always.add(scope)
                    return _Plan(call=call, tool=tool, arguments=arguments)
                denial = _denied_by_operator(note)
                self._report_review(ctx, call, denial)
                return denial
            denial = f"(denied: {call.name} needs approval and no UI is attached)"
            self._report_review(ctx, call, denial)
            return denial
        return _Plan(call=call, tool=tool, arguments=arguments)

    def _command_verdict(
        self, command: str, *, cwd: Path, root: Path | None = None
    ) -> tuple[str, str] | None:
        """The command rules' verdict on one command string, or ``None`` when
        no rule speaks: deny when any subcommand matches a deny rule in its
        directory, allow when every subcommand matches an allow rule in its
        own. ``cwd`` is the directory the command runs in -- the walk starts
        there and tracks ``cd`` -- and ``root`` is the project base relative
        ``path`` scopes resolve against; a missing ``root`` falls back to the
        assembly root, then the process working directory. The walk tracks
        ``cd`` -- ``cd /tmp && rm x`` evaluates ``rm`` under /tmp -- and an
        unresolvable directory matches nothing scoped. Each subcommand matches
        the rules in its views: the raw form, ``python -m``'s module form --
        ``python -m pytest`` matches the ``pytest:*`` heads as ``pytest`` and
        still matches ``python:*`` raw -- and, under PowerShell, the invoked
        form that strips a leading call or dot-source operator and the first
        token's quotes (``& Remove-Item ...``, ``& 'Remove-Item' ...``,
        ``. cmd``), deny and allow alike. Rules match case-insensitively under
        PowerShell, whose cmdlets and parameters are caseless, and
        case-sensitively under bash. Only the rules' view changes, the command
        that runs and the rule hooks keep what the model wrote. The harmless
        stream moves (``2>&1``, ``>/dev/null`` and friends; under PowerShell
        ``2>&1`` and ``2>$null``) are skipped by the splitter at unquoted,
        unescaped positions -- it would otherwise cut ``2>&1`` at its ``&`` --
        so they no longer disqualify an allow match; a redirect that writes a
        file, an input redirection or a substitution still does: process
        substitution ``<(...)`` runs a command. Deny rules run over every
        subcommand before an allow match or a disqualifying redirect can stop
        the walk. ``None`` falls through to the rule hooks, review and the
        gate."""
        name = self._shell or shell_name()
        caseless = name == "powershell"
        subs = _subcommands(command, shell=name)
        home = (
            Path(root)
            if root is not None
            else (self._root if self._root is not None else Path.cwd())
        )
        located: list[tuple[str, Path | None]] = []
        walk: Path | None = Path(cwd)
        for sub in subs:
            located.append((sub, walk))
            walk = _walk_dirs(sub, walk, caseless=caseless)
        forms_by_sub: list[tuple[str, Path | None, tuple[str, ...]]] = []
        for sub, here in located:
            views: list[str] = []
            for base in invoked_views(sub, shell=name):
                if base not in views:
                    views.append(base)
            for base in tuple(views):
                module = _module_form(base)
                if module not in views:
                    views.append(module)
            forms_by_sub.append((sub, here, tuple(views)))
        for _, here, forms in forms_by_sub:
            for rule in self._denies:
                if any(_rule_matches(rule.command, form, caseless=caseless) for form in forms) and _in_scope(rule.path or None, here, home):
                    return "deny", rule.command
        first = ""
        for sub, here, forms in forms_by_sub:
            if ">" in sub or "<" in sub or "$(" in sub or "`" in sub:
                return None
            for rule in (*self._allows, *(_BUILTIN_ALLOWS[name] if self._builtin_rules else ())):
                if any(_rule_matches(rule.command, form, caseless=caseless) for form in forms) and _in_scope(rule.path or None, here, home):
                    first = first or rule.command
                    break
            else:
                return None
        return ("allow", first) if first else None

    async def _command_hook(self, ctx: Context, call: ToolCall, tool: Tool, arguments: dict[str, Any], command: str) -> str | _Plan | None:
        """One command through the rule-hook extension point, between the
        static rules and the review -- plugins' deterministic answers for the
        commands they know. Delivery order, first ``allow``/``deny`` wins:
        ``deny`` refuses with its reason, ``allow`` approves; an ``ask`` or
        any other verdict is a decline and the walk goes on; ``None``
        declines; a failure reports in-band and steps past -- a broken hook
        must not stop the agent and never approves in its place."""
        caller = getattr(ctx.hook, "command_rule", None)
        if caller is None:
            return None
        # One coroutine per implementation, in pluggy's delivery order; the
        # while pops off what it awaits, so the finally closes whatever a
        # failure leaves behind -- a coroutine nobody awaits warns on
        # collection. Cancellation at the await is the turn watcher's, and the
        # finally runs on its way out too.
        answers = list(caller(command=command))
        try:
            while answers:
                verdict = await answers.pop(0)
                if verdict is not None and verdict.verdict in ("allow", "deny"):
                    break
            else:
                return None
        except Exception as exc:
            self._report_review(ctx, call, f"command rule hook failed: {exc}")
            return None
        finally:
            for leftover in answers:
                leftover.close()
        if verdict.verdict == "deny":
            reason = f": {verdict.reason}" if verdict.reason else ""
            return f"(denied: {call.name} by hook{reason})"
        note = f": {verdict.reason}" if verdict.reason else ""
        self._report_review(ctx, call, f"allowed by hook{note}")
        return _Plan(call=call, tool=tool, arguments=arguments)

    def _report_review(self, ctx: Context, call: ToolCall, text: str) -> None:
        """One REVIEW line about a call, clipped like every subscriber payload.

        The gate path has one too: a consultation carries its reason and a
        refusal its denial text, so the trace shows why a call paused and why
        it was refused. Best-effort -- a poisoned bus must not turn a report
        into the exception that replaces the decision it describes.
        """
        with contextlib.suppress(Exception):
            ctx.emit(
                Event(kind=EventKind.REVIEW, detail={"call": call.id, "text": _clip(text)})
            )

    async def _review(
        self,
        ctx: Context,
        session: Session,
        call: ToolCall,
        tool: Tool,
        arguments: dict[str, Any],
        model: Model,
        spec: ModelSpec,
    ) -> str | bool | None:
        """One call through the review extension point, before the gate --
        fail-open by contract.

        No plugin registered the ``review_tool`` hookspec: nothing is reviewed
        and this answers ``None`` -- the normal approval path decides.
        Otherwise the coroutines pluggy delivers are awaited one by one, in
        delivery order, and the first non-``None`` verdict wins: ``deny`` is
        the denial text that becomes the call's result; ``ask`` re-consults
        the operator through the gate, whatever the call's original approval
        path -- the reviewer's reason rides the question, a yes answers
        ``True`` (the gate was consulted, nothing re-asks), a no or a no-UI
        escalation refuses the call; ``allow`` -- or anything else -- answers
        ``True`` and leaves one ``REVIEW`` line, the pass's only visible
        trace, since a judged call and an unreviewed one would otherwise look
        alike. ``None`` declines silently, no event. A failure -- a provider
        error, an unparsable verdict -- emits one ``REVIEW`` report naming the
        call and answers ``None``: a broken reviewer reports and gets out of
        the way, it never stops the agent and never approves for it.
        """
        caller = getattr(ctx.hook, "review_tool", None)
        if caller is None:
            return None
        # One coroutine per implementation, in pluggy's delivery order; the
        # while pops off what it awaits, so the finally closes whatever a
        # failure leaves behind -- a coroutine nobody awaits warns on
        # collection. Cancellation at the await is the turn watcher's, and the
        # finally runs on its way out too.
        answers = list(caller(call=call, tool=tool, arguments=arguments, model=model, spec=spec))
        verdict: ToolVerdict | None = None
        try:
            while answers:
                verdict = await answers.pop(0)
                if verdict is not None:
                    break
        except Exception as exc:
            # Best-effort: on an already-fatal bus the emit itself raises, and
            # the report must never replace the proceed the contract ends in.
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.REVIEW,
                        detail={"call": call.id, "text": _clip(f"(auto-review unavailable: {exc})")},
                    )
                )
            return None
        finally:
            for leftover in answers:
                leftover.close()
        if verdict is None:
            return None
        if verdict.verdict == "deny":
            return f"(auto-review denied: {verdict.reason or 'no reason given'})"
        if verdict.verdict == "ask":
            # The reviewer is suspicious but not certain: a human decides.
            # Whatever approval path brought the call here, the approval
            # surface asks again -- and an escalation with no UI must not
            # silently pass.
            scope = (session.id, tool.name)
            if scope in self._always:
                # The operator already granted "always" for this tool on an
                # earlier ask: the rest of the run skips the prompt too.
                return True
            seat = ctx.try_select(ApprovalSeat)
            projection = self._projection
            reason = _clip(verdict.reason or "reviewer wants a human confirm")
            question = (
                f"{_approval_preview(tool.name, arguments, call.arguments)}"
                f" — auto-review: {reason}"
            )
            pending = None
            if seat is None and projection is not None:
                with contextlib.suppress(Exception):
                    pending = await projection.request_approval(
                        ctx,
                        session,
                        call,
                        question,
                        read_only=bool(tool.read_only),
                    )
            if seat is None and pending is None:
                denial = f"(auto-review escalated: {tool.name} needs approval and no UI is attached)"
                self._report_review(ctx, call, denial)
                return denial
            # The approval path leaves a trail too: the bar carries the full
            # question on the resource path, so the transcript keeps one short
            # line naming the call; a seat prompt carries the reason itself.
            if pending is not None:
                self._report_review(ctx, call, f"approval required: {tool.name}")
            else:
                self._report_review(
                    ctx,
                    call,
                    f"approval required: {verdict.reason or 'reviewer wants a human confirm'}",
                )
            if seat is not None:
                reply = await seat.ask(tool.name, question)
                allowed = reply.decision in ("allow", "always")
                note = reply.note if reply.decision == "deny" else ""
            else:
                assert pending is not None and projection is not None
                projection.turn_state(session.id, state="waiting_approval")
                await pending.event.wait()
                projection.turn_state(session.id, state="thinking")
                if pending.decision == "always":
                    self._always.add(scope)
                allowed = pending.decision in ("allowed", "always")
                note = pending.note if pending.decision == "denied" else ""
            if not allowed:
                denial = _denied_by_operator(note)
                self._report_review(ctx, call, denial)
                return denial
            # The approval surface was consulted here; the caller must not ask again.
            return True
        # A pass is the approval: the call runs without the operator prompt.
        # One REVIEW line records it -- the pass leaves no other trace, so
        # without it a judged call and an unreviewed one would look alike.
        with contextlib.suppress(Exception):
            ctx.emit(
                Event(
                    kind=EventKind.REVIEW,
                    detail={
                        "call": call.id,
                        "text": _clip(
                            f"auto-review allowed {tool.name}"
                            + (f" — {verdict.reason}" if verdict.reason else "")
                        ),
                    },
                )
            )
        return True

    async def _review_finish(
        self,
        ctx: Context,
        session: Session,
        spec: ModelSpec,
        reply: Message,
        model: Model,
        *,
        closing: bool = False,
    ) -> str | None:
        """One candidate final answer through the finish extension point.

        No plugin registered the ``review_finish`` hookspec: nothing reviews
        the reply and this answers ``None`` -- it commits. Otherwise the
        coroutines pluggy delivers are awaited one by one, in delivery order,
        and the first non-``None`` answer wins: a non-empty string is the
        corrective text that replaces the reply, an empty string is a
        decline. The turn's adapter rides along so a reviewer may call a
        model the same turn used. ``closing`` tells the implementation this is
        the capilogue's close: a correction then rejects the close rather
        than asking for another call. A failure -- a provider error, a broken
        implementation -- emits one ``ERROR`` with category ``finish_gate``
        and answers ``None``: the gate is fail-open, a broken review must not
        hold a turn open, and the reply it could not review is accepted.
        """
        # ``getattr`` on the context, not on ``ctx.hook``: a caller holding a
        # minimal double -- the direct ``_capilogue`` tests -- has no relay.
        hook = getattr(ctx, "hook", None)
        caller = getattr(hook, "review_finish", None)
        if caller is None:
            return None
        # One coroutine per implementation, in pluggy's delivery order; the
        # while pops off what it awaits, so the finally closes whatever a
        # failure leaves behind -- a coroutine nobody awaits warns on
        # collection. Collection sits inside the guard as well: a relay that
        # raises while handing out coroutines is a broken gate, not a broken
        # turn. Cancellation at the await is the turn watcher's, and the
        # finally runs on its way out too.
        answers: list[Any] = []
        correction: str | None = None
        try:
            answers = list(
                caller(
                    session=session,
                    spec=spec,
                    reply=reply,
                    model=model,
                    closing=closing,
                )
            )
            while answers:
                correction = await answers.pop(0)
                if correction is not None:
                    break
        except Exception as exc:
            # Best-effort: on an already-fatal bus the emit itself raises, and
            # the report must never replace the commit the contract ends in.
            with contextlib.suppress(Exception):
                ctx.emit(
                    Event(
                        kind=EventKind.ERROR,
                        detail={
                            "category": "finish_gate",
                            "text": _clip(f"(finish review unavailable: {exc})"),
                        },
                    )
                )
            return None
        finally:
            for leftover in answers:
                leftover.close()
        return correction or None

    def _close_unanswered(self, session: Session) -> None:
        """Close an interrupted turn whose human prompt never got a reply.

        A cancel before the first assistant reply lands leaves the ledger
        ending on the human message: the next request would carry it as
        pending work and the model could resume the cancelled task. A
        placeholder assistant message closes the prompt so the next one
        stands alone. A turn that committed any assistant message -- or
        whose last word is a tool reply the repair already balanced --
        needs nothing here.
        """
        messages = session.messages
        if (
            messages
            and messages[-1].role == "user"
            and messages[-1].provenance is Provenance.HUMAN
        ):
            session.append(
                msgspec.structs.replace(
                    Message.agent("(turn interrupted)"), timestamp=time.time()
                )
            )

    def _repair(self, session: Session, batch: _Batch) -> None:
        """The interrupted turn's ledger pass: land whatever the in-flight
        batch finished -- completed-but-unappended results, in call order --
        then fill the still-missing calls with the reason. A batch that was
        delivered emptied itself on the way out, so on the normal path this
        touches nothing but the fill's unanswered scan, which also finds
        nothing."""
        for call, result in zip(batch.calls, batch.results, strict=True):
            if result is not None:
                session.append(
                    msgspec.structs.replace(
                        Message.tool(call.id, result), timestamp=time.time()
                    )
                )
        self._fill(session, "(turn interrupted)")

    def _fill(self, session: Session, reason: str) -> None:
        """Answer every still-unanswered tool call with ``reason``.

        Answers are matched inside each assistant message's own run of
        following tool replies, one reply per call: an id answered in an
        earlier round never covers a call reusing it here. Walking in order
        means an earlier round's unanswered calls fill first, keeping the
        ledger in conversation order.
        """
        messages = list(session.messages)
        for index, message in enumerate(messages):
            if not message.tool_calls:
                continue
            pending: list[str | None] = []
            following = index + 1
            while following < len(messages) and messages[following].role == "tool":
                pending.append(messages[following].tool_call_id)
                following += 1
            for call in message.tool_calls:
                if call.id in pending:
                    pending.remove(call.id)
                    continue
                session.append(
                    msgspec.structs.replace(
                        Message.tool(call.id, reason), timestamp=time.time()
                    )
                )
