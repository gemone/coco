"""Tool views for the built-in coding tools and the web tools.

The views are display-only: the result text -- not the view -- is what the
model reads, what the ledger keeps and what an export carries. Each view
names the headline, the status and the folded body a front's rail shows,
parsing the tool's own result shapes (an ``exit`` line, the repeat-read
digest, the digest footer under a read or a write, the diff a write result
carries, the ``(no matches)`` markers) out of the result the loop already
delivered. A result no branch can read still returns a view -- the display
layer never turns a result away -- and the loop's refusal wrappers (the
shared refusal prefixes, including auto-review denied, escalated and
unavailable) turn into the failed rail with the reason as the status.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from coco.api.hooks import TOOL_REFUSAL_PREFIXES, hookimpl, hookspec
from coco.api.text import clip

#: The neutral display data one tool call carries. Tool providers return it
#: through ``tool_view``; the agent loop projects it into a ``ToolCall``
#: resource's status without any shared presentation class.
@dataclass(frozen=True, slots=True)
class ToolDisplay:
    """The rail/banner data for one tool call: display-only, result text stays
    authoritative."""

    headline: str
    meta: str = ""
    body: str | None = None
    failed: bool = False
    detail: str = ""
    duration: float | None = None
    syntax: str = ""


class ToolDisplaySpec:
    """Extension point: contribute a neutral view for one tool call."""

    @hookspec
    def tool_view(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
    ) -> ToolDisplay | None:
        """Return this provider's display data, or ``None`` to decline."""


#: A headline clips at this many characters; a front may clip again to its
#: own rail width.
_HEADLINE_CHARS = 80

#: The shared refusal and failure wrappers -- including the auto-review
#: denied, escalated and unavailable results -- plus ``unknown task``, which
#: the ``task`` tool answers a bad id with: the rail should mark it the same
#: way.
_ERROR_PREFIXES = (*TOOL_REFUSAL_PREFIXES, "(unknown task: ")


def _collapse(command: str) -> str:
    """One space between the command's words: a rail row has no width for
    the shell's formatting."""
    return " ".join(command.split())


def _error(result: str) -> tuple[str, bool]:
    """(reason, True) when the result wears one of the refusal wrappers --
    the shared refusal prefixes plus ``unknown task``: the outer parens come
    off and the text inside is the reason a failed rail names. ("", False)
    leaves the result to the tool's own shapes."""
    if result.startswith(_ERROR_PREFIXES):
        inner = result[1:-1] if result.endswith(")") else result[1:]
        return inner.strip(), True
    return "", False


def _convention(
    headline: str,
    result: str | None,
    duration: float | None,
) -> ToolDisplay | None:
    """The branches every view shares: the running row sketches the call
    from its arguments, and a refusal wrapper returns the failed rail with
    the reason as its status. ``None`` hands the result on."""
    if result is None:
        return ToolDisplay(headline=headline, duration=duration)
    reason, failed = _error(result)
    if failed:
        return ToolDisplay(headline=headline, meta=reason, failed=True, duration=duration)
    return None


def _plain(text: str) -> bool:
    """Whether the body reads as plain text: no Markdown block marker, no
    inline link or tag. The extractor's output always carries at least one,
    so a body with none of them was never converted."""
    return not re.search(
        r"(^#{1,6} |^\s*[-*+] |^\s*\d+\.\s|^> |^\||```|\]\(|<[a-z][a-z0-9]*[ />])",
        text,
        re.MULTILINE,
    )


# --- the built-in tools -------------------------------------------------------


def _read_file(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``read_file``: the path, decorated with the mode the
    arguments name -- ``/{glob}``, `` ~pattern``, ``:offset[-end]`` -- with
    the full read's digest footer as the status and the text as the body."""
    path = str(arguments.get("path", ""))
    headline = path
    if "glob" in arguments:
        headline = f"{path}/{arguments['glob']}"
    elif "pattern" in arguments:
        headline = f"{path} ~{arguments['pattern']}"
    else:
        offset = arguments.get("offset")
        if offset is not None:
            headline = f"{path}:{offset}"
            limit = arguments.get("limit")
            if limit is not None and int(offset) > 0:
                headline += f"-{int(offset) + int(limit) - 1}"
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    meta, body, detail = "", None, ""
    if result == "(no matches)":
        meta, body = "(no matches)", None
    elif (digest := _UNCHANGED.search(result)) is not None:
        meta = f"unchanged · {digest[1]} lines · {digest[2]} bytes"
    else:
        lines, footer = _peel(result)
        text = "\n".join(lines)
        if footer is not None:
            meta = f"{footer[2]} lines · {footer[3]} bytes · sha256:{footer[1]}"
        body = text
        if "… (clipped at" in text:
            detail = f"{len(text.splitlines())} lines · clipped"
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS), meta=meta, body=body, detail=detail
    )


#: The repeat-read digest line, for the status that replaces the body.
_UNCHANGED = re.compile(
    r"\(unchanged since your earlier read of .+: (\d+) lines, (\d+) bytes"
)

#: The digest footer a full ``read_file`` ends with and every write result
#: carries: the file's sha256 prefix, line count and byte count.
_FOOTER = re.compile(r"^\(sha256:([0-9a-f]{16}), (\d+) lines, (\d+) bytes\)$")


def _peel(result: str) -> tuple[list[str], re.Match[str] | None]:
    """The result's lines without their digest footer, and the footer's match
    (``None`` when the result carries none). The last line of the footer's
    shape is the footer, so a note a write hook appended after it stays."""
    lines = result.split("\n")
    for index in range(len(lines) - 1, -1, -1):
        if (footer := _FOOTER.fullmatch(lines[index])) is not None:
            return [*lines[:index], *lines[index + 1 :]], footer
    return lines, None


def _write_file(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``write_file``: the path as headline, the result's
    first line minus its path as the status with the digest after it, the
    diff of an overwrite (and any hook note) as the folded body."""
    headline = str(arguments.get("path", ""))
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    head, _, rest = result.partition("\n")
    meta = ""
    if (written := _WRITE_RESULT.fullmatch(head)) is not None:
        meta = f"{written[1]} ({written[2]} lines, {written[3]} bytes)"
    body, meta = _fold(rest, meta)
    return ToolDisplay(headline=clip(headline, _HEADLINE_CHARS), meta=meta, body=body, syntax="diff")


#: The first line of the results ``write_file`` and ``edit_file`` answer
#: with; the status drops the path so it carries only the facts.
_WRITE_RESULT = re.compile(r"^(created|overwrote) .+ \((\d+) lines, (\d+) bytes\)$")
_EDIT_RESULT = re.compile(r"^edited .+ \((?:(\d+) replaced; )?(\d+) -> (\d+) lines\)$")


def _fold(rest: str, meta: str) -> tuple[str | None, str]:
    """A write result's lines after its head, as the fold body and the status
    addition: the digest footer moves to the status, the diff and any hook
    note stay in the body."""
    lines, footer = _peel(rest)
    if footer is not None:
        meta = f"{meta} · sha256:{footer[1]}" if meta else f"sha256:{footer[1]}"
    return "\n".join(lines).strip("\n") or None, meta


def _edit_file(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``edit_file``: the path as headline, the line delta
    -- with the replacement count under ``replace_all`` -- as the status with
    the digest after it, the diff the result carries (and any hook note) as
    the folded body. A result without a diff, from a transcript older than
    the shape, folds a small diff over the two argument strings instead."""
    path = str(arguments.get("path", ""))
    early = _convention(path, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    head, _, rest = result.partition("\n")
    meta = ""
    if (edited := _EDIT_RESULT.fullmatch(head)) is not None:
        meta = f"edited ({edited[2]} -> {edited[3]} lines)"
        if edited[1]:
            meta = f"edited ({edited[1]} replaced · {edited[2]} -> {edited[3]} lines)"
    body, meta = _fold(rest, meta)
    if body is None:
        old, new = arguments.get("old_string"), arguments.get("new_string")
        if isinstance(old, str) and isinstance(new, str):
            body = "\n".join(
                difflib.unified_diff(
                    old.splitlines(),
                    new.splitlines(),
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                    lineterm="",
                    n=2,
                )
            )
        body = body or None
    return ToolDisplay(headline=clip(path, _HEADLINE_CHARS), meta=meta, body=body, syntax="diff")


def _glob(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``glob``: the pattern as headline, the file count as
    the status, the listing as the folded body."""
    headline = str(arguments.get("pattern", ""))
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    if result == "(no matches)":
        return ToolDisplay(headline=clip(headline, _HEADLINE_CHARS), meta="no matches")
    lines = result.splitlines()
    if (stopped := _STOPPED_ENTRIES.search(result)) is not None:
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"{stopped[1]}+ files",
            body="\n".join(lines[:-1]) or None,
        )
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS), meta=f"{len(lines)} files", body=result
    )


#: The cap notes the listing tools append; the counts move to the status,
#: the notes leave the body.
_STOPPED_ENTRIES = re.compile(r"\(stopped at (\d+) entries\)")
_STOPPED_HITS = re.compile(r"\(stopped at (\d+) hits\)")
_SKIPPED = re.compile(r"\(skipped (\d+) oversized files?\)")


def _grep(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``grep``: the pattern -- with the searched path when
    one was named -- as headline, the hit count and the file count as the
    status, the hits as the folded body. The detail line stays the host's
    line count: the counts were on the rail twice."""
    pattern = str(arguments.get("pattern", ""))
    path = arguments.get("path")
    headline = f"{pattern} ~{path}" if path else pattern
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    if result == "(no matches)":
        return ToolDisplay(headline=clip(headline, _HEADLINE_CHARS), meta="no hits")
    hits = [line for line in result.splitlines() if not line.startswith("(")]
    stopped = _STOPPED_HITS.search(result)
    files = {line.split(":", 1)[0] for line in hits}
    meta = f"{stopped[1]}+ hits" if stopped else f"{len(hits)} hits"
    if hits:
        meta += f" · {len(files)} files"
    if (skipped := _SKIPPED.search(result)) is not None:
        meta += f" · skipped {skipped[1]} oversized"
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS),
        meta=meta,
        body="\n".join(hits) or None,
    )


def _run_command(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``run_command``: the collapsed command line as
    headline, the exit line on the rail, the output sections as the folded
    body -- under a first line naming the directory the command ran in,
    ``(in <path>)``, which every result carries on its head since
    ``cwd`` (results older than the shape fold without it). A non-zero
    exit marks the row failed -- a deliberate behavior change from the old
    prefix heuristics, one line to turn back (``failed = code is None``) if
    an operator prefers their ``grep 1`` green.

    A served call answers with the servant tool's name, a background start
    with the task line, a timeout with its seconds; a refusal wrapper never
    ran and falls to the shared convention."""
    headline = _collapse(str(arguments.get("command", "")))
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    first, _, tail = result.partition("\n")
    where = ""
    ran = _RAN_IN.fullmatch(first)
    if ran is not None:
        # The head line: its directory comes off, what remains is the line
        # the shapes below read.
        where = ran[2]
        first = ran[1] or ""
    if (served := _SERVED.fullmatch(first)) is not None:
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"→ {served[1]}",
            body=_ran_in(where, tail or None),
            duration=duration,
            syntax="text",
        )
    if first.startswith("task ") and first.endswith(": running"):
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=first,
            body=_ran_in(where, None),
            duration=duration,
            syntax="text",
        )
    lines = result.splitlines()
    if (timed_out := _TIMED_OUT.search(result)) is not None:
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"timed out after {timed_out[1]}s",
            body=_ran_in(where, _command_body(lines)),
            failed=True,
            duration=duration,
            syntax="text",
        )
    exit_line = next((match for line in lines if (match := _EXIT.match(line))), None)
    if exit_line is not None:
        code = int(exit_line[1])
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"exit {code}",
            body=_ran_in(where or exit_line[2] or "", _command_body(lines)),
            failed=code != 0,
            duration=duration,
            syntax="text",
        )
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS), duration=duration, syntax="text"
    )


#: The result shapes ``run_command`` answers with. A served line names the
#: servants in order and may carry the policy's note after an em dash; the
#: exit line may carry the directory after the code.
_EXIT = re.compile(r"^exit (-?\d+)(?: \(in (.*)\))?$")
_SERVED = re.compile(r"^\[served by (\w+(?:, \w+)*)(?: — [^\]]*)?\]$")
_TIMED_OUT = re.compile(r"\(timed out after ([\d.]+)s")

#: The directory a result's head line ends with: `` (in <path>)`` after the
#: head, or the whole line when no exit code preceded it. The head is the
#: line before it -- empty for the bare form.
_RAN_IN = re.compile(r"^(?:(.*) )?\(in (.+)\)$")


def _ran_in(where: str, body: str | None) -> str | None:
    """The fold body under its ``(in <path>)`` line; the body as it was when
    the result names no directory."""
    if not where:
        return body
    return f"(in {where})\n{body}" if body else f"(in {where})"


def _command_body(lines: list[str]) -> str | None:
    """The fold body for a finished command: the output sections, with the
    exit line on the rail and the timeout note on the status."""
    kept = [
        line
        for line in lines
        if not _EXIT.match(line) and not line.startswith("(timed out after ")
    ]
    while kept and kept[-1] == "":
        kept.pop()
    return "\n".join(kept) or None


def _task(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``task``: the action -- with the id, and the line
    count for ``logs`` -- as headline, the job's state as the status, the
    log tail or the listing as the folded body."""
    action = str(arguments.get("action", ""))
    task_id = str(arguments.get("id", ""))
    headline = f"{action} {task_id}".strip()
    if action == "logs" and arguments.get("lines") is not None:
        headline += f" · {arguments['lines']} lines"
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    if (running := _TASK_RUNNING.match(result)) is not None:
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS), meta=f"running · {running[3]}s"
        )
    if (exited := _TASK_EXITED.match(result)) is not None:
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"exited {exited[2]} · {exited[3]}s",
        )
    if (stopped := _TASK_STOPPED.match(result)) is not None:
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"stopped (exit {stopped[2]})",
        )
    if result == "(no tasks)":
        return ToolDisplay(headline=clip(headline, _HEADLINE_CHARS), meta="no tasks")
    lines = result.splitlines()
    if action == "list":
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS),
            meta=f"{len(lines)} tasks",
            body=result,
        )
    return ToolDisplay(headline=clip(headline, _HEADLINE_CHARS), body=result)


#: The result shapes the ``task`` tool answers with.
_TASK_RUNNING = re.compile(r"^task (\S+): running \(pid (\d+), (\d+)s\)$")
_TASK_EXITED = re.compile(r"^task (\S+): exited (-?\d+) after (\d+)s$")
_TASK_STOPPED = re.compile(r"^task (\S+): stopped \(exit (-?\d+)\)$")


def _web_fetch(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``web_fetch``: the URL minus its scheme as headline,
    the body size as the status, the page as the folded body. The
    no-content fallback names its retry pointer on the status; a rendered
    call marks it there too."""
    url = str(arguments.get("url", ""))
    rendered = bool(arguments.get("render", False))
    headline = _SCHEME.sub("", url)
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    if result.startswith("(web_fetch:"):
        meta = "no content"
        if not rendered:
            meta += " · retry render=true"
        return ToolDisplay(
            headline=clip(headline, _HEADLINE_CHARS), meta=meta, body=result, duration=duration
        )
    if _plain(result):
        meta = "plain text"
    else:
        meta = f"{len(result)} chars"
        if rendered:
            meta += " · rendered"
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS), meta=meta, body=result, duration=duration
    )


#: The URL's scheme, dropped from the headline: the host part carries the
#: address a reader needs.
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://")


def _web_search(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``web_search``: the query as headline, the result
    count as the status, the title-url lines as the folded body."""
    headline = str(arguments.get("query", ""))
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    if result == "(web_search: no results)":
        return ToolDisplay(headline=clip(headline, _HEADLINE_CHARS), meta="no results")
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS),
        meta=f"{len(result.splitlines())} results",
        body=result,
        duration=duration,
    )


#: The source tag ``shell_help`` leads a result with: ``[man] ls``, ``[help]
#: cd``, ``[Get-Help] Get-ChildItem``, ``[tldr: common/ls.md]``.
_HELP_SOURCE = re.compile(r"^\[([^\]]+)\] ?(.*)")


def _shell_help(
    arguments: Mapping[str, Any], result: str | None, duration: float | None
) -> ToolDisplay:
    """The rail row for ``shell_help``: the command as headline, the source
    it was read from as the status, the documentation as the folded body."""
    headline = str(arguments.get("command", ""))
    early = _convention(headline, result, duration)
    if early is not None:
        return early
    assert isinstance(result, str)
    first = result.partition("\n")[0]
    source = _HELP_SOURCE.fullmatch(first)
    meta = f"via {source[1]}" if source is not None else ""
    return ToolDisplay(
        headline=clip(headline, _HEADLINE_CHARS),
        meta=meta,
        body=result,
        duration=duration,
        syntax="text",
    )


#: The built-in and web dispatch tables: a name the module knows gets its
#: view, any other name declines to the generic rail.
_BUILTIN_VIEWS: dict[str, Callable[[Mapping[str, Any], str | None, float | None], ToolDisplay]] = {
    "read_file": _read_file,
    "write_file": _write_file,
    "edit_file": _edit_file,
    "run_command": _run_command,
    "task": _task,
    "glob": _glob,
    "grep": _grep,
    "shell_help": _shell_help,
}

_WEB_VIEWS: dict[str, Callable[[Mapping[str, Any], str | None, float | None], ToolDisplay]] = {
    "web_fetch": _web_fetch,
    "web_search": _web_search,
}


class ToolDisplays:
    """The built-in tools' views through the tool-view extension point.

    Dispatch is by tool name; a name the module does not know declines, so
    a third-party tool keeps the front's generic rail.
    """

    @hookimpl
    def tool_view(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
    ) -> ToolDisplay | None:
        view = _BUILTIN_VIEWS.get(tool)
        if view is None:
            return None
        return view(arguments, result, duration)


class WebViews:
    """The web tools' views through the tool-view extension point, merged
    with the coding tools into one distribution and two extensions."""

    @hookimpl
    def tool_view(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: str | None,
        duration: float | None,
    ) -> ToolDisplay | None:
        view = _WEB_VIEWS.get(tool)
        if view is None:
            return None
        return view(arguments, result, duration)
