"""Where learning reads from.

Three built-in sources, each an adapter over one tool's local session store:

``claude``
    Claude Code's transcripts: ``<claude dir>/<encoded cwd>/*.jsonl``, one
    JSON object per line. Only user and assistant text survives; sidechains,
    meta entries, tool results and injected scaffolding are skipped.

``opencode``
    OpenCode's SQLite database: sessions whose ``directory`` is the working
    tree, their messages and text parts. Read-only.

``shell``
    ``.zsh_history`` / ``.bash_history`` command lines. Shell history carries
    no working directory, so these records are labelled as project-agnostic;
    the source is off by default for that reason.

Every adapter is incremental: it reads from the cursor the previous scan left
and returns the new cursor with the records. The caller writes the records
first and commits the cursor after, so a failed write costs a re-read, never
a hole.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from coco.auto_learning.text import clip, injected, redact

#: Bounds per record, so one pasted document cannot dominate a scan.
USER_CHARS = 4_000
ASSISTANT_CHARS = 1_500
COMMAND_CHARS = 500

#: A user line that reads like a choice, a rule or a preference. The flag is a
#: hint for the summarizer, never a filter: an unflagged line still reaches the
#: record log.
_DECISION = re.compile(
    r"(决定|采用|不要|不用|别用|以后|今后|统一|必须|禁止|约定|偏好|默认|"
    r"改用|改成|保留|删除|就按|按这个|用这个|先这样)"
    r"|\b(?:always|never|don't|do not|prefer|instead of|from now on|"
    r"decided|decision|convention|must|should always)\b",
    re.IGNORECASE,
)

#: zsh's extended history prefix: ``: <epoch>:<duration>;<command>``.
_ZSH = re.compile(r"^: (\d+):\d+;(.*)$")

#: How far back a scan re-reads OpenCode messages: a message row can land
#: before its text parts finish writing, so the tail is revisited once and the
#: record id keeps the overlap from storing anything twice.
_OVERLAP_MS = 60_000


@dataclass(frozen=True)
class Record:
    """One piece of session material, cleaned and bounded.

    ``source`` names the adapter; ``session`` the source's conversation id;
    ``role`` is ``user``, ``assistant`` or ``command``; ``ts`` is epoch
    seconds; ``decision`` flags a user line that reads like a choice.
    """

    source: str
    session: str
    role: str
    text: str
    ts: float
    decision: bool = False


def decision_shaped(text: str) -> bool:
    """Whether a user line reads like a decision, rule or preference."""
    return bool(_DECISION.search(text))


def _new_lines(path: Path, offset: int) -> tuple[list[str], int]:
    """Complete new lines in ``path`` since byte ``offset``, and the offset
    after them.

    A file shorter than the cursor was rotated or truncated, so reading starts
    over. A tail without a newline is not consumed: the writer may still be
    appending that line, and the next scan reads it whole.
    """
    try:
        if path.stat().st_size < offset:
            offset = 0
        with path.open("rb") as handle:
            handle.seek(offset)
            lines: list[str] = []
            while True:
                raw = handle.readline()
                if not raw or not raw.endswith(b"\n"):
                    break
                offset = handle.tell()
                lines.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
            return lines, offset
    except OSError:
        return [], offset


def _slug(cwd: Path) -> str:
    """Claude Code's directory name for a working tree: every character
    outside ``[A-Za-z0-9]`` becomes ``-``, the leading slash included."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(cwd))


def _timestamp(value: object) -> float | None:
    """An ISO 8601 stamp as epoch seconds; ``None`` when absent or unreadable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _text_parts(content: object) -> str:
    """The text of a Claude message's content: the bare string, or the text
    parts of a part list joined. Tool results and images contribute nothing."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts = [
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part).strip()


def _same_dir(directory: object, cwd: Path) -> bool:
    """Whether a stored directory names the working tree."""
    if not isinstance(directory, str) or not directory:
        return False
    try:
        return Path(directory).resolve() == cwd
    except OSError:
        return False


def _claude_record(entry: dict, path: Path, cwd: Path) -> Record | None:
    """One transcript line as a record, or ``None`` when it carries nothing a
    person or the agent actually said."""
    kind = entry.get("type")
    if kind not in ("user", "assistant"):
        return None
    if entry.get("isSidechain") or entry.get("isMeta"):
        return None
    recorded_cwd = entry.get("cwd")
    if recorded_cwd is not None and not _same_dir(recorded_cwd, cwd):
        # A slug collision would put another tree's transcript here.
        return None
    message = entry.get("message")
    if not isinstance(message, dict):
        return None
    role = message.get("role") or kind
    if role not in ("user", "assistant"):
        return None
    text = _text_parts(message.get("content"))
    if not text or (role == "user" and injected(text)):
        return None
    limit = USER_CHARS if role == "user" else ASSISTANT_CHARS
    return Record(
        source="claude",
        session=str(entry.get("sessionId") or path.stem),
        role=role,
        text=clip(redact(text), limit),
        # A missing stamp reads as zero: the record stays identifiable across
        # a re-read (the file's mtime would change with every append), and the
        # summarizer labels it "unknown time".
        ts=_timestamp(entry.get("timestamp")) or 0.0,
        decision=role == "user" and decision_shaped(text),
    )


def claude_records(
    cwd: Path,
    root: Path,
    prior: dict[str, dict[str, int]],
) -> tuple[list[Record], dict[str, dict[str, int]], list[str]]:
    """New records from this working tree's Claude Code transcripts."""
    directory = root / _slug(cwd)
    if not directory.is_dir():
        return [], {}, []
    records: list[Record] = []
    cursors: dict[str, dict[str, int]] = {}
    problems: list[str] = []
    for path in sorted(directory.glob("*.jsonl")):
        key = str(path)
        offset = int(prior.get(key, {}).get("offset", 0))
        lines, offset = _new_lines(path, offset)
        cursors[key] = {"offset": offset}
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            record = _claude_record(entry, path, cwd)
            if record is not None:
                records.append(record)
    return records, cursors, problems


def _opencode_text(con: sqlite3.Connection, message_id: str) -> str:
    """One message's text parts joined; non-text parts (reasoning, steps,
    tool payloads) contribute nothing."""
    texts: list[str] = []
    for (data,) in con.execute(
        "select data from part where message_id=? order by time_created", (message_id,)
    ):
        try:
            part = json.loads(data)
        except (TypeError, ValueError):
            continue
        if isinstance(part, dict) and part.get("type") == "text":
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return "\n".join(texts)


def opencode_records(
    cwd: Path,
    database: Path,
    prior: dict[str, int],
) -> tuple[list[Record], dict[str, int], list[str]]:
    """New records from OpenCode sessions whose directory is this tree.

    The database is opened read-only through a URI, so a scan can never write
    another tool's store. A missing file is no source, not a problem; a
    database that cannot be read is reported and skipped.
    """
    if not database.is_file():
        return [], {}, []
    try:
        con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return [], {}, [f"opencode: {exc}"]
    records: list[Record] = []
    cursors = dict(prior)
    problems: list[str] = []
    try:
        con.execute("PRAGMA query_only = ON")
        sessions = [
            session
            for session, directory in con.execute("select id, directory from session")
            if _same_dir(directory, cwd)
        ]
        for session in sessions:
            after = max(0, int(prior.get(session, 0)) - _OVERLAP_MS)
            for message_id, data, created in con.execute(
                "select id, data, time_created from message "
                "where session_id=? and time_created>? order by time_created",
                (session, after),
            ):
                # The cursor advances for every message read, text or not: a
                # row whose parts have not landed is revisited through the
                # overlap, never jumped over forever.
                cursors[session] = max(cursors.get(session, 0), int(created))
                try:
                    info = json.loads(data)
                except (TypeError, ValueError):
                    continue
                if not isinstance(info, dict):
                    continue
                role = info.get("role")
                if role not in ("user", "assistant"):
                    continue
                text = _opencode_text(con, message_id)
                if not text or (role == "user" and injected(text)):
                    continue
                limit = USER_CHARS if role == "user" else ASSISTANT_CHARS
                records.append(
                    Record(
                        source="opencode",
                        session=session,
                        role=role,
                        text=clip(redact(text), limit),
                        ts=float(created) / 1000.0,
                        decision=role == "user" and decision_shaped(text),
                    )
                )
    except sqlite3.Error as exc:
        problems.append(f"opencode: {exc}")
    finally:
        con.close()
    return records, cursors, problems


def shell_records(
    files: tuple[Path, ...],
    prior: dict[str, dict[str, int]],
) -> tuple[list[Record], dict[str, dict[str, int]], list[str]]:
    """New command lines from the configured shell history files.

    Shell history carries no working directory, so each record's session is
    the file's own name and the summarizer is told the commands may span
    projects. Credentials are redacted like every other record.
    """
    records: list[Record] = []
    cursors: dict[str, dict[str, int]] = {}
    problems: list[str] = []
    for path in files:
        key = str(path)
        offset = int(prior.get(key, {}).get("offset", 0))
        lines, offset = _new_lines(path, offset)
        cursors[key] = {"offset": offset}
        for line in lines:
            match = _ZSH.match(line)
            # No stamp means zero, not the file's mtime: a rotated history
            # re-read from the start must produce the same record id, or the
            # same command lands twice.
            stamp = float(match.group(1)) if match is not None else 0.0
            command = match.group(2) if match is not None else line
            if not command.strip():
                continue
            records.append(
                Record(
                    source="shell",
                    session=path.name,
                    role="command",
                    text=clip(redact(command), COMMAND_CHARS),
                    ts=stamp,
                )
            )
    return records, cursors, problems
