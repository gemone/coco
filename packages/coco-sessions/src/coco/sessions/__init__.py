"""The chat session store: every conversation lands on disk.

Sessions live as one ``{id}.jsonl`` per conversation -- a JSON-lines turn log.
Writing appends one line per landing, so a turn costs its own size to land, not
the conversation's; reading folds the lines back into a conversation: turn
lines accumulate their messages, a compact line replaces the accumulated list,
and a torn line is skipped. ``msgspec.convert`` rebuilds each message against
the real ``Message`` struct, so a line that does not match the contract is
corrupt, not creative.
"""

import contextlib
import json
import os
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import msgspec
from platformdirs import PlatformDirs

from coco.api.context import Context
from coco.api.models import Message, Session
from coco.api.plugin import Plugin
from coco.api.sessions import SessionInfo, Sessions

#: The id ``coco chat`` starts with before the store module names the session:
#: a session that already carries a real id is a resumed one and keeps it.
_PLACEHOLDER = "cli"

#: Ids are opaque uuid4 hex: uniqueness is probabilistic in the 128-bit space,
#: with the begin line's exclusive create as the deterministic backstop.
#: ``updated`` is the human format the picker shows and sorts by -- ordering
#: rides on the stamp, the id carries none.
_UPDATED_FORMAT = "%Y-%m-%d %H:%M:%S"

#: The picker's title: the first user message, clipped. Approximate because
#: the boundary cuts at a character, not a sentence.
_TITLE_CLIP = 40

#: Defaults for the ``sessions`` config section.
_DEFAULT_LOCATION = "user"
_DEFAULT_KEEP = 20

#: The store names itself, not the core: the plugin ships without the
#: application, so the app name is pinned here to the core's.
_APP_NAME = "coco"


def _user_dir() -> Path:
    """The user-scope store: ``<data home>/sessions``.

    ``COCO_DATA_HOME`` relocates the data home -- the same lever the core's
    ``COCO_CONFIG_HOME`` is, so a test or a container can move the store
    without touching ``$HOME``. Unset, ``platformdirs`` names the platform's
    data directory (``~/.local/share/coco`` on Unix).
    """
    override = os.environ.get("COCO_DATA_HOME")
    if override:
        home = Path(override).expanduser()
    else:
        home = Path(PlatformDirs(appname=_APP_NAME, appauthor=False).user_data_dir)
    return home / "sessions"


def _project_dir() -> Path:
    """The project-scope store, beside the project config: relative to the
    working tree, so it travels with the repository."""
    return Path(f".{_APP_NAME}") / "sessions"


def _title(messages: list[Message]) -> str:
    """The picker's title: the first user message, clipped; a session with no
    user text yet is ``(empty)``."""
    first = next((m for m in messages if m.role == "user"), None)
    text = first.content.strip() if first is not None else ""
    if not text:
        return "(empty)"
    return text if len(text) <= _TITLE_CLIP else text[:_TITLE_CLIP] + "…"


def _raw(message: Message) -> dict[str, Any]:
    """One message dict-ified for the file: provenance spelled out, the tool
    fields only when they carry data, the drive's stamp as ``ts`` and the
    model's thinking as ``reasoning`` only when there is one."""
    raw: dict[str, Any] = {
        "role": message.role,
        "provenance": message.provenance.value,
        "content": message.content,
    }
    if message.tool_calls:
        raw["tool_calls"] = [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        raw["tool_call_id"] = message.tool_call_id
    if message.reasoning is not None:
        raw["reasoning"] = message.reasoning
    if message.timestamp is not None:
        raw["ts"] = message.timestamp
    return raw


def _messages(entries: Any) -> list[Message]:
    """The fold's messages, rebuilt against the real ``Message`` struct: the
    line's short ``ts`` rides back onto ``timestamp`` first, so the file
    carries the short key while the struct keeps its contract name. A payload
    that is not a list reads as none; a mismatched message raises
    ``ValidationError``, which the caller treats as a corrupt file."""
    if not isinstance(entries, list):
        return []
    rebuilt = []
    for raw in entries:
        if isinstance(raw, dict) and "ts" in raw:
            stamped = {k: v for k, v in raw.items() if k != "ts"}
            stamped["timestamp"] = raw["ts"]
            raw = stamped
        rebuilt.append(raw)
    return msgspec.convert(rebuilt, list[Message], strict=False)


class _Fold(NamedTuple):
    """One file folded: the conversation's messages, the stamp of the last
    turn or compact line, and the decodable line count."""

    messages: list[Message]
    updated: str | None
    lines: int


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    """Each decodable line of the file, as objects: a line that does not parse,
    or decodes to something other than an object, is skipped."""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    decoded = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(decoded, dict):
                    yield decoded
    except OSError:
        return


def _fold(path: Path) -> _Fold:
    """Fold a file's lines into the conversation: turn lines accumulate their
    messages, a compact line resets the accumulated list to its own payload,
    and a torn or undecodable line is skipped, so a crash mid-append costs at
    most the turn it was landing. ``updated`` is the last turn/compact stamp --
    a file with none is a begin-line reservation, invisible to listings and
    loads. ``lines`` is the decodable line count: the seq the next landing
    numbers itself by."""
    messages: list[Message] = []
    updated: str | None = None
    lines = 0
    for line in _lines(path):
        lines += 1
        kind = line.get("kind")
        if kind == "turn":
            messages.extend(_messages(line.get("messages")))
        elif kind == "compact":
            messages = _messages(line.get("messages"))
        stamp = line.get("updated")
        if kind in ("turn", "compact") and isinstance(stamp, str) and stamp:
            updated = stamp
    return _Fold(messages, updated, lines)


def _append(path: Path, line: dict[str, Any]) -> None:
    """One line, one write, appended. The directory appears on demand; a torn
    tail from a crashed append is newline-terminated first, so the fresh line
    never concatenates onto a torn one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = b""
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            torn = b"\n" if fh.read(1) != b"\n" else b""
    with path.open("ab") as fh:
        fh.write(torn + json.dumps(line, ensure_ascii=False).encode() + b"\n")


@dataclass
class _Live:
    """What the store believes is on disk for one id: how many messages are
    folded there already -- the boundary ``turn_done`` appends after -- and how
    many lines there are, the seq the next landing numbers itself by."""

    messages: int
    lines: int


class SessionStore(Plugin):
    """Provides ``Sessions`` as ``sessions``: conversations persist across
    restarts.

    Each session is one ``{id}.jsonl``: a begin line reserves the id, every
    landing appends one line -- a turn line carrying the messages the turn
    added, or a compact line carrying the whole folded list when the caller
    hands back a conversation no longer than what is already on disk (the
    output of a compaction pass). ``updated`` stamps every landing and is what
    the listing and ``latest`` sort by; ``created`` is the begin line's stamp,
    written once.

    Its ``sessions`` config section: ``location`` is ``"user"`` -- the data
    home -- or ``"project"``, which drops the store into ``.coco/sessions``
    beside the project config (an unknown value falls back to the default);
    ``keep`` bounds the rolling store (default 20), ``0`` keeps everything.
    """

    provides = ((Sessions, "sessions"),)

    def __init__(self) -> None:
        self._dir = _user_dir()
        self._keep = _DEFAULT_KEEP
        self._live_map: dict[str, _Live] = {}
        #: Picker lines, memoized against each file's size and mtime. The
        #: listing runs on every landing (the retention pass) as well as in
        #: the picker, and a fold costs the file's bytes; the one file that
        #: changes per turn is excluded from the pass, so unchanged sessions
        #: are never folded twice.
        self._summaries: dict[str, tuple[tuple[int, int], SessionInfo | None]] = {}

    async def setup(self, ctx: Context) -> None:
        """Resolve the store's directory and retention from its config section."""
        ctx.provide(Sessions, "sessions", self)
        section = ctx.config()
        self._dir = (
            _project_dir()
            if section.get("location", _DEFAULT_LOCATION) == "project"
            else _user_dir()
        )
        self._keep = int(section.get("keep", _DEFAULT_KEEP))

    def begin(self, session: Session) -> None:
        """Name a new session: the placeholder gets a random uuid4 hex id, a
        resumed one keeps the id it arrived with. A pick that collides with a
        file already on disk is regenerated against it, and the id is reserved
        at once with a begin line -- two processes racing one id cannot both
        create the file exclusively, so the loser regenerates instead of
        silently sharing the name. The begin line carries no messages, so
        listings and loads skip the file until the first ``turn_done`` fills
        it in."""
        if session.id != _PLACEHOLDER:
            return
        session.id = self._new_id()
        # The begin line is written exclusively ("xb"): two processes racing
        # one id cannot both create the file, so the loop regenerates a fresh
        # id instead of silently sharing the name.
        self._dir.mkdir(parents=True, exist_ok=True)
        while True:
            path = self._dir / f"{session.id}.jsonl"
            line = {"seq": 0, "kind": "begin", "id": session.id, "created": time.strftime(_UPDATED_FORMAT)}
            try:
                with path.open("xb") as fh:
                    fh.write(json.dumps(line, ensure_ascii=False).encode() + b"\n")
            except FileExistsError:
                session.id = self._new_id()
                continue
            break
        self._live_map[session.id] = _Live(messages=0, lines=1)

    def turn_done(self, session: Session) -> None:
        """Land the session: one line, one write, appended.

        The messages added since the landings before it go out as a turn line,
        so a turn costs what it adds, never a rewrite. A conversation no
        longer than what is already on disk is a fold -- a compaction pass
        replaced ``session.messages`` -- and lands as a compact line whose
        payload resets accumulation, so what loads later reads the folded
        list as the whole history. A session the store has not seen is folded
        once from its file to find the boundary. Write errors reach the
        caller, like ``write_selection``'s: a finished turn that cannot be
        remembered still happened.
        """
        live = self._live(session.id)
        now = time.strftime(_UPDATED_FORMAT)
        folded = len(session.messages) <= live.messages
        line = {
            "seq": live.lines,
            "kind": "compact" if folded else "turn",
            "updated": now,
            "messages": [
                _raw(m)
                for m in (session.messages if folded else session.messages[live.messages :])
            ],
        }
        # The live cursor moves only after the line is on disk: a failed
        # append must leave the next turn carrying what this one lost.
        _append(self._dir / f"{session.id}.jsonl", line)
        live.messages = len(session.messages)
        live.lines += 1
        self._prune(exclude=session.id)

    def list_sessions(self) -> tuple[SessionInfo, ...]:
        """Every stored session, newest first.

        A file that does not parse, or folds to no turn/compact line, is
        skipped: one damaged transcript must not remove the others from the
        picker.
        """
        return self._listing()

    def _listing(self, exclude: str | None = None) -> tuple[SessionInfo, ...]:
        """The picker's rows, optionally without one id.

        The retention pass runs on every landing and never needs the session
        that just landed -- it is protected from pruning by construction --
        and that is exactly the file whose bytes changed, so skipping it here
        keeps a turn's landing cost independent of the conversation's length.
        """
        infos: list[SessionInfo] = []
        if not self._dir.is_dir():
            return ()
        for entry in sorted(self._dir.glob("*.jsonl")):
            if exclude is not None and entry.stem == exclude:
                continue
            try:
                info = self._summary(entry)
            except (OSError, msgspec.ValidationError):
                continue
            if info is not None:
                infos.append(info)
        infos.sort(key=lambda i: (i.updated, i.id), reverse=True)
        return tuple(infos)

    def _summary(self, entry: Path) -> SessionInfo | None:
        """One file's picker line, or ``None`` when it is not a transcript: no
        turn/compact line, so no ``updated`` stamp.

        Memoized on the file's size and mtime: folding is proportional to the
        session's bytes, and the listing runs on every landing. A changed
        file (a new landing) misses the signature and folds again.
        """
        stamp = entry.stat()
        signature = (stamp.st_mtime_ns, stamp.st_size)
        cached = self._summaries.get(entry.stem)
        if cached is not None and cached[0] == signature:
            return cached[1]
        fold = _fold(entry)
        info = None
        if fold.updated is not None:
            info = SessionInfo(
                id=entry.stem,
                title=_title(fold.messages),
                updated=fold.updated,
                turns=sum(1 for m in fold.messages if m.role == "user"),
            )
        self._summaries[entry.stem] = (signature, info)
        return info

    def load(self, id_prefix: str) -> Session:
        """The one session whose id starts with the prefix, rebuilt fresh.

        Zero matches or several raise ``ValueError`` -- a prefix that is not
        unique is a question for the caller, who can list the candidates and
        ask, not a guess for the store.
        """
        matches = [i for i in self.list_sessions() if i.id.startswith(id_prefix)]
        if not matches:
            raise ValueError(f"no session starts with {id_prefix!r}")
        if len(matches) > 1:
            raise ValueError(
                f"{id_prefix!r} matches several sessions: {', '.join(i.id for i in matches)}"
            )
        return self._read(matches[0].id)

    def latest(self) -> Session | None:
        """The most recently stored session, rebuilt fresh, or ``None`` when
        nothing is stored yet."""
        infos = self.list_sessions()
        return self._read(infos[0].id) if infos else None

    def _live(self, session_id: str) -> _Live:
        """What is on disk for one id, so a landing appends the right delta
        under the right seq. A session the store has not seen -- resumed from
        another process, or landed without ``begin`` -- is folded once from
        its file; afterwards the counts ride in memory, so a turn costs what
        it appends, never a re-read."""
        live = self._live_map.get(session_id)
        if live is None:
            try:
                fold = _fold(self._dir / f"{session_id}.jsonl")
            except msgspec.ValidationError:
                live = _Live(messages=0, lines=0)
            else:
                live = _Live(messages=len(fold.messages), lines=fold.lines)
            self._live_map[session_id] = live
        return live

    def _read(self, session_id: str) -> Session:
        """Rebuild one session from its file: fresh struct, the file's id.

        The file's own ``id`` field is ignored -- the filename is the id, so a
        file renamed on disk still loads under the name it is listed under.
        """
        try:
            fold = _fold(self._dir / f"{session_id}.jsonl")
        except (OSError, msgspec.ValidationError) as exc:
            raise ValueError(f"session {session_id!r} is unreadable: {exc}") from None
        self._live_map[session_id] = _Live(messages=len(fold.messages), lines=fold.lines)
        return Session(id=session_id, messages=list(fold.messages))

    def _new_id(self) -> str:
        """A fresh opaque id: uuid4 hex, 32 lowercase hex characters. The id
        orders nothing -- listings sort by the ``updated`` stamp -- and its
        uniqueness is probabilistic in the 128-bit space, with the exclusive
        begin-line create as the deterministic backstop."""
        return uuid.uuid4().hex

    def _prune(self, *, exclude: str) -> None:
        """Drop the oldest sessions beyond ``keep``; the current one is
        excluded, and ``keep <= 0`` disables the pass entirely."""
        if self._keep <= 0:
            return
        surplus = [i.id for i in self._listing(exclude=exclude)][self._keep - 1 :]
        for session_id in surplus:
            with contextlib.suppress(OSError):
                (self._dir / f"{session_id}.jsonl").unlink()
            self._summaries.pop(session_id, None)
