"""The chat session store: every conversation lands on disk.

Sessions live as one ``{id}.yaml`` per conversation. The store turns a live
``Session`` into a YAML transcript and back: ``msgspec.convert`` rebuilds the
messages against the real ``Message`` struct, so a file that does not match
the contract is corrupt, not creative.
"""

import contextlib
import os
import time
from pathlib import Path
from typing import Any

import msgspec
from platformdirs import PlatformDirs

from coco.agent.capabilities import SessionInfo, Sessions
from coco.api.context import Context
from coco.api.errors import CocoError
from coco.api.models import Message, Session
from coco.api.plugin import Plugin
from coco.core.paths import APP_NAME
from coco.core.yaml import read_yaml, write_yaml

#: The id ``coco chat`` starts with before the store names the session: a
#: session that already carries a real id is a resumed one and keeps it.
_PLACEHOLDER = "cli"

#: Ids are stamps -- readable in a listing, sortable without a parse -- unique
#: within their second by suffix. ``updated`` is the human format the picker
#: shows and sorts by.
_STAMP_FORMAT = "%Y%m%d-%H%M%S"
_UPDATED_FORMAT = "%Y-%m-%d %H:%M:%S"

#: The picker's title: the first user message, clipped. Approximate because
#: the boundary cuts at a character, not a sentence.
_TITLE_CLIP = 40

#: Defaults for the ``sessions`` config section.
_DEFAULT_LOCATION = "user"
_DEFAULT_KEEP = 20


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
        home = Path(PlatformDirs(appname=APP_NAME, appauthor=False).user_data_dir)
    return home / "sessions"


def _project_dir() -> Path:
    """The project-scope store, beside the project config: relative to the
    working tree, so it travels with the repository."""
    return Path(f".{APP_NAME}") / "sessions"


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
    fields only when they carry data."""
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
    return raw


class SessionStore(Plugin):
    """Provides ``Sessions`` as ``sessions``: conversations persist across
    restarts.

    Each session is one ``{id}.yaml`` -- id, title, created/updated stamps and
    the whole transcript -- rewritten atomically after every turn. ``created``
    survives a rewrite; ``updated`` stamps every write, and it is what the
    listing and ``latest`` sort by.

    Its ``sessions`` config section: ``location`` is ``"user"`` -- the data
    home -- or ``"project"``, which drops the store into ``.coco/sessions``
    beside the project config (an unknown value falls back to the default);
    ``keep`` bounds the rolling store (default 20), ``0`` keeps everything.
    """

    provides = ((Sessions, "sessions"),)

    def __init__(self) -> None:
        self._dir = _user_dir()
        self._keep = _DEFAULT_KEEP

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
        """Name a new session: the placeholder gets a timestamp id, a resumed
        one keeps the id it arrived with. Same-second collisions suffix ``-2``,
        ``-3``, ... against the files on disk, and the id is reserved at once
        with a stub file -- two chats begun the same second in different
        processes would otherwise pick the same name and clobber each other.
        The stub carries no title or stamp, so listings and loads skip it
        until the first ``turn_done`` fills it in."""
        if session.id != _PLACEHOLDER:
            return
        session.id = self._new_id()
        write_yaml(self._dir / f"{session.id}.yaml", {"id": session.id})

    def turn_done(self, session: Session) -> None:
        """Land the session, rewritten whole after every turn.

        ``created`` comes from the previous file when there is one; a file
        unreadable in any way starts fresh, matching ``state.py``'s tolerance
        of a damaged file. Write errors reach the caller, like
        ``write_selection``'s: a finished turn that cannot be remembered still
        happened.
        """
        path = self._dir / f"{session.id}.yaml"
        now = time.strftime(_UPDATED_FORMAT)
        try:
            previous = read_yaml(path, what="session")
        except (CocoError, OSError):
            previous = {}
        created = previous.get("created")
        write_yaml(
            path,
            {
                "id": session.id,
                "title": _title(session.messages),
                "created": created if isinstance(created, str) and created else now,
                "updated": now,
                "messages": [_raw(m) for m in session.messages],
            },
        )
        self._prune(exclude=session.id)

    def list_sessions(self) -> tuple[SessionInfo, ...]:
        """Every stored session, newest first.

        A file that does not parse, or parses to something without a title and
        an ``updated`` stamp, is skipped: one damaged transcript must not
        remove the others from the picker.
        """
        infos: list[SessionInfo] = []
        if not self._dir.is_dir():
            return ()
        for entry in sorted(self._dir.glob("*.yaml")):
            try:
                info = self._summary(entry)
            except (CocoError, OSError, msgspec.ValidationError):
                continue
            if info is not None:
                infos.append(info)
        infos.sort(key=lambda i: (i.updated, i.id), reverse=True)
        return tuple(infos)

    def _summary(self, entry: Path) -> SessionInfo | None:
        """One file's picker line, or ``None`` when it is not a transcript:
        no title, no ``updated`` stamp."""
        raw = read_yaml(entry, what="session")
        entries = raw.get("messages")
        if not isinstance(entries, list):
            entries = []
        messages = msgspec.convert(entries, list[Message], strict=False)
        title = raw.get("title")
        updated = raw.get("updated")
        if not (isinstance(title, str) and isinstance(updated, str) and updated):
            return None
        return SessionInfo(
            id=entry.stem,
            title=title,
            updated=updated,
            turns=sum(1 for m in messages if m.role == "user"),
        )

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

    def _new_id(self) -> str:
        """A fresh timestamp id: the first second that is not already on disk,
        suffixing ``-2``, ``-3``, ... within one second."""
        stamp = time.strftime(_STAMP_FORMAT)
        candidate = stamp
        suffix = 2
        while (self._dir / f"{candidate}.yaml").exists():
            candidate = f"{stamp}-{suffix}"
            suffix += 1
        return candidate

    def _read(self, session_id: str) -> Session:
        """Rebuild one session from its file: fresh struct, the file's id.

        The file's own ``id`` field is ignored -- the filename is the id, so a
        file renamed on disk still loads under the name it is listed under.
        """
        try:
            raw = read_yaml(self._dir / f"{session_id}.yaml", what="session")
            entries = raw.get("messages")
            if not isinstance(entries, list):
                entries = []
            messages = msgspec.convert(entries, list[Message], strict=False)
        except (CocoError, OSError, msgspec.ValidationError) as exc:
            raise ValueError(f"session {session_id!r} is unreadable: {exc}") from None
        return Session(id=session_id, messages=list(messages))

    def _prune(self, *, exclude: str) -> None:
        """Drop the oldest sessions beyond ``keep``; the current one is
        excluded, and ``keep <= 0`` disables the pass entirely."""
        if self._keep <= 0:
            return
        surplus = [i.id for i in self.list_sessions() if i.id != exclude][self._keep - 1 :]
        for session_id in surplus:
            with contextlib.suppress(OSError):
                (self._dir / f"{session_id}.yaml").unlink()
