"""The chat session store: every conversation lands on disk.

Sessions live as one ``{id}.jsonl`` per conversation -- a JSON-lines turn log.
Writing appends one line per landing, so a turn costs its own size to land, not
the conversation's; reading folds the lines back into a conversation: turn
lines accumulate their messages, a compact line replaces the accumulated list,
and a torn line is skipped. Every landing records the session's
``usage_anchor_from`` boundary, which load restores; a transcript written
before the field falls back to the last compact line's payload length.
``msgspec.convert`` rebuilds each message against
the real ``Message`` struct, so a line that does not match the contract is
corrupt, not creative.

A model's thinking is split out of the ledger. A turn line keeps only
``reasoning_chars`` -- a plugin-owned marker, never part of the contract -- and
the full text appends to ``{id}.reasoning.jsonl`` beside the transcript, one
``{seq, ts, call, text}`` line per thinking-bearing assistant message. Loading
therefore leaves ``Message.reasoning`` as ``None`` for new transcripts: there is
no body on the line to rebuild. ``SessionStore.reasoning`` is the reader for the
full text, so analytics and evals can still see it. An old transcript that
carries inline ``reasoning`` keeps loading exactly as before; the sidecar is an
append-only landing log, so a compact re-land appends its messages' thinking
again under the compact line's own ``seq``.

The store writes only where the core granted it a slot: the user scope rides
``<data home>/sessions/sessions/`` -- the plugin's namespace, then the slot --
and ``location: project`` relocates it to ``.coco/sessions``. On setup the
store that predates the grant, which lived one level up, moves into it.
"""

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import msgspec

from coco.api.config import Section
from coco.api.context import Context
from coco.api.errors import CocoError, ContractViolation
from coco.api.models import (
    ContentPart,
    Event,
    ImagePart,
    Message,
    Provenance,
    Session,
    TextPart,
)
from coco.api.plugin import Plugin, StoreSlot
from coco.api.sessions import SessionInfo, Sessions
from coco.sessions.resources import SessionController

#: The id a chat entry (``coco agent`` / ``coco chat``) starts with before the
#: store module names the session: a session that already carries a real id is
#: a resumed one and keeps it.
_PLACEHOLDER = "cli"

#: The store's own event kinds, namespaced by the entry-point key: the
#: producer owns its vocabulary, and consumers -- the history plugin, the
#: journalers -- subscribe by these names. ``begun`` rides every ``begin``
#: (fresh id or resumed one); ``loaded`` rides every stored conversation
#: coming back (``load`` and ``latest``). Both carry ``{"id": ...}``.
SESSION_BEGUN = "sessions.begun"
SESSION_LOADED = "sessions.loaded"
#: Emitted after any mutation that changes the picker's projection (a landing,
#: a reservation, a rename, a deletion); the resource controller refreshes on it.
SESSIONS_CHANGED = "sessions.changed"

#: Ids are opaque uuid4 hex: uniqueness is probabilistic in the 128-bit space,
#: with the begin line's exclusive create as the deterministic backstop.
#: ``updated`` is the human format the picker shows and sorts by -- ordering
#: rides on the stamp, the id carries none.
_UPDATED_FORMAT = "%Y-%m-%d %H:%M:%S"

#: The picker's title: the first user message, clipped. Approximate because
#: the boundary cuts at a character, not a sentence.
_TITLE_CLIP = 40

#: The store names itself, not the core: the plugin ships without the
#: application, so the app name is pinned here to the core's.
_APP_NAME = "coco"

#: Extensions for the media types the contract accepts. An unknown type is not
#: the store's error to raise, but its ref never validates back, so reading
#: degrades it to a placeholder instead of serving arbitrary bytes.
_IMAGE_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}

#: A stored ref: the payload's sha256 hex plus the extension its media type
#: names. Anchored to the whole name, so neither a traversal segment nor an
#: unknown extension can name an asset.
_REF = re.compile(r"[0-9a-f]{64}\.(?:png|jpg|webp|gif)")

#: The media type a ref's extension names, the read side's source of truth.
_EXTENSION_MEDIA = {extension: media for media, extension in _IMAGE_EXTENSIONS.items()}

#: The read-side cap on one stored asset. The writer caps at the same value,
#: but a tampered store or a cloned project-scope session could hold more, and
#: resolving it must cost a placeholder, not an unbounded allocation.
_ASSET_LIMIT = 5 * 1024 * 1024


def _segment(value: str) -> str:
    """Reject an id that is not one path segment.

    ``begin`` accepts a caller-supplied id (a resumed session keeps it), and
    that id names both the transcript file and the asset directory. A plugin
    passing an id with a separator or a dot segment must fail here, before any
    path is composed, rather than write outside the store.
    """
    if (
        not value
        or value in (".", "..")
        or "/" in value
        or "\\" in value
        or Path(value).name != value
    ):
        raise ValueError(f"session id is not a single path segment: {value!r}")
    return value

#: What an image that cannot be read back reads as: its display name, so a
#: human sees which image vanished instead of an unexplained gap.
_IMAGE_MISSING = "[image missing: {name}]"


def _project_dir() -> Path:
    """The project-scope store, beside the project config: relative to the
    working tree, so it travels with the repository."""
    return Path(f".{_APP_NAME}") / "sessions"


def _carry_over(granted: Path) -> None:
    """Move the store that predates the grant into the granted directory.

    Before the store rode the core's grant it wrote straight into the
    plugin's namespace -- the granted directory's parent, ``<data
    home>/sessions/`` -- as ``{id}.jsonl`` transcripts, their
    ``{id}.reasoning.jsonl`` sidecars and one ``assets/`` tree. On every
    setup those land in the grant, one file at a time, and never over a file
    the grant already holds: a file that cannot move, or whose name is taken,
    stays where it is, and nothing is deleted, so a store an older process
    still writes into converges rather than breaks.
    """
    legacy = granted.parent
    for path in legacy.glob("*.jsonl"):
        target = granted / path.name
        if path.is_file() and not target.exists():
            with contextlib.suppress(OSError):
                path.replace(target)
    assets = legacy / "assets"
    if not assets.is_dir():
        return
    (granted / "assets").mkdir(parents=True, exist_ok=True)
    for session_dir in assets.iterdir():
        if not session_dir.is_dir():
            continue
        target = granted / "assets" / session_dir.name
        if not target.exists():
            with contextlib.suppress(OSError):
                session_dir.replace(target)
            continue
        for asset in session_dir.iterdir():
            if not (target / asset.name).exists():
                with contextlib.suppress(OSError):
                    asset.replace(target / asset.name)
        with contextlib.suppress(OSError):
            session_dir.rmdir()
    with contextlib.suppress(OSError):
        assets.rmdir()


class SessionsConfig(Section, frozen=True):
    """The ``sessions`` section: where the store lives and how much it keeps.

    ``location`` is ``"user"`` -- the default -- or ``"project"``. The user
    scope rides the core's storage grant, ``<data home>/sessions/sessions/``
    -- the plugin's namespace, then the slot -- which ``COCO_DATA_HOME``
    relocates; the project scope drops the store into ``.coco/sessions``
    beside the project config, relative to the working tree, so it travels
    with the repository and takes no override.
    ``keep`` bounds the rolling store (at least 0; default 20): the newest
    ``keep`` sessions stay, ``0`` keeps everything, and the current session
    is never pruned.
    """

    location: Literal["user", "project"] = "user"
    keep: Annotated[int, msgspec.Meta(ge=0)] = 20


def _human_turn(message: Message) -> bool:
    """A turn is a human message, matching ``AgentLoop.run_turn`` and
    ``Compaction``: a user-role message with agent provenance -- a registered
    memory frame, a compaction summary -- is framework input, not the
    operator's words, so it is neither a turn nor a title."""
    return message.role == "user" and message.provenance is Provenance.HUMAN


def _cut(messages: Sequence[Message], until_turn: int | None) -> list[Message]:
    """The history a fork keeps: everything for ``None``, otherwise the
    messages before the ``(until_turn + 1)``-th human turn -- the first
    ``until_turn`` human turns and their replies.

    ``until_turn`` is 1-based and counts human turns by ``_human_turn``, so
    agent-provenance user messages (a memory frame, a compaction summary) are
    not turns. It must be at least 1 and no more than the number of human
    turns in ``messages``.
    """
    if until_turn is None:
        return list(messages)
    if until_turn < 1:
        raise ValueError(f"until_turn must be at least 1, got {until_turn}")
    turns = sum(1 for message in messages if _human_turn(message))
    if until_turn > turns:
        raise ValueError(
            f"until_turn {until_turn} is out of range: the session has {turns} human turn(s)"
        )
    seen = 0
    for index, message in enumerate(messages):
        if _human_turn(message):
            seen += 1
            if seen == until_turn + 1:
                return list(messages[:index])
    return list(messages)


def _title(messages: list[Message]) -> str:
    """The picker's title: the first human turn's text, clipped; when that
    message carries no text but has an image, the image's display name; a
    session with no human turn yet falls back to the first user-role message
    (a transcript written before provenance, or one whose only user text is a
    registered context block) so it keeps a title, and a session with neither
    is ``(empty)``."""
    first = next((m for m in messages if _human_turn(m)), None)
    if first is None:
        first = next((m for m in messages if m.role == "user"), None)
    text = first.text.strip() if first is not None else ""
    if not text and first is not None and first.images:
        text = first.images[0].name.strip()
    if not text:
        return "(empty)"
    return text if len(text) <= _TITLE_CLIP else text[:_TITLE_CLIP] + "…"


def _store_asset(assets_dir: Path, part: ImagePart) -> str:
    """Write one image's bytes beside the transcript and return its ref.

    The name is the payload's sha256, so the same bytes land once per session:
    a repeated image is skipped, not duplicated. The write is a temp file in
    the same directory renamed into place, so a reader never observes a torn
    asset. A failed append leaves at most an unreferenced asset, never a
    dangling ref, because assets land before the line that names them.
    """
    try:
        payload = base64.b64decode(part.data, validate=True)
    except ValueError as exc:
        raise CocoError(
            f"image {part.name or '(unnamed)'} carries invalid base64: {exc}"
        ) from exc
    digest = hashlib.sha256(payload).hexdigest()
    ref = f"{digest}.{_IMAGE_EXTENSIONS.get(part.media_type, 'bin')}"
    target = assets_dir / ref
    if target.exists():
        return ref
    assets_dir.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=assets_dir, prefix=".tmp-")
    temp_path = Path(temp)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        temp_path.replace(target)
    finally:
        with contextlib.suppress(OSError):
            temp_path.unlink()
    return ref


def _content(content: str | tuple[ContentPart, ...], assets_dir: Path) -> Any:
    """A message's content spelled out for JSON: bare text keeps the bare
    string shape, a part tuple becomes tagged objects, and each image's bytes
    land as an asset referenced by name. ``json.dumps`` cannot serialize the
    structs, so the tuple is expanded here, never handed over."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, TextPart):
            parts.append({"type": "text", "text": part.text})
        else:
            parts.append(
                {
                    "type": "image",
                    "media_type": part.media_type,
                    "name": part.name,
                    "ref": _store_asset(assets_dir, part),
                }
            )
    return parts


def _missing(name: str) -> dict[str, str]:
    """The placeholder an unreadable image degrades to."""
    return {"type": "text", "text": _IMAGE_MISSING.format(name=name)}


def _resolve_image(part: dict[str, Any], assets_dir: Path) -> dict[str, Any]:
    """One stored image back to its inline form: the ref names the asset under
    the session's directory, whose bytes are base64-encoded into ``data``.

    A ref outside the accepted shape -- a traversal segment, an unknown
    extension, uppercase hex -- never names a file. A named file that is
    missing, unreadable, oversized, or resolves outside the assets directory
    degrades to the same placeholder, so a damaged or moved asset costs its
    image, not the session. The extension is the media type's source of truth:
    the ref's shape already fixes it, and trusting the stored type could label
    bytes with a format the extension never named.
    """
    name = part.get("name", "")
    ref = part.get("ref")
    if not isinstance(ref, str) or not _REF.fullmatch(ref):
        return _missing(name)
    try:
        # Contain against the session's own directory, reached through the
        # assets root's real path: a symlinked file, or a symlinked
        # assets/<stem>, resolves elsewhere and must not pass, while a store
        # that itself sits under a symlink still works.
        expected = assets_dir.parent.resolve() / assets_dir.name
        resolved = (assets_dir / ref).resolve()
        if not resolved.is_relative_to(expected):
            return _missing(name)
        if resolved.stat().st_size > _ASSET_LIMIT:
            return _missing(name)
        payload = resolved.read_bytes()
    except (OSError, ValueError):
        return _missing(name)
    return {
        "type": "image",
        "media_type": _EXTENSION_MEDIA[ref.rsplit(".", 1)[1]],
        "name": name,
        "data": base64.b64encode(payload).decode("ascii"),
    }


def _parts(parts: Any, assets_dir: Path, *, resolve_assets: bool) -> Any:
    """A stored content list in inline form. With ``resolve_assets`` each image
    ref is read back into ``data``; without it -- listing, titling, counting --
    the image keeps its metadata and an empty payload, so a structural fold
    never touches the asset directory."""
    if not isinstance(parts, list):
        return parts
    rebuilt: list[Any] = []
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "image":
            if resolve_assets:
                rebuilt.append(_resolve_image(part, assets_dir))
            else:
                rebuilt.append(
                    {
                        "type": "image",
                        "media_type": part.get("media_type", ""),
                        "name": part.get("name", ""),
                        "data": "",
                    }
                )
        else:
            rebuilt.append(part)
    return rebuilt


def _raw(
    message: Message,
    assets_dir: Path,
    reasoning_path: Path,
    sidecar: list[tuple[Path, dict[str, Any]]],
    *,
    seq: int,
    index: int,
) -> dict[str, Any]:
    """One message dict-ified for the file: provenance spelled out, the tool
    fields only when they carry data, the drive's stamp as ``ts``, and the
    audit fields as ``finish_reason``/``usage`` only when the provider named
    them. ``assets_dir`` receives the content's images; the caller lands them
    before the line.

    The model's thinking is split out: its full text appends to
    ``reasoning_path`` as one ``{seq, ts, call, text}`` line collected into
    ``sidecar`` for the caller, and the message keeps only ``reasoning_chars``
    -- a sidecar marker the fold strips, never a field of the API contract.
    ``call`` is the message's first tool-call id, or its index within the
    landed line when it made no calls. The caller writes the collected lines
    only after the transcript line lands, so a retried landing never
    duplicates thinking."""
    raw: dict[str, Any] = {
        "role": message.role,
        "provenance": message.provenance.value,
        "content": _content(message.content, assets_dir),
    }
    if message.tool_calls:
        raw["tool_calls"] = [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        raw["tool_call_id"] = message.tool_call_id
    if message.reasoning is not None:
        call = message.tool_calls[0].id if message.tool_calls else str(index)
        sidecar.append(
            (
                reasoning_path,
                {"seq": seq, "ts": message.timestamp, "call": call, "text": message.reasoning},
            )
        )
        raw["reasoning_chars"] = len(message.reasoning)
    if message.finish_reason is not None:
        raw["finish_reason"] = message.finish_reason
    if message.usage is not None:
        raw["usage"] = message.usage
    if message.timestamp is not None:
        raw["ts"] = message.timestamp
    return raw


def _messages(
    entries: Any, assets_dir: Path, *, resolve_assets: bool = False
) -> list[Message]:
    """The fold's messages, rebuilt against the real ``Message`` struct: the
    line's short ``ts`` rides back onto ``timestamp`` first, so the file
    carries the short key while the struct keeps its contract name. The
    sidecar's ``reasoning_chars`` marker is stripped -- it is the plugin's own
    storage field, not contract data, and the body itself lives in the
    reasoning sidecar. Content lists are converted first -- image refs become
    inline parts when ``resolve_assets`` is set, and empty payloads otherwise.
    A payload that is not a list reads as none; a mismatched message raises
    ``ValidationError``, which the caller treats as a corrupt file."""
    if not isinstance(entries, list):
        return []
    rebuilt = []
    for raw in entries:
        if isinstance(raw, dict):
            if "reasoning_chars" in raw:
                raw = {key: value for key, value in raw.items() if key != "reasoning_chars"}
            if "ts" in raw:
                stamped = {k: v for k, v in raw.items() if k != "ts"}
                stamped["timestamp"] = raw["ts"]
                raw = stamped
            if "content" in raw and not isinstance(raw["content"], str):
                raw = {
                    **raw,
                    "content": _parts(raw["content"], assets_dir, resolve_assets=resolve_assets),
                }
        rebuilt.append(raw)
    return msgspec.convert(rebuilt, list[Message], strict=False)


class _Fold(NamedTuple):
    """One file folded: the conversation's messages, the stamp of the last
    turn or compact line, the decodable line count, optional project/model
    metadata carried by the latest conversation line, an optional title
    override landed by a rename, and the first index whose usage can anchor a
    prompt estimate -- the last landing line's persisted boundary, or the
    compact payload's length for a transcript that predates the field."""

    messages: list[Message]
    updated: str | None
    lines: int
    project: str = ""
    cwd: str = ""
    model: str = ""
    title: str = ""
    usage_anchor_from: int = 0


def _anchor_from(line: Mapping[str, Any], length: int) -> int | None:
    """The boundary a landing line persists, clamped to the landed list, or
    ``None`` when the line predates the field."""
    raw = line.get("usage_anchor_from")
    if not isinstance(raw, int) or isinstance(raw, bool):
        return None
    return max(0, min(raw, length))


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    """Each decodable line of the file, as objects: a line that does not parse,
    does not decode, or decodes to something other than an object, is skipped."""
    try:
        with path.open("rb") as fh:
            for line in fh:
                try:
                    decoded = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(decoded, dict):
                    yield decoded
    except OSError:
        return


def _fold(path: Path, *, resolve_assets: bool = False) -> _Fold:
    """Fold a file's lines into the conversation: turn lines accumulate their
    messages, a compact line resets the accumulated list to its own payload,
    and a torn or undecodable line is skipped, so a crash mid-append costs at
    most the turn it was landing. ``updated`` is the last turn/compact stamp --
    a file with none is a begin-line reservation, invisible to listings and
    loads. ``lines`` is the decodable line count: the seq the next landing
    numbers itself by. Assets are read only when ``resolve_assets`` is set:
    the other callers need the conversation's structure, not its pixels."""
    messages: list[Message] = []
    updated: str | None = None
    lines = 0
    project = ""
    cwd = ""
    model = ""
    title = ""
    usage_anchor_from = 0
    # The asset directory is keyed by the file's stem, so a renamed transcript
    # looks for assets under its new name and degrades the images it cannot
    # find -- the "filename is the id" rule, applied to its sidecar directory.
    assets_dir = path.parent / "assets" / path.stem
    for line in _lines(path):
        lines += 1
        kind = line.get("kind")
        if kind == "turn":
            messages.extend(
                _messages(line.get("messages"), assets_dir, resolve_assets=resolve_assets)
            )
            anchor = _anchor_from(line, len(messages))
            if anchor is not None:
                usage_anchor_from = anchor
        elif kind == "compact":
            messages = _messages(line.get("messages"), assets_dir, resolve_assets=resolve_assets)
            # The landing records its own boundary -- the compact payload's
            # unused tail or a fold from a shorter source can carry messages
            # whose usage still anchors. A transcript written before the field
            # falls back to treating the whole payload as pre-fold.
            anchor = _anchor_from(line, len(messages))
            usage_anchor_from = len(messages) if anchor is None else anchor
        elif kind == "title":
            raw_title = line.get("title")
            if isinstance(raw_title, str) and raw_title:
                title = raw_title
        stamp = line.get("updated")
        if kind in ("turn", "compact") and isinstance(stamp, str) and stamp:
            updated = stamp
        if kind in ("begin", "turn", "compact"):
            raw_project = line.get("project")
            raw_cwd = line.get("cwd")
            raw_model = line.get("model")
            if isinstance(raw_project, str):
                project = raw_project
            if isinstance(raw_cwd, str):
                cwd = raw_cwd
            if isinstance(raw_model, str):
                model = raw_model
    return _Fold(
        messages, updated, lines, project, cwd, model, title, usage_anchor_from
    )


def _private_dir(path: Path) -> None:
    """Create the store directory and tighten it best-effort to 0700.

    ``mkdir``'s mode is masked by the umask and applies only to a newly created
    leaf, so the chmod is what guarantees the store is not listable by other
    local users -- the core's grant and a pre-existing directory arrive wider."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        if stat.S_IMODE(path.stat().st_mode) & 0o077:
            path.chmod(0o700)


def _open_private(path: Path, flags: int) -> int:
    """Open ``path`` at mode 0600 and tighten a pre-existing wider file
    best-effort, without failing the open. Callers always close the fd."""
    fd = os.open(path, flags, 0o600)
    if stat.S_IMODE(os.fstat(fd).st_mode) & 0o077:
        with contextlib.suppress(OSError):
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            else:
                path.chmod(0o600)
    return fd


def _append(path: Path, line: dict[str, Any]) -> None:
    """One line, one write, appended. The directory appears on demand; a torn
    tail from a crashed append is newline-terminated first, so the fresh line
    never concatenates onto a torn one. Sessions carry conversation content, so
    the file is private: created 0600 regardless of the umask, and an existing
    wider file is tightened best-effort."""
    _private_dir(path.parent)
    torn = b""
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            torn = b"\n" if fh.read(1) != b"\n" else b""
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
    with os.fdopen(_open_private(path, flags), "ab") as fh:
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
    added, or a compact line carrying the whole list when the caller declares
    the landing a fold (``turn_done(..., compact=True)``, the output of a
    compaction or trim pass; a shortened list lands compact even undeclared).
    Each landing line carries the session's ``usage_anchor_from``, restored on
    load.
    ``updated`` stamps every landing and is what the listing and ``latest``
    sort by; ``created`` is the begin line's stamp, written once.

    Its ``sessions`` config section is ``SessionsConfig``, whose docstring
    says what ``location`` and ``keep`` do. The store writes only where the
    core granted it a slot, or where ``location: project`` says.
    """

    provides = ((Sessions, "sessions"),)
    config_spec = SessionsConfig
    stores = (StoreSlot("sessions", "data"),)
    resource_files = ("resources/session.yaml",)

    def __init__(self) -> None:
        #: The store's directory once setup resolved it: the core's grant,
        #: or the declared project location. None before that -- a store
        #: that has not been set up has nowhere to land.
        self._granted: Path | None = None
        self._cfg = SessionsConfig()
        #: The setup context, kept for the lifecycle events: begin and load
        #: emit, so every caller of the store lands in the record.
        self._ctx: Context | None = None
        self._live_map: dict[str, _Live] = {}
        #: The ``Session`` resource controller once setup registered it.
        self._resources: SessionController | None = None
        #: Picker lines, memoized against each file's size and mtime. A landing
        #: updates its own entry in place from the session it already holds, so
        #: the resource sync that follows costs no fold; unchanged sessions are
        #: never folded twice, and a changed signature still re-folds.
        self._summaries: dict[str, tuple[tuple[int, int], SessionInfo | None]] = {}
        #: Title overrides landed by ``rename`` or folded from a ``title`` line:
        #: carried in memory so an incremental landing summary keeps the chosen
        #: name without re-reading the file.
        self._titles: dict[str, str] = {}
        #: The file signature each session's live state was last anchored to:
        #: written when this store creates or lands a line, or reads a session,
        #: so a different pre-append signature exposes an external edit.
        self._anchors: dict[str, tuple[int, int]] = {}
        #: Sessions whose transcript diverged from the live state: a listing
        #: may fold the file in between, but the in-memory session stays stale
        #: until ``_read`` reloads it, so landings must keep their summaries out
        #: of the cache rather than rebuild them from ``session.messages``.
        self._diverged: set[str] = set()
        #: The in-memory session each id was last begun, landed, loaded or
        #: forked with -- the object the drive holds. Compared against the
        #: live cursor, it tells whether a session has unlanded messages.
        self._live_sessions: dict[str, Session] = {}


    async def setup(self, ctx: Context) -> None:
        """Resolve the store's directory and retention from its config section."""
        ctx.provide(Sessions, "sessions", self)
        self._ctx = ctx
        cfg = ctx.config(SessionsConfig)
        self._cfg = cfg
        if cfg.location == "project":
            self._granted = _project_dir()
        else:
            self._granted = ctx.store("sessions")
            _carry_over(self._granted)
        owner = ctx.plugin or "sessions"
        controller = SessionController(self, ctx, f"{owner}/Session")
        ctx.register_resource_controller("Session", controller)
        self._resources = controller

        async def refresh_resources(event: Event) -> None:
            del event
            await controller.sync()

        with contextlib.suppress(ContractViolation):
            ctx.subscribe(refresh_resources, kinds=(SESSIONS_CHANGED,), name="session-resources")
        controller.kick()

    @property
    def _dir(self) -> Path:
        """The granted directory, once setup resolved it. The store lands
        files only after its setup: before that there is no grant, and the
        store picks no directory of its own."""
        if self._granted is None:
            raise RuntimeError("the store has no directory before its setup: the core grants it there")
        return self._granted

    def begin(self, session: Session) -> None:
        """Name a new session: the placeholder gets a random uuid4 hex id, a
        resumed one keeps the id it arrived with. A pick that collides with a
        file already on disk is regenerated against it, and the id is reserved
        at once with a begin line -- two processes racing one id cannot both
        create the file exclusively, so the loser regenerates instead of
        silently sharing the name. The begin line carries no messages, so
        listings and loads skip the file until the first ``turn_done`` fills
        it in."""
        self._live_sessions[session.id] = session
        if session.id != _PLACEHOLDER:
            _segment(session.id)
            self._emit(SESSION_BEGUN, session.id)
            self._notify_resources()
            return
        session.id = self._new_id()
        # The begin line is created exclusively (O_CREAT | O_EXCL): two
        # processes racing one id cannot both create the file, so the loop
        # regenerates a fresh id instead of silently sharing the name. The
        # file is private (0600) regardless of the umask.
        _private_dir(self._dir)
        while True:
            path = self._dir / f"{session.id}.jsonl"
            line = {
                "seq": 0,
                "kind": "begin",
                "id": session.id,
                "created": time.strftime(_UPDATED_FORMAT),
                "project": session.project,
                "cwd": session.cwd,
                "model": session.model,
            }
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            try:
                fd = os.open(path, flags, 0o600)
            except FileExistsError:
                session.id = self._new_id()
                continue
            with os.fdopen(fd, "wb") as fh:
                fh.write(json.dumps(line, ensure_ascii=False).encode() + b"\n")
            break
        self._live_map[session.id] = _Live(messages=0, lines=1)
        self._anchors[session.id] = self._signature(path)
        self._diverged.discard(session.id)
        self._live_sessions[session.id] = session
        self._emit(SESSION_BEGUN, session.id)
        self._notify_resources()

    def begin_new(self) -> str:
        """Reserve a fresh session on disk and return its id.

        The resource controller's ``new`` action names a new conversation
        without owning the in-memory transcript the drive holds; the driver
        observes the resulting ``sessions.new`` event and switches to this id.
        """
        session = Session(id=_PLACEHOLDER)
        self.begin(session)
        return session.id

    def rename(self, session_id: str, title: str) -> None:
        """Persist a title override for one stored session.

        The title lands as its own append-only line, so older readers keep
        folding the transcript and the listing shows the chosen name instead
        of the first user message.
        """
        _segment(session_id)
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("session title must not be empty")
        path = self._dir / f"{session_id}.jsonl"
        if not path.is_file():
            raise ValueError(f"no stored session {session_id!r}")
        diverged = self._has_diverged(session_id, path)
        _append(path, {"kind": "title", "title": cleaned})
        live = self._live_map.get(session_id)
        if live is not None:
            live.lines += 1
        if diverged:
            self._mark_diverged(session_id)
        else:
            self._anchors[session_id] = self._signature(path)
            self._summaries.pop(session_id, None)
        self._titles[session_id] = cleaned
        self._notify_resources()

    def set_compacting(self, session_id: str, active: bool) -> None:
        """Mark one session's projection as background-compacting."""
        if self._resources is not None:
            self._resources.set_compacting(session_id, active)

    async def sync_resources(self) -> None:
        """Refresh the ``Session`` resources from the store now."""
        if self._resources is not None:
            await self._resources.sync()

    def _notify_resources(self) -> None:
        if self._ctx is not None:
            self._ctx.try_emit(Event(kind=SESSIONS_CHANGED, detail={}))

    def _emit(self, kind: str, session_id: str) -> None:
        """One lifecycle event, best-effort: a bus that refuses must never
        block the persistence path."""
        if self._ctx is not None:
            self._ctx.try_emit(Event(kind=kind, detail={"id": session_id}))

    def turn_done(self, session: Session, *, compact: bool = False) -> None:
        """Land the session: one line, one write, appended.

        ``compact=True`` declares the landing a fold -- a compaction or trim
        pass replaced ``session.messages`` -- so the whole list goes out as a
        compact line whose payload resets accumulation, and what loads later
        reads it as the whole history. The default lands only the messages
        added since the landings before it as a turn line, so a turn costs what
        it adds, never a rewrite. A list shorter than what is already on disk,
        with no fold declared, can only be a rewrite; it lands compact too,
        because resetting accumulation is the one safe way to keep the cursor
        from replaying the shortened list. A session the store has not seen is
        folded once from its file to find the boundary. Write errors reach the
        caller, like ``write_selection``'s: a finished turn that cannot be
        remembered still happened.

        Thinking is split out here: each landed assistant message with a
        ``reasoning`` body appends one line to ``{id}.reasoning.jsonl`` and
        carries only ``reasoning_chars`` on the turn line, so the transcript
        stays small without losing the text. A compact landing re-lands the
        whole list and appends its thinking under the compact line's seq too.
        """
        _segment(session.id)
        live = self._live(session.id)
        now = time.strftime(_UPDATED_FORMAT)
        # The declaration is the contract. The length check is the fallback:
        # a list that shrank without one can only be a rewrite, and resetting
        # accumulation is the one landing that cannot corrupt the cursor.
        folded = compact or len(session.messages) < live.messages
        assets_dir = self._dir / "assets" / session.id
        reasoning_path = self._dir / f"{session.id}.reasoning.jsonl"
        # An id is one segment, and the per-session directory must resolve to
        # exactly the one the store names: a symlink there would redirect the
        # writes.
        expected = (self._dir / "assets").resolve() / session.id
        if assets_dir.resolve() != expected:
            raise ValueError(f"session {session.id!r} escapes the assets directory")
        landed = session.messages if folded else session.messages[live.messages :]
        anchor = max(0, min(session.usage_anchor_from, len(session.messages)))
        sidecar: list[tuple[Path, dict[str, Any]]] = []
        line = {
            "seq": live.lines,
            "kind": "compact" if folded else "turn",
            "updated": now,
            "project": session.project,
            "cwd": session.cwd,
            "model": session.model,
            "usage_anchor_from": anchor,
            "messages": [
                _raw(message, assets_dir, reasoning_path, sidecar, seq=live.lines, index=index)
                for index, message in enumerate(landed)
            ],
        }
        # The live cursor moves only after the line is on disk: a failed
        # append must leave the next turn carrying what this one lost. The
        # images are already written by ``_raw``: a dangling ref is impossible,
        # an unreferenced asset is harmless.
        path = self._dir / f"{session.id}.jsonl"
        diverged = self._has_diverged(session.id, path)
        _append(path, line)
        live.messages = len(session.messages)
        live.lines += 1
        self._live_sessions[session.id] = session
        # The transcript line is the commit point: the thinking sidecar lines
        # land only after it, so a retried landing never duplicates them. A
        # sidecar write that fails here leaves thinking missing -- which the
        # sidecar's landing-log role tolerates -- and the cursor has already
        # moved, so the turn never re-lands.
        for sidecar_path, entry in sidecar:
            _append(sidecar_path, entry)
        self._prune(exclude=session.id)
        if diverged:
            # The transcript diverged from the live session: an incremental
            # summary built from ``session.messages`` would hide the external
            # content, and a listing folded in between does not reload the
            # live session, so keep the divergence sticky until ``_read``.
            self._mark_diverged(session.id)
        else:
            signature = self._signature(path)
            self._anchors[session.id] = signature
            self._summaries[session.id] = (
                signature,
                SessionInfo(
                    id=session.id,
                    title=self._titles.get(session.id) or _title(session.messages),
                    updated=now,
                    turns=sum(1 for message in session.messages if _human_turn(message)),
                    project=session.project,
                    cwd=session.cwd,
                    model=session.model,
                ),
            )
        self._notify_resources()

    def unlanded(self, session_id: str) -> int:
        """How many messages the in-memory session for ``session_id`` holds
        beyond what is on disk; 0 when the id has no live session or nothing
        is in flight."""
        live = self._live_sessions.get(session_id)
        if live is None:
            return 0
        return max(0, len(live.messages) - self._live(session_id).messages)

    def read(self, session_id: str) -> Session:
        """One stored session by exact id, rebuilt fresh, with no lifecycle
        side effect: unlike ``load`` it neither emits ``sessions.loaded`` nor
        takes the session as the live one. An unknown id raises ``ValueError``.
        """
        _segment(session_id)
        if not (self._dir / f"{session_id}.jsonl").is_file():
            raise ValueError(f"no stored session {session_id!r}")
        return self._read(session_id)

    def fork(self, source: Session, *, until_turn: int | None = None) -> Session:
        """Branch a conversation: a fresh stored session carrying its history.

        The store names the branch -- ``begin`` turns the placeholder into a
        fresh id and reserves it on disk -- and the copied history lands as one
        line, because the whole list is the delta against the empty
        reservation. The source is untouched. This is the persisted level;
        the loop's transaction boundaries clone in memory with
        ``Session.fork`` instead, which needs no id and never writes.

        ``until_turn`` keeps only the history before the ``(until_turn + 1)``-th
        human turn -- the first ``until_turn`` human turns and their replies;
        ``1`` cuts just before the second human turn, the last turn keeps the
        whole history. It must be at least 1 and no more than the number of
        human turns (user messages with human provenance); ``None`` copies the
        whole history. Out-of-range values raise ``ValueError``.

        The fork copies ``project``, ``cwd`` and ``model``, carries the
        source's ``usage_anchor_from`` clamped to the kept prefix and starts
        with a fresh ``fold_count``. Images in the copied history land in the
        fork's own asset directory, so the fork stays intact after the source
        is dropped.
        """
        messages = _cut(source.messages, until_turn)
        forked = Session(
            id=_PLACEHOLDER,
            messages=messages,
            project=source.project,
            cwd=source.cwd,
            model=source.model,
            usage_anchor_from=min(source.usage_anchor_from, len(messages)),
        )
        self.begin(forked)
        self.turn_done(forked)
        self._live_sessions[forked.id] = forked
        return forked

    def adopt(self, source: Session, target: Session) -> None:
        """Commit one branch into another: copy the messages, land the delta.

        The store-level spelling of a commit --
        ``target.messages[:] = source.messages`` then ``turn_done`` -- kept
        here so drivers and evals express it in one call and get the minimal
        write the live cursor already implies: only what the target had not
        landed before goes into the file. The minimal write is only sound
        when the target's landed transcript is a prefix of the source: a
        branch that diverged -- forked from an earlier turn, or compacted
        its history -- lands as a fold, so the adopted transcript replaces
        the target's instead of mixing with its stale messages.
        """
        live = self._live_map.get(target.id)
        landed = (
            self._folded_landed(target.id)
            if live is None
            else target.messages[: live.messages]
        )
        folded = (
            len(source.messages) < len(landed)
            or source.messages[: len(landed)] != landed
        )
        target.messages[:] = list(source.messages)
        target.usage_anchor_from = source.usage_anchor_from
        self.turn_done(target, compact=folded)

    def _folded_landed(self, session_id: str) -> list[Message]:
        """The messages on disk for an id the store has not seen, folded
        once. A missing or unreadable file has landed nothing."""
        _segment(session_id)
        try:
            fold = _fold(self._dir / f"{session_id}.jsonl")
        except (OSError, UnicodeDecodeError, msgspec.ValidationError):
            return []
        self._remember_title(session_id, fold.title)
        return fold.messages

    def drop(self, session_id: str) -> None:
        """Discard one stored session: transcript, reasoning sidecar, sidecar
        assets, live state.

        Rollback cleanup, idempotent by design: an unknown id -- a branch that
        never landed -- touches nothing rather than failing the caller that is
        already unwinding. A malformed id still raises before any path is
        composed, like every other id the store accepts.
        """
        _segment(session_id)
        with contextlib.suppress(OSError):
            (self._dir / f"{session_id}.jsonl").unlink()
        with contextlib.suppress(OSError):
            (self._dir / f"{session_id}.reasoning.jsonl").unlink()
        shutil.rmtree(self._dir / "assets" / session_id, ignore_errors=True)
        self._live_sessions.pop(session_id, None)
        self._live_map.pop(session_id, None)
        self._summaries.pop(session_id, None)
        self._titles.pop(session_id, None)
        self._anchors.pop(session_id, None)
        self._diverged.discard(session_id)
        self._notify_resources()

    def list_sessions(self) -> tuple[SessionInfo, ...]:
        """Every stored session, newest first.

        A file that does not parse, or folds to no turn/compact line, is
        skipped: one damaged transcript must not remove the others from the
        picker.
        """
        return self._listing()

    def list_project_sessions(self, project: str) -> tuple[SessionInfo, ...]:
        """Stored sessions attributed to ``project``, newest first."""
        return tuple(info for info in self._listing() if info.project == project)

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
            if entry.name.endswith(".reasoning.jsonl"):
                continue
            if exclude is not None and entry.stem == exclude:
                continue
            try:
                info = self._summary(entry)
            except (OSError, UnicodeDecodeError, msgspec.ValidationError):
                continue
            if info is not None:
                infos.append(info)
        infos.sort(key=lambda i: (i.updated, i.id), reverse=True)
        return tuple(infos)

    @staticmethod
    def _signature(entry: Path) -> tuple[int, int]:
        """The file signature a cached summary is valid for."""
        stamp = entry.stat()
        return (stamp.st_mtime_ns, stamp.st_size)

    def _has_diverged(self, session_id: str, path: Path) -> bool:
        """Whether the transcript may not match the live session.

        A session this store anchored must still carry that exact signature;
        a preexisting file without an anchor is unknown and treated as
        divergent. A missing file has nothing to diverge from.
        """
        if session_id in self._diverged:
            return True
        anchor = self._anchors.get(session_id)
        try:
            signature = self._signature(path)
        except OSError:
            return anchor is not None
        if anchor is None:
            return True
        return signature != anchor

    def _mark_diverged(self, session_id: str) -> None:
        """Record that the file diverged and drop every cached view of it."""
        self._diverged.add(session_id)
        self._anchors.pop(session_id, None)
        self._summaries.pop(session_id, None)
        self._titles.pop(session_id, None)

    def _remember_title(self, session_id: str, title: str) -> None:
        """Track a folded title override, or forget it once the file has none."""
        if title:
            self._titles[session_id] = title
        else:
            self._titles.pop(session_id, None)

    def _summary(self, entry: Path) -> SessionInfo | None:
        """One file's picker line, or ``None`` when it is not a transcript: no
        turn/compact line, so no ``updated`` stamp.

        Memoized on the file's size and mtime: folding is proportional to the
        session's bytes, and a landing writes its own updated entry in place.
        A changed file (an external edit or a fresh process) misses the
        signature and folds again.
        """
        signature = self._signature(entry)
        cached = self._summaries.get(entry.stem)
        if cached is not None and cached[0] == signature:
            return cached[1]
        fold = _fold(entry)
        self._remember_title(entry.stem, fold.title)
        info = None
        if fold.updated is not None:
            info = SessionInfo(
                id=entry.stem,
                title=fold.title or _title(fold.messages),
                updated=fold.updated,
                turns=sum(1 for m in fold.messages if _human_turn(m)),
                project=fold.project,
                cwd=fold.cwd,
                model=fold.model,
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
            # A begin-only reservation (the resource 'new' action) carries no
            # updated stamp, so listings skip it; its exact id still loads as
            # an empty session instead of leaving the reservation unreachable.
            if self._is_reservation(id_prefix):
                session = self._read(id_prefix)
                self._live_sessions[session.id] = session
                self._emit(SESSION_LOADED, session.id)
                return session
            raise ValueError(f"no session starts with {id_prefix!r}")
        if len(matches) > 1:
            raise ValueError(
                f"{id_prefix!r} matches several sessions: {', '.join(i.id for i in matches)}"
            )
        session = self._read(matches[0].id)
        self._live_sessions[session.id] = session
        self._emit(SESSION_LOADED, session.id)
        return session

    def _is_reservation(self, session_id: str) -> bool:
        """True when the exact id is a begin-line-only file on disk."""
        try:
            _segment(session_id)
            path = self._dir / f"{session_id}.jsonl"
            if not path.is_file():
                return False
            return _fold(path).updated is None
        except (ValueError, OSError, UnicodeDecodeError, msgspec.ValidationError):
            return False

    def latest(self) -> Session | None:
        """The most recently stored session, rebuilt fresh, or ``None`` when
        nothing is stored yet."""
        infos = self.list_sessions()
        if not infos:
            return None
        session = self._read(infos[0].id)
        self._live_sessions[session.id] = session
        self._emit(SESSION_LOADED, session.id)
        return session

    def reasoning(self, session_id: str) -> list[dict[str, Any]]:
        """The full thinking one session's sidecar holds, oldest first.

        New landings keep no reasoning body on the transcript -- the turn line
        carries only ``reasoning_chars`` -- so loading cannot rehydrate
        ``Message.reasoning``. This reader is the contract for the full text:
        one decoded ``{seq, ts, call, text}`` line per thinking-bearing
        assistant message, in landing order. A missing or unparsable sidecar
        reads empty, never raising.
        """
        _segment(session_id)
        return list(_lines(self._dir / f"{session_id}.reasoning.jsonl"))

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
                self._remember_title(session_id, fold.title)
                live = _Live(messages=len(fold.messages), lines=fold.lines)
            self._live_map[session_id] = live
        return live

    def _read(self, session_id: str) -> Session:
        """Rebuild one session from its file: fresh struct, the file's id.

        The file's own ``id`` field is ignored -- the filename is the id, so a
        file renamed on disk still loads under the name it is listed under.
        """
        try:
            fold = _fold(self._dir / f"{session_id}.jsonl", resolve_assets=True)
        except (OSError, UnicodeDecodeError, msgspec.ValidationError) as exc:
            raise ValueError(f"session {session_id!r} is unreadable: {exc}") from None
        self._remember_title(session_id, fold.title)
        self._live_map[session_id] = _Live(messages=len(fold.messages), lines=fold.lines)
        path = self._dir / f"{session_id}.jsonl"
        with contextlib.suppress(OSError):
            self._anchors[session_id] = self._signature(path)
        self._diverged.discard(session_id)
        return Session(
            id=session_id,
            messages=list(fold.messages),
            project=fold.project,
            cwd=fold.cwd,
            model=fold.model,
            usage_anchor_from=fold.usage_anchor_from,
        )

    def _new_id(self) -> str:
        """A fresh opaque id: uuid4 hex, 32 lowercase hex characters. The id
        orders nothing -- listings sort by the ``updated`` stamp -- and its
        uniqueness is probabilistic in the 128-bit space, with the exclusive
        begin-line create as the deterministic backstop."""
        return uuid.uuid4().hex

    def _prune(self, *, exclude: str) -> None:
        """Drop the oldest sessions beyond ``keep``; the current one is
        excluded, and ``keep <= 0`` disables the pass entirely."""
        if self._cfg.keep <= 0:
            return
        surplus = [i.id for i in self._listing(exclude=exclude)][self._cfg.keep - 1 :]
        for session_id in surplus:
            with contextlib.suppress(OSError):
                (self._dir / f"{session_id}.jsonl").unlink()
            with contextlib.suppress(OSError):
                (self._dir / f"{session_id}.reasoning.jsonl").unlink()
            shutil.rmtree(self._dir / "assets" / session_id, ignore_errors=True)
            self._summaries.pop(session_id, None)
            self._titles.pop(session_id, None)
            self._anchors.pop(session_id, None)
            self._diverged.discard(session_id)
            self._live_map.pop(session_id, None)
            self._live_sessions.pop(session_id, None)
