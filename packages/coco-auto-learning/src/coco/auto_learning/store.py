"""The on-disk store: records, cursors and the compiled memory.

Everything lives under one directory -- ``.agents/coco`` by default:

``records.jsonl``
    Every learned slice, one JSON object per line, bounded to the newest
    ``max_records`` lines. Each line carries a stable ``id`` (a digest of the
    record's fields), the source cursor ``seq`` the summary pass reads, and
    the record itself. A record already present is never appended twice, even
    across restarts.

``state.json``
    The adapters' cursors, the summary cursor and the last summary time. It is
    written atomically after the records it describes, so a crash costs a
    re-read, never a hole.

``memory.md``
    The distilled memory, managed by :mod:`coco.auto_learning.memory`.

The store never writes outside its root. A root path is the operator's
choice; the default is relative to the working tree and travels with the
repository.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
from pathlib import Path
from typing import Any

from coco.api.files import atomic_write, atomic_write_bytes
from coco.api.text import digest

from coco.auto_learning.records import Record
from coco.auto_learning.text import clip, redact

#: The state file's schema version. A file from a future version is treated
#: as absent -- cursors are a cache, never the record of truth.
_VERSION = 1

#: The store's managed section in its own ``.gitignore``. Everything under the
#: root is local state: raw records, cursors and the ``.gitignore`` itself. The
#: directory stays out of ``git status`` as untracked entries; already tracked
#: files stay tracked. User rules outside the section are preserved
#: byte-for-byte, including rules that are not UTF-8.
_MANAGED_BEGIN = b"# >>> coco auto-learning managed >>>"
_MANAGED_END = b"# <<< coco auto-learning managed <<<"
_MANAGED_RULE = b"*"
#: Rules the store owns inside a managed block, including the pre-marker
#: layout's exact rules so an old store migrates to the managed block.
_LEGACY_RULES = frozenset({b"records.jsonl", b"state.json", b"*.tmp"})
_MANAGED_RULES = _LEGACY_RULES | {_MANAGED_RULE}


def _split_lines(data: bytes) -> list[bytes]:
    """Split ``data`` on CRLF, LF or CR, keeping each line's ending intact."""
    lines: list[bytes] = []
    start = 0
    index = 0
    length = len(data)
    while index < length:
        byte = data[index]
        if byte == 0x0D:
            index += 2 if index + 1 < length and data[index + 1] == 0x0A else 1
            lines.append(data[start:index])
            start = index
        elif byte == 0x0A:
            index += 1
            lines.append(data[start:index])
            start = index
        else:
            index += 1
    if start < length:
        lines.append(data[start:])
    return lines


def _body(line: bytes) -> bytes:
    """A line without its ending, for marker and rule comparison only."""
    return line.rstrip(b"\r\n").strip()


def _strip_managed_blocks(lines: list[bytes]) -> tuple[list[bytes], int]:
    """Remove complete managed blocks, leaving every other byte in place.

    A block is complete only when an opening marker is followed by at least
    one managed rule line and then the closing marker, all contiguous. An
    unmatched marker or a block holding user rules is ordinary user content.
    """
    kept: list[bytes] = []
    removed = 0
    index = 0
    count = len(lines)
    while index < count:
        if _body(lines[index]) == _MANAGED_BEGIN:
            end = index + 1
            while end < count and _body(lines[end]) in _MANAGED_RULES:
                end += 1
            if (
                end > index + 1
                and end < count
                and _body(lines[end]) == _MANAGED_END
            ):
                removed += 1
                index = end + 1
                continue
        kept.append(lines[index])
        index += 1
    return kept, removed


def _is_legacy_only(lines: list[bytes]) -> bool:
    """Whether the content is just the pre-marker rule list."""
    rules = [body for body in (_body(line) for line in lines) if body]
    return bool(rules) and all(rule in _LEGACY_RULES for rule in rules)


def _newline_style(data: bytes) -> bytes:
    """The line ending a new managed block uses: the file's own, or LF."""
    if b"\r\n" in data:
        return b"\r\n"
    if b"\r" in data and b"\n" not in data:
        return b"\r"
    return b"\n"


def _managed_block(newline: bytes) -> bytes:
    return newline.join((_MANAGED_BEGIN, _MANAGED_RULE, _MANAGED_END)) + newline


def _merge_gitignore(data: bytes) -> bytes:
    """Keep the user's rules byte-for-byte and place the managed block last.

    Complete managed blocks are removed wherever they stand; one fresh block
    is appended at the end so ``*`` always wins over the user's earlier rules
    and repeated calls converge on the same bytes. Non-UTF-8 content needs no
    decoding. The old unmarked rule list, when it is the whole file, is
    replaced by the managed block; mixed with user rules, it is kept and the
    block is appended. A line separator precedes the block only when the kept
    content does not already end with one.
    """
    lines = _split_lines(data)
    kept, _ = _strip_managed_blocks(lines)
    if _is_legacy_only(kept):
        kept = []
    newline = _newline_style(data)
    block = _managed_block(newline)
    if not kept:
        return block
    prefix = b"".join(kept)
    if not prefix.endswith((b"\r", b"\n")):
        prefix += newline
    return prefix + block


def _read_json(path: Path) -> dict[str, Any]:
    """A JSON object from ``path``; empty for a missing, unreadable or
    non-object file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _ident(record: Record) -> str:
    """One record's identity: its source, conversation, role, time and text."""
    payload = "\0".join(
        (record.source, record.session, record.role, f"{record.ts:.6f}", record.text)
    )
    return digest(payload, length=16)


def _private_dir(path: Path) -> None:
    """Create the store directory and tighten it best-effort to 0700.

    ``mkdir``'s mode is masked by the umask and applies only to a newly created
    leaf, so the chmod is what guarantees the store is not listable by other
    local users -- a pre-existing directory arrives wider.
    """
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


def _tighten_file(path: Path) -> None:
    """Tighten ``path`` to 0600 when it is group- or world-accessible."""
    with contextlib.suppress(OSError):
        if stat.S_IMODE(path.stat().st_mode) & 0o077:
            path.chmod(0o600)


class Store:
    """The ``.agents/coco`` tree.

    ``load`` reads the state once at setup and remembers the record ids, so
    appends dedupe in memory; the cursors it returns are plain dictionaries
    the plugin reads and writes. ``append`` writes records and returns how many
    were new; the caller commits the cursors with ``save_state`` after that
    write succeeds.
    """

    def __init__(self, root: Path, *, max_records: int = 1_000) -> None:
        self.root = root
        self.records_path = root / "records.jsonl"
        self.state_path = root / "state.json"
        self.memory_path = root / "memory.md"
        self.max_records = max_records
        self._ids: set[str] = set()
        self._seq = 1
        self._count = 0
        self._state: dict[str, Any] = {}

    def load(self) -> dict[str, Any]:
        """Read the state and the record ids; returns the state dictionary.

        A state from an unknown schema is ignored wholesale. The record ids
        load from the file as it stands, so a restart never re-appends what a
        previous process already wrote.
        """
        state: dict[str, Any] = _read_json(self.state_path)
        if state.get("version") != _VERSION:
            state = {"version": _VERSION}
        self._state = state
        state.setdefault("files", {})
        state.setdefault("opencode", {})
        state.setdefault("summarized_seq", 0)
        state.setdefault("last_summary", 0.0)
        highest = 0
        lines = self._lines()
        for line in lines:
            raw_id = line.get("id")
            if isinstance(raw_id, str):
                self._ids.add(raw_id)
            seq = line.get("seq")
            if isinstance(seq, int):
                highest = max(highest, seq)
        self._count = len(lines)
        stored = state.get("next_seq")
        self._seq = max(highest + 1, stored if isinstance(stored, int) else 1, 1)
        self._ignore()
        return state

    def _ignore(self) -> None:
        """Refresh the store's own ``.gitignore`` so the whole directory stays
        out of version control, while preserving user rules outside the
        managed block.

        Only a missing file is created, exclusively so a concurrent writer is
        detected and its content re-read and merged. Any other read failure
        (permissions, a read-only mount, another ``OSError``) leaves the file
        untouched: a failure to read is never treated as empty content.
        """
        try:
            _private_dir(self.root)
        except OSError:
            return
        ignore = self.root / ".gitignore"
        try:
            existing = ignore.read_bytes()
        except FileNotFoundError:
            try:
                with ignore.open("xb") as handle:
                    handle.write(_merge_gitignore(b""))
                return
            except FileExistsError:
                try:
                    existing = ignore.read_bytes()
                except OSError:
                    return
            except OSError:
                return
        except OSError:
            return
        updated = _merge_gitignore(existing)
        if updated != existing:
            with contextlib.suppress(OSError):
                atomic_write_bytes(ignore, updated)

    @property
    def state(self) -> dict[str, Any]:
        """The state dictionary ``load`` returned, for the plugin to edit."""
        return self._state

    def save_state(self, state: dict[str, Any]) -> None:
        """Persist the cursors and counters atomically."""
        state["version"] = _VERSION
        state["next_seq"] = self._seq
        atomic_write(self.state_path, json.dumps(state, ensure_ascii=False, indent=2))

    def _lines(self) -> list[dict[str, Any]]:
        """Every decodable record line, oldest first.

        Reads raw bytes and decodes each line on its own, so a torn line --
        including one cut inside a multi-byte UTF-8 character -- is skipped
        instead of aborting the scan.
        """
        try:
            data = self.records_path.read_bytes()
        except OSError:
            return []
        lines: list[dict[str, Any]] = []
        for raw in data.splitlines():
            try:
                decoded = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue
            if isinstance(decoded, dict):
                lines.append(decoded)
        return lines

    def append(self, records: list[Record]) -> int:
        """Append the records not seen before; returns how many landed.

        Under the cap the file is opened for append and one line written per
        record -- the common case costs the new records, not the log. Crossing
        the cap folds the file once, keeping the newest ``max_records`` lines.
        The in-memory id set makes both the live process and a restart
        idempotent. Dedupe state advances only after the write succeeds, so a
        failed write can be retried.
        """
        if not records:
            return 0
        fresh: list[tuple[str, Record]] = []
        batch: set[str] = set()
        for record in records:
            ident = _ident(record)
            if ident in self._ids or ident in batch:
                continue
            batch.add(ident)
            fresh.append((ident, record))
        if not fresh:
            return 0
        new: list[dict[str, Any]] = []
        seq = self._seq
        for ident, record in fresh:
            new.append(
                {
                    "seq": seq,
                    "id": ident,
                    "ts": record.ts,
                    "source": record.source,
                    "session": record.session,
                    "role": record.role,
                    "text": record.text,
                    "decision": record.decision,
                }
            )
            seq += 1
        count = self._count
        if self.max_records and count + len(new) > self.max_records:
            lines = (self._lines() + new)[-self.max_records :]
            _private_dir(self.records_path.parent)
            _tighten_file(self.records_path)
            atomic_write_bytes(
                self.records_path,
                ("\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n").encode(
                    "utf-8"
                ),
            )
            count = len(lines)
        else:
            self._append_raw(
                "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in new)
            )
            count += len(new)
        self._ids.update(batch)
        self._seq = seq
        self._count = count
        return len(fresh)

    def _append_raw(self, payload: str) -> None:
        """One append-mode write in bytes. A torn tail from a crashed append
        is newline-terminated first, so the fresh line never concatenates onto
        it even when the tail cuts a multi-byte character. Records carry
        conversation content, so the file is private: created 0600 regardless
        of the umask, and an existing wider file is tightened best-effort."""
        _private_dir(self.records_path.parent)
        torn = b""
        if self.records_path.exists() and self.records_path.stat().st_size:
            with self.records_path.open("rb") as handle:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    torn = b"\n"
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        with os.fdopen(_open_private(self.records_path, flags), "ab") as handle:
            handle.write(torn + payload.encode("utf-8"))

    def pending(self, *, max_chars: int) -> list[tuple[int, Record]]:
        """Records newer than the summary cursor, oldest first, bounded.

        The bound is spent on whole records: the scan stops before the record
        that would cross it, so the summary cursor always names a record the
        model actually saw. A first record longer than the bound still rides
        alone -- otherwise the cursor could never advance.
        """
        through = self._state.get("summarized_seq", 0)
        pending: list[tuple[int, Record]] = []
        spent = 0
        for line in self._lines():
            seq = line.get("seq")
            if not isinstance(seq, int) or seq <= through:
                continue
            text = line.get("text")
            if not isinstance(text, str) or not text:
                continue
            if pending and spent + len(text) > max_chars:
                break
            record = Record(
                source=str(line.get("source", "")),
                session=str(line.get("session", "")),
                role=str(line.get("role", "user")),
                text=text,
                ts=float(line.get("ts", 0.0)),
                decision=bool(line.get("decision", False)),
            )
            pending.append((seq, record))
            spent += len(text)
        return pending

    def advanced(self, seq: int) -> None:
        """Move the summary cursor past the records a summary consumed."""
        through = self._state.get("summarized_seq", 0)
        if seq > through:
            self._state["summarized_seq"] = seq

    def memory(self) -> str:
        """The compiled memory as it stands; "" when none was written yet."""
        try:
            return self.memory_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # A hand-edited memory.md saved in another encoding reads as no
            # memory; the file is never overwritten by this read.
            return ""

    def write_memory(self, text: str) -> None:
        """Replace the compiled memory atomically."""
        atomic_write(self.memory_path, text)

    def record_decision(self, text: str, ts: float, max_chars: int) -> Record:
        """The record shape for a decision the operator registered directly."""
        return Record(
            source="operator",
            session="chat",
            role="user",
            text=clip(redact(" ".join(text.split())), max_chars),
            ts=ts,
            decision=True,
        )
