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

import json
from pathlib import Path
from typing import Any

from coco.api.files import atomic_write
from coco.api.text import digest

from coco.auto_learning.records import Record
from coco.auto_learning.text import clip, redact

#: The state file's schema version. A file from a future version is treated
#: as absent -- cursors are a cache, never the record of truth.
_VERSION = 1

#: The raw log and the cursors are local state, not project knowledge;
#: ``memory.md`` is the file a project commits. The store writes this
#: ``.gitignore`` once, so a repository never publishes transcript excerpts by
#: accident.
_GITIGNORE = "records.jsonl\nstate.json\n*.tmp\n"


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
        """Write the store's own ``.gitignore`` once, so raw records and
        cursors never travel with the repository that carries ``memory.md``."""
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            ignore = self.root / ".gitignore"
            if not ignore.exists():
                ignore.write_text(_GITIGNORE, encoding="utf-8")
        except OSError:
            pass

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
        """Every decodable record line, oldest first."""
        try:
            text = self.records_path.read_text(encoding="utf-8")
        except OSError:
            return []
        lines: list[dict[str, Any]] = []
        for line in text.splitlines():
            try:
                decoded = json.loads(line)
            except ValueError:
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
        idempotent.
        """
        if not records:
            return 0
        fresh: list[tuple[str, Record]] = []
        for record in records:
            ident = _ident(record)
            if ident in self._ids:
                continue
            self._ids.add(ident)
            fresh.append((ident, record))
        if not fresh:
            return 0
        new: list[dict[str, Any]] = []
        for ident, record in fresh:
            new.append(
                {
                    "seq": self._seq,
                    "id": ident,
                    "ts": record.ts,
                    "source": record.source,
                    "session": record.session,
                    "role": record.role,
                    "text": record.text,
                    "decision": record.decision,
                }
            )
            self._seq += 1
        if self.max_records and self._count + len(new) > self.max_records:
            lines = (self._lines() + new)[-self.max_records :]
            atomic_write(
                self.records_path,
                "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
            )
            self._count = len(lines)
        else:
            self._append_raw(
                "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in new)
            )
            self._count += len(new)
        return len(fresh)

    def _append_raw(self, payload: str) -> None:
        """One append-mode write. A torn tail from a crashed append is
        newline-terminated first, so the fresh line never concatenates onto
        it."""
        self.records_path.parent.mkdir(parents=True, exist_ok=True)
        torn = ""
        if self.records_path.exists() and self.records_path.stat().st_size:
            with self.records_path.open("rb") as handle:
                handle.seek(-1, 2)
                if handle.read(1) != b"\n":
                    torn = "\n"
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(torn + payload)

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
        except OSError:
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
