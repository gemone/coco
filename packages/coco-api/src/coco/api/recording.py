"""The event file's one implementation: append, flush, close.

The journal and trace answer different owners -- machine-global and off by
default, a plugin's own configured path -- but they write the same line through
the same lifecycle. ``event_line`` is the shared shape; ``EventRecorder`` is the
shared file, so a change to how an event lands on disk lands for both.
"""

import contextlib
import json
import os
import pathlib
import stat
from datetime import UTC, datetime
from typing import TextIO

from coco.api.models import Event


def event_line(event: Event) -> str:
    """One event as a JSON line -- the journalers' shared shape: the bus
    fields plus the write-time wall clock. Callers own the writing."""
    return json.dumps(
        {
            "ts": datetime.now(UTC).isoformat(),
            "seq": event.seq,
            "trace_id": event.trace_id,
            "kind": str(event.kind),
            "detail": dict(event.detail) if event.detail is not None else None,
        },
        ensure_ascii=False,
    )


class EventRecorder:
    """The event file's one implementation: append, flush, close.

    The journal and trace answer different owners -- machine-global and
    off by default, a plugin's own configured path -- but write the same
    line through the same lifecycle. The differences are parameters:
    a lazy recorder opens on its first write; an owned one is opened by
    its owner during setup, where a bad path must fail loudly. After
    close() a write is a no-op, so a straggling handler never
    resurrects the file.
    """

    def __init__(self, path: pathlib.Path, *, lazy: bool = False) -> None:
        self._path = path
        self._lazy = lazy
        self._out: TextIO | None = None
        self._closed = False

    def open(self) -> None:
        """Create the parent directories and open the file for appending.

        Idempotent while the file is open; a failure to create or open
        propagates, because a recorder that silently writes nowhere is worse
        than a loud misconfiguration. Reopening after ``close`` raises: the
        lifecycle is one-way, so a straggling write cannot resurrect the file.

        Events carry conversation content, so the file is private: it is
        created with mode 0600 regardless of the umask, and an existing file
        with wider bits is tightened best-effort, without failing the open.
        """
        if self._closed:
            raise RuntimeError("cannot reopen a closed event recorder")
        if self._out is not None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        flags = (
            os.O_WRONLY
            | os.O_APPEND
            | os.O_CREAT
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(self._path, flags, 0o600)
        if stat.S_IMODE(os.fstat(fd).st_mode) & 0o077:
            with contextlib.suppress(OSError):
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                else:
                    self._path.chmod(0o600)
        self._out = os.fdopen(fd, "a", encoding="utf-8", newline="\n")

    def write(self, event: Event) -> None:
        """Append one event as one JSON line and flush it.

        After ``close`` this is a no-op. An owned recorder that was never
        opened stays silent; a lazy one opens on this first write.
        """
        if self._closed:
            return
        if self._out is None:
            if not self._lazy:
                return
            self.open()
        out = self._out
        assert out is not None
        out.write(event_line(event) + "\n")
        out.flush()

    def close(self) -> None:
        """Close the file. Idempotent, and after it a write is a no-op."""
        if self._out is not None:
            self._out.close()
            self._out = None
        self._closed = True
