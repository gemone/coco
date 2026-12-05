"""The core events journal: every bus event, one JSON line, when enabled.

The runtime owns this subscription -- core configuration, machine-global, off
by default. The line shape is the shared ``event_line`` from coco-api, the
same one trace writes; the two answer different owners: the journal is the
machine's debug source, trace is a plugin configuring its own recording.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from coco.api.models import Event, event_line
from coco.core.paths import events_file

if TYPE_CHECKING:
    from coco.core.context import RealContext

#: The journal's mailbox: a burst outrunning the writer waits here, and a
#: full mailbox is the bus's normal overflow story, not the journal's.
_CAPACITY = 1024


class Journal:
    """The runtime's journal subscriber: one handler, one open file.

    Created only when the core configuration enables it, so an idle journal
    costs a construction and nothing else.
    """

    def __init__(self, path: str) -> None:
        self._path = Path(path).expanduser() if path else events_file()
        self._file = None

    def subscribe(self, ctx: RealContext) -> None:
        """Wire the handler and the file close into the context, owned by
        ``journal`` so dispose() unwinds exactly this subscription."""
        ctx.subscribe(self._record, capacity=_CAPACITY, name="journal")
        ctx.on_shutdown(self.close)

    async def _record(self, event: Event) -> None:
        """One event, one JSON line, flushed; the file opens on first write."""
        out = self._file
        if out is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            out = self._file = self._path.open("a", encoding="utf-8")
        out.write(event_line(event) + "\n")
        out.flush()

    async def close(self) -> None:
        """Close the file; idempotent like every shutdown callback."""
        if self._file is not None:
            self._file.close()
            self._file = None
