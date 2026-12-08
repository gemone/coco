"""The core events journal: every bus event, one JSON line, when enabled.

The runtime owns this subscription -- core configuration, machine-global, off
by default. The line shape and the file lifecycle are the shared recorder from
coco-api, the same one trace uses; the two answer different owners: the journal
is the machine's debug source, trace is a plugin configuring its own recording.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from coco.api.models import Event
from coco.api.recording import EventRecorder
from coco.core.paths import events_file

if TYPE_CHECKING:
    from coco.core.context import RealContext

#: The journal's mailbox: a burst outrunning the writer waits here, and a
#: full mailbox is the bus's normal overflow story, not the journal's.
_CAPACITY = 1024


class Journal:
    """The runtime's journal subscriber: one handler, one shared recorder.

    Created only when the core configuration enables it, so an idle journal
    costs a construction and nothing else. The recorder is lazy, so the file
    opens on the first event rather than here.
    """

    def __init__(self, path: str) -> None:
        self._recorder = EventRecorder(Path(path).expanduser() if path else events_file(), lazy=True)

    def subscribe(self, ctx: RealContext) -> None:
        """Wire the handler and the file close into the context, owned by
        ``journal`` so dispose() unwinds exactly this subscription."""
        ctx.subscribe(self._record, capacity=_CAPACITY, name="journal")
        ctx.on_shutdown(self.close)

    async def _record(self, event: Event) -> None:
        """One event, one JSON line, flushed; the file opens on first write."""
        self._recorder.write(event)

    async def close(self) -> None:
        """Close the file; idempotent like every shutdown callback."""
        self._recorder.close()
