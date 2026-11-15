"""The trace plugin: every bus event, appended to a JSONL file.

The bus carries the full execution flow -- turns, streamed assistant output,
tool calls and their results, review reports, and whatever kinds are added
next -- but delivery is in-memory: an event nobody persists is gone once it is
handled. The session store deliberately keeps only the committed conversation,
so retries, rollbacks and corrective prompts leave no trace there. This plugin
is that trace: one JSON object per event, appended and flushed as it arrives.

The recorder is configuration-driven: ``trace.path`` names the file and
``trace.enabled`` (default true when a path is present) is the on/off knob.
Without a ``trace`` section, without a string ``path``, or with
``enabled: false`` it subscribes to nothing and writes nothing. The path is
fixed for the process: setup is the only place configuration and registration
are available, and no session id exists there, so a ``{session}`` placeholder
cannot be substituted -- callers point at a per-process file instead.

Fidelity is the contract: every event is recorded in full, reasoning and review
text included. Consumers -- plugins, evals, ad-hoc readers -- read this file or
subscribe to the bus themselves and filter on their side. Sampling or trimming
here would silently change what everyone downstream can observe.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from coco.api.context import Context
from coco.api.models import Event
from coco.api.plugin import Plugin

#: Room for a streaming burst: assistant deltas multiply a turn's event count,
#: and a recorder that falls behind would fail the session it is auditing.
_CAPACITY = 1024


class Trace(Plugin):
    """Records every event as one JSON line at ``trace.path``.

    The subscription is a wildcard, so the closed ``EventKind`` set is not
    repeated here: kinds added after this plugin ships are recorded too. The
    file is opened during setup and closed in teardown; a handler that runs
    after teardown has no stream to write to and returns.
    """

    def __init__(self) -> None:
        self._path: Path | None = None
        self._out: TextIO | None = None

    async def setup(self, ctx: Context) -> None:
        """Open the configured file and subscribe to every event.

        A missing, non-string or empty ``path`` leaves the plugin inert, as
        does ``enabled: false``; the knob defaults to on when a path exists.
        Any other failure to create or open the file is a setup failure: a
        trace that silently writes nowhere is worse than a loud
        misconfiguration.
        """
        if ctx.config().get("enabled") is False:
            return
        raw = ctx.config().get("path")
        if not isinstance(raw, str) or not raw.strip():
            return
        self._path = Path(raw).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._out = self._path.open("a", encoding="utf-8")
        ctx.subscribe(self._record, capacity=_CAPACITY, name="trace")

    async def teardown(self) -> None:
        """Close the stream. Idempotent, so a setup failure and a normal
        shutdown can both reach it."""
        if self._out is not None:
            self._out.close()
            self._out = None

    async def _record(self, event: Event) -> None:
        """One event as one line: handle, write, flush.

        ``detail`` is passed through unchanged -- the per-kind conventions are
        the producers', and an audit that reshapes them is no longer an audit.
        The timestamp is the recorder's own, taken when the line is written.
        """
        out = self._out
        if out is None:
            return
        line = {
            "ts": datetime.now(UTC).isoformat(),
            "seq": event.seq,
            "trace_id": event.trace_id,
            "kind": str(event.kind),
            "detail": dict(event.detail) if event.detail is not None else None,
        }
        out.write(json.dumps(line, ensure_ascii=False) + "\n")
        out.flush()
