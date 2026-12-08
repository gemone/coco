"""The trace plugin: every bus event, appended to a JSONL file.

The bus carries the full execution flow -- turns, streamed assistant output,
tool calls and their results, review reports, and whatever kinds are added
next -- but delivery is in-memory: an event nobody persists is gone once it is
handled. The session store deliberately keeps only the committed conversation,
so retries, rollbacks and corrective prompts leave no trace there. This plugin
is that trace: one JSON object per event, appended and flushed as it arrives.

The recorder is configuration-driven: ``trace.path`` names the file and
``trace.enabled`` (default true) is the on/off knob. Without a ``trace``
section, without a ``path``, or with ``enabled: false`` it subscribes to
nothing and writes nothing. The path is
fixed for the process: setup is the only place configuration and registration
are available, and no session id exists there, so a ``{session}`` placeholder
cannot be substituted -- callers point at a per-process file instead.

Fidelity is the contract: every event is recorded in full, reasoning and review
text included. Consumers -- plugins, evals, ad-hoc readers -- read this file or
subscribe to the bus themselves and filter on their side. Sampling or trimming
here would silently change what everyone downstream can observe.
"""

from pathlib import Path

from coco.api.config import Section
from coco.api.context import Context
from coco.api.models import Event
from coco.api.plugin import Plugin
from coco.api.recording import EventRecorder

#: Room for a streaming burst: assistant deltas multiply a turn's event count,
#: and a recorder that falls behind would fail the session it is auditing.
_CAPACITY = 1024


class TraceConfig(Section, frozen=True):
    """The ``trace`` section: the event recorder's file and switch.

    ``path`` names the JSONL file every bus event is appended to, one line
    each (default "" -- the recorder stays inert): ``~`` expands, a relative
    path walks from the working directory, the parent directories are created
    on setup, and the file is fixed for the life of the process -- no session
    id exists at setup, so a ``{session}`` placeholder is not substituted.
    ``enabled`` (default true) turns the recorder off when false, without
    deleting the path.
    """

    enabled: bool = True
    path: str = ""


class Trace(Plugin):
    """Records every event as one JSON line at ``trace.path``.

    The subscription is a wildcard, so the closed ``EventKind`` set is not
    repeated here: kinds added after this plugin ships are recorded too. The
    file is opened during setup and closed in teardown; a handler that runs
    after teardown has no stream to write to and returns. The file lifecycle
    is the shared ``EventRecorder`` from coco-api, the same one the journal
    uses.
    """

    config_spec = TraceConfig

    def __init__(self) -> None:
        self._path: Path | None = None
        self._recorder: EventRecorder | None = None

    async def setup(self, ctx: Context) -> None:
        """Open the configured file and subscribe to every event.

        An empty ``path`` leaves the plugin inert, as does ``enabled: false``.
        Any other failure to create or open the file is a setup failure: a
        trace that silently writes nowhere is worse than a loud
        misconfiguration.
        """
        cfg = ctx.config(TraceConfig)
        if not cfg.enabled or not cfg.path.strip():
            return
        self._path = Path(cfg.path.strip()).expanduser()
        self._recorder = EventRecorder(self._path)
        self._recorder.open()
        ctx.subscribe(self._record, capacity=_CAPACITY, name="trace")

    async def teardown(self) -> None:
        """Close the stream. Idempotent, so a setup failure and a normal
        shutdown can both reach it."""
        if self._recorder is not None:
            self._recorder.close()

    async def _record(self, event: Event) -> None:
        """One event as one line: handle, write, flush.

        ``detail`` is passed through unchanged -- the per-kind conventions are
        the producers', and an audit that reshapes them is no longer an audit.
        The timestamp is the recorder's own, taken when the line is written.
        The shared recorder drops a write that arrives after teardown.
        """
        recorder = self._recorder
        if recorder is None:
            return
        recorder.write(event)
