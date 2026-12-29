"""The shared event recorder: the journal's and trace's one file lifecycle."""

import json
import os
import stat
from datetime import datetime

import pytest
from coco.api.models import Event, EventKind
from coco.api.recording import EventRecorder, event_line

POSIX_MODES = pytest.mark.skipif(
    os.name == "nt", reason="POSIX file modes are not meaningful on Windows"
)


def test_the_line_is_the_bus_fields_plus_the_write_time():
    """Key order is stable because both journalers emit exactly this; the
    detail is passed through unchanged."""
    event = Event(kind=EventKind.TOOL_FINISHED, seq=7, trace_id="t", detail={"tool": "read_file"})

    record = json.loads(event_line(event))

    assert list(record) == ["ts", "seq", "trace_id", "kind", "detail"]
    assert (record["seq"], record["trace_id"], record["kind"]) == (
        7,
        "t",
        "tool.finished",
    )
    assert record["detail"] == {"tool": "read_file"}
    assert datetime.fromisoformat(record["ts"]).tzinfo is not None, "ts must carry its UTC offset"


def test_a_missing_detail_is_null():
    record = json.loads(event_line(Event(kind=EventKind.TURN_STARTED)))
    assert record["detail"] is None


def test_a_lazy_recorder_opens_on_the_first_write(tmp_path):
    """The journal's contract: an idle recorder creates nothing; the first
    write creates the parent directories, appends the line, and flushes it so
    another reader sees it while the recorder is still open."""
    path = tmp_path / "nested" / "events.jsonl"
    recorder = EventRecorder(path, lazy=True)
    assert not path.exists()

    recorder.write(Event(kind=EventKind.TURN_STARTED, seq=1))

    assert path.exists()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1

    recorder.write(Event(kind=EventKind.TURN_FINISHED, seq=2))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    recorder.close()


def test_recorded_lines_are_lf_bytes_on_every_platform(tmp_path):
    """The recorder writes explicit LF, never the platform's CRLF translation."""
    path = tmp_path / "events.jsonl"
    recorder = EventRecorder(path, lazy=True)
    recorder.write(Event(kind=EventKind.TURN_STARTED, seq=1))
    recorder.write(Event(kind=EventKind.TURN_FINISHED, seq=2))
    recorder.close()

    data = path.read_bytes()
    assert b"\r" not in data
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 2


def test_an_owned_recorder_is_opened_by_its_owner(tmp_path):
    """The trace's contract: setup opens the file before any event arrives,
    and opening again while it is open neither truncates nor raises."""
    path = tmp_path / "nested" / "events.jsonl"
    recorder = EventRecorder(path)
    recorder.open()
    recorder.open()

    assert path.exists()
    recorder.write(Event(kind=EventKind.TURN_STARTED, seq=1))
    recorder.close()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_an_unopened_owned_recorder_writes_nothing(tmp_path):
    """Without its owner's open() an owned recorder stays inert, so a path
    that would have failed loudly at setup is never created at write time."""
    path = tmp_path / "events.jsonl"
    recorder = EventRecorder(path)

    recorder.write(Event(kind=EventKind.TURN_STARTED))

    assert not path.exists()
    recorder.close()


def test_close_is_idempotent_and_a_late_write_is_dropped(tmp_path):
    """Closing twice is a no-op, and a handler that straggles past teardown
    cannot resurrect the file."""
    path = tmp_path / "events.jsonl"
    recorder = EventRecorder(path, lazy=True)
    recorder.write(Event(kind=EventKind.TURN_STARTED, seq=1))

    recorder.close()
    recorder.close()
    recorder.write(Event(kind=EventKind.TURN_FINISHED, seq=2))

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [record["kind"] for record in records] == ["turn.started"]


def test_opening_after_close_raises(tmp_path):
    recorder = EventRecorder(tmp_path / "events.jsonl")
    recorder.open()
    recorder.close()

    with pytest.raises(RuntimeError):
        recorder.open()


@POSIX_MODES
def test_a_created_event_file_is_private(tmp_path):
    """Events carry conversation content: the file is created 0600 despite the
    umask, and a pre-existing group/world-readable file is tightened."""
    umask = os.umask(0o022)
    try:
        path = tmp_path / "events.jsonl"
        recorder = EventRecorder(path, lazy=True)
        recorder.write(Event(kind=EventKind.TURN_STARTED, seq=1))
        recorder.close()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

        path.chmod(0o644)
        recorder = EventRecorder(path)
        recorder.open()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        recorder.close()
    finally:
        os.umask(umask)
