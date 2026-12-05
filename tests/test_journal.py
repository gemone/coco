"""The core journal: every bus event, one JSON line, when enabled.

Driven through ``run_session``, so what is checked is the wiring -- the
runtime-owned subscription starting before the plugins, the machine-global
default path, and the default-off silence.
"""

import json
from pathlib import Path

import pytest
from coco.api.config import AppConfig, CoreConfig, JournalConfig
from coco.api.models import Event, EventKind
from coco.runtime.app import run_session

pytestmark = pytest.mark.anyio


async def test_an_enabled_journal_records_every_event(tmp_path, monkeypatch):
    """One line per event with the bus fields and the producer's detail; the
    runtime's subscription starts before the plugins, so a drive-emitted
    event lands too."""
    path = tmp_path / "nested" / "events.jsonl"

    async def drive(ctx) -> None:
        ctx.emit(
            Event(
                kind=EventKind.TURN_FINISHED,
                detail={"reply": "done"},
            )
        )

    config = AppConfig(
        core=CoreConfig(journal=JournalConfig(enabled=True, path=str(path)))
    )
    await run_session(config=config, drive=drive)

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert set(lines[0]) == {"ts", "seq", "trace_id", "kind", "detail"}
    assert lines[0]["kind"] == "turn.finished"
    assert lines[0]["detail"] == {"reply": "done"}


async def test_the_journal_is_off_by_default(tmp_path, monkeypatch):
    """No core section, no file: an idle session journals nothing."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    async def drive(ctx) -> None:
        ctx.emit(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "done"}))

    await run_session(config=AppConfig(), drive=drive)

    assert not (tmp_path / "state" / "coco" / "events.jsonl").exists()
