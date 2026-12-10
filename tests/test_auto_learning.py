"""Auto-learning: source adapters, the record store, memory merging, and the
plugin's three doors (capture, distillation, history registration).

Every test runs against temporary roots; the real user's transcripts, shell
history and project tree are never read.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, ClassVar

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.errors import ConfigError, ProviderError
from coco.api.models import Event, Message, Provenance, Session
from coco.api.plugin import Plugin
from coco.api.provider import FacadePlugin, Model, ModelSpec
from coco.auto_learning import AutoLearning, memory, sources
from coco.auto_learning.sources import Record
from coco.auto_learning.store import Store
from coco.auto_learning.text import clip, folded, redact
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.core.resolve import solve
from conftest import TEST_PROFILE, entry

pytestmark = pytest.mark.anyio


# --- text hygiene ---------------------------------------------------------------


def test_credentials_are_redacted_before_anything_lands():
    text = (
        "key sk-abcdefghijklmnopqrstuvwxyz and ghp_abcdefghijklmnopqrstuvwxyz0123 "
        "Authorization: Bearer abcdefghijklmnop1234 password=hunter2hunter2"
    )

    cleaned = redact(text)

    assert "sk-" not in cleaned
    assert "ghp_" not in cleaned
    assert "hunter2" not in cleaned
    assert cleaned.count("[redacted]") >= 3


def test_private_key_blocks_are_redacted_whole():
    text = "before\n-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n-----END OPENSSH PRIVATE KEY-----\nafter"

    assert "abc" not in redact(text)
    assert "before" in redact(text)


def test_injected_scaffolding_is_recognized():
    assert sources.injected("<system-reminder>be nice</system-reminder>")
    assert sources.injected("<local-command-stdout>done</local-command-stdout>")
    assert not sources.injected("please fix the build")


def test_clip_and_fold():
    assert clip("abcdef", 5) == "abcd…"
    assert clip("abcdef", 0) == "abcdef"
    assert folded("  a\n\t b  ") == "a b"


def test_decision_shaped_reads_both_languages():
    assert sources.decision_shaped("以后统一用 uv 管理依赖")
    assert sources.decision_shaped("we never use pip here")
    assert not sources.decision_shaped("what does this function do?")


# --- the Claude source ----------------------------------------------------------


def _claude_dir(tmp_path: Path, cwd: Path) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(cwd))
    directory = tmp_path / "projects" / slug
    directory.mkdir(parents=True)
    return directory


def _claude_line(**entry_fields: Any) -> str:
    return json.dumps(entry_fields, ensure_ascii=False)


def test_the_claude_source_keeps_only_real_dialogue(tmp_path):
    cwd = tmp_path / "work"
    cwd.mkdir()
    directory = _claude_dir(tmp_path, cwd)
    transcript = directory / "s1.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _claude_line(
                    type="user",
                    message={"role": "user", "content": "以后统一用 uv"},
                    timestamp="2026-01-02T03:04:05Z",
                    cwd=str(cwd),
                    sessionId="s1",
                ),
                _claude_line(
                    type="assistant",
                    message={
                        "role": "assistant",
                        "content": [{"type": "text", "text": "understood"}],
                    },
                    timestamp="2026-01-02T03:04:06Z",
                    cwd=str(cwd),
                    sessionId="s1",
                ),
                _claude_line(
                    type="user",
                    isSidechain=True,
                    message={"role": "user", "content": "subagent chatter"},
                    cwd=str(cwd),
                ),
                _claude_line(
                    type="user",
                    message={
                        "role": "user",
                        "content": [{"type": "tool_result", "content": "tool output"}],
                    },
                    cwd=str(cwd),
                ),
                _claude_line(
                    type="user",
                    message={"role": "user", "content": "<system-reminder>noise"},
                    cwd=str(cwd),
                ),
                _claude_line(
                    type="user",
                    message={"role": "user", "content": "other tree"},
                    cwd="/elsewhere",
                ),
                _claude_line(type="summary", summary="meta"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records, cursors, problems = sources.claude_records(
        cwd, tmp_path / "projects", {}
    )

    assert [(r.role, r.text) for r in records] == [
        ("user", "以后统一用 uv"),
        ("assistant", "understood"),
    ]
    assert records[0].decision is True
    assert records[0].session == "s1"
    assert problems == []
    assert cursors[str(transcript)]["offset"] == transcript.stat().st_size

    again, _, _ = sources.claude_records(cwd, tmp_path / "projects", cursors)
    assert again == [], "the cursor consumed every line"


def test_the_claude_source_reads_only_the_appended_tail(tmp_path):
    cwd = tmp_path / "work"
    cwd.mkdir()
    directory = _claude_dir(tmp_path, cwd)
    transcript = directory / "s.jsonl"
    first = _claude_line(
        type="user",
        message={"role": "user", "content": "first"},
        cwd=str(cwd),
        sessionId="s",
    )
    transcript.write_text(first + "\n", encoding="utf-8")
    _, cursors, _ = sources.claude_records(cwd, tmp_path / "projects", {})
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(
            _claude_line(
                type="user",
                message={"role": "user", "content": "second"},
                cwd=str(cwd),
                sessionId="s",
            )
            + "\n"
        )

    records, _, _ = sources.claude_records(cwd, tmp_path / "projects", cursors)

    assert [r.text for r in records] == ["second"]


def test_a_half_written_tail_waits_for_its_newline(tmp_path):
    cwd = tmp_path / "work"
    cwd.mkdir()
    directory = _claude_dir(tmp_path, cwd)
    transcript = directory / "s.jsonl"
    line = _claude_line(
        type="user",
        message={"role": "user", "content": "hi"},
        cwd=str(cwd),
        sessionId="s",
    )
    transcript.write_text(line, encoding="utf-8")  # no newline yet

    records, cursors, _ = sources.claude_records(cwd, tmp_path / "projects", {})

    assert records == []
    assert cursors[str(transcript)]["offset"] == 0, "the partial line is not consumed"


# --- the OpenCode source --------------------------------------------------------


def _opencode_db(path: Path, rows: list[tuple[str, str, str, int, str]]) -> None:
    """Build the subset of OpenCode's schema the adapter reads."""
    con = sqlite3.connect(path)
    con.executescript(
        "create table session (id text, directory text);"
        "create table message (id text, session_id text, time_created integer, data text);"
        "create table part (id text, message_id text, session_id text, "
        "time_created integer, data text);"
    )
    for session, directory in {(r[0], r[1]) for r in rows}:
        con.execute("insert into session values (?, ?)", (session, directory))
    for session, _directory, message_id, created, role in rows:
        con.execute(
            "insert into message values (?, ?, ?, ?)",
            (message_id, session, created, json.dumps({"role": role})),
        )
        con.execute(
            "insert into part values (?, ?, ?, ?, ?)",
            (
                message_id + "p",
                message_id,
                session,
                created,
                json.dumps({"type": "text", "text": f"text {message_id}"}),
            ),
        )
        con.execute(
            "insert into part values (?, ?, ?, ?, ?)",
            (
                message_id + "r",
                message_id,
                session,
                created,
                json.dumps({"type": "reasoning", "text": "thinking"}),
            ),
        )
    con.commit()
    con.close()


def test_the_opencode_source_scopes_by_directory(tmp_path):
    cwd = tmp_path / "work"
    cwd.mkdir()
    db = tmp_path / "opencode.db"
    _opencode_db(
        db,
        [
            ("s1", str(cwd), "m1", 1_700_000_000_000, "user"),
            ("s1", str(cwd), "m2", 1_700_000_001_000, "assistant"),
            ("s2", "/elsewhere", "m3", 1_700_000_002_000, "user"),
        ],
    )

    records, cursors, problems = sources.opencode_records(cwd, db, {})

    assert [(r.session, r.role, r.text) for r in records] == [
        ("s1", "user", "text m1"),
        ("s1", "assistant", "text m2"),
    ]
    assert "thinking" not in {r.text for r in records}
    assert cursors == {"s1": 1_700_000_001_000}
    assert problems == []


def test_the_opencode_cursor_re_reads_a_short_tail(tmp_path):
    """The scan overlaps the cursor by a minute so a message whose parts land
    late is not skipped; the store's record ids dedupe the overlap."""
    cwd = tmp_path / "work"
    cwd.mkdir()
    db = tmp_path / "opencode.db"
    _opencode_db(db, [("s1", str(cwd), "m1", 1_700_000_000_000, "user")])
    _, cursors, _ = sources.opencode_records(cwd, db, {})
    con = sqlite3.connect(db)
    con.execute(
        "insert into message values (?, ?, ?, ?)",
        ("m2", "s1", 1_700_000_005_000, json.dumps({"role": "user"})),
    )
    con.execute(
        "insert into part values (?, ?, ?, ?, ?)",
        ("m2p", "m2", "s1", 1_700_000_005_000, json.dumps({"type": "text", "text": "new"})),
    )
    con.commit()
    con.close()

    records, _, _ = sources.opencode_records(cwd, db, cursors)

    assert [r.text for r in records] == ["text m1", "new"]


def test_a_missing_opencode_database_is_no_source(tmp_path):
    assert sources.opencode_records(tmp_path, tmp_path / "absent.db", {}) == ([], {}, [])


# --- the shell source -----------------------------------------------------------


def test_the_shell_source_parses_extended_history_and_redacts(tmp_path):
    history = tmp_path / "zsh_history"
    history.write_text(
        ": 1700000000:0;uv run pytest\n: 1700000001:0;curl -H 'Authorization: Bearer abcdefghijklmnop1234'\n",
        encoding="utf-8",
    )

    records, cursors, problems = sources.shell_records((history,), {})

    assert next(r.text for r in records) == "uv run pytest"
    assert records[0].ts == 1_700_000_000
    assert "abcdefghijklmnop" not in records[1].text
    assert records[0].role == "command"
    assert cursors[str(history)]["offset"] == history.stat().st_size
    assert problems == []


# --- the store ------------------------------------------------------------------


def _record(text: str = "use uv", *, session: str = "s", ts: float = 1.0) -> Record:
    return Record(source="session", session=session, role="user", text=text, ts=ts)


def test_the_store_appends_each_record_once(tmp_path):
    store = Store(tmp_path)
    store.load()

    assert store.append([_record(), _record()]) == 1, "identical records dedupe"
    assert store.append([_record()]) == 0, "the id is remembered across appends"

    restarted = Store(tmp_path)
    restarted.load()
    assert restarted.append([_record()]) == 0, "ids survive a restart"


def test_pending_stops_at_the_summary_cursor(tmp_path):
    store = Store(tmp_path)
    store.load()
    store.append([_record("a"), _record("b"), _record("c")])

    pending = store.pending(max_chars=10_000)
    assert [record.text for _, record in pending] == ["a", "b", "c"]
    store.advanced(pending[0][0])
    assert [record.text for _, record in store.pending(max_chars=10_000)] == ["b", "c"]


def test_the_record_cap_keeps_the_newest(tmp_path):
    store = Store(tmp_path, max_records=2)
    store.load()
    store.append([_record("a"), _record("b"), _record("c")])

    assert [line["text"] for line in store._lines()] == ["b", "c"]


# --- memory ---------------------------------------------------------------------


def test_merge_dedupes_and_orders_sections():
    text, added = memory.merge(
        "",
        {
            "decisions": ["Use uv, not pip.", "use uv not pip"],
            "facts": ["The store is .agents/coco"],
        },
        per_section=0,
        max_chars=0,
    )

    assert added == 2
    assert text.index("## decisions") < text.index("## facts")
    assert text.count("- Use uv, not pip") == 1


def test_merge_keeps_the_newest_notes_per_section():
    existing, _ = memory.merge(
        "", {"decisions": [f"d{i}" for i in range(5)]}, per_section=0, max_chars=0
    )
    text, added = memory.merge(
        existing, {"decisions": ["newest"]}, per_section=3, max_chars=0
    )

    assert added == 1
    bullets = memory.parse(text)["decisions"]
    assert bullets == ["d3", "d4", "newest"]


def test_the_whole_file_cap_drops_the_oldest_bullets():
    text, _ = memory.merge(
        "",
        {"decisions": ["a" * 40, "b" * 40], "facts": ["c" * 40]},
        per_section=0,
        max_chars=200,
    )

    assert len(text) <= 200
    assert "a" * 40 not in text, "the oldest bullet goes first"


def test_an_empty_memory_renders_nothing():
    assert memory.render({"decisions": []}) == ""
    assert memory.registration("", ".agents/coco", 100) == ""


def test_registration_and_update_frames():
    framed = memory.registration("# learned memory\n\n## decisions\n- x", ".agents/coco", 200)
    assert framed.startswith(memory.FRAME.format(root=".agents/coco"))
    update = memory.update(["use uv", "  "])
    assert update.startswith(memory.UPDATE_FRAME)
    assert update.endswith("- use uv")


# --- the plugin -----------------------------------------------------------------


class FakeModel(FacadePlugin):
    """A distillation double: records its calls and answers a fixed reply."""

    provides = ((Model, "fake"),)
    answer: ClassVar[str] = "## decisions\n- use uv"
    seen: ClassVar[list[list[Message]]] = []
    specs: ClassVar[list[ModelSpec]] = []
    failure: ClassVar[BaseException | None] = None

    async def complete(
        self,
        messages: list[Message],
        *,
        spec: ModelSpec,
        tools: Any = None,
        on_delta: Any = None,
    ) -> Message:
        type(self).seen.append(list(messages))
        type(self).specs.append(spec)
        failure = type(self).failure
        if failure is not None:
            raise failure
        return Message.agent(type(self).answer)


class Audit(Plugin):
    """Collects the bus events these tests assert on."""

    provides = ()
    events: ClassVar[list[Event]] = []

    async def setup(self, ctx: Context) -> None:
        async def handler(event: Event) -> None:
            type(self).events.append(event)

        ctx.subscribe(handler, name="audit")


def section(root: Path, **overrides: Any) -> dict[str, Any]:
    """An ``auto-learning`` section for a temporary root."""
    base: dict[str, Any] = {
        "root": str(root),
        "sources": [],
        "capture_session": False,
        "startup_delay_seconds": 0,
        "summarize": {
            "on_start": False,
            "model": "fake-1",
            "type": "fake",
            "min_interval_seconds": 0,
        },
    }
    summarize = overrides.pop("summarize", {})
    base.update(overrides)
    base["summarize"] = {**base["summarize"], **summarize}
    return base


@asynccontextmanager
async def running(
    root: Path, **overrides: Any
) -> AsyncGenerator[tuple[AutoLearning, Context, list[Event], EventBus]]:
    """Set the plugin up beside a fake model in a live task group.

    The suite-wide fixture disables auto-learning so other tests never touch
    the developer's real transcripts; this module is the one that tests it,
    so it lifts the lever for the duration.
    """
    previous = os.environ.pop("COCO_AUTO_LEARNING", None)
    app = AppConfig(
        plugin_config={"auto-learning": section(root, **overrides), "fake-model": {}}
    )
    found = {
        "auto-learning": entry("auto-learning", AutoLearning),
        "fake-model": entry("fake-model", FakeModel),
        "audit": entry("audit", Audit),
    }
    plan = solve(list(found), found, app, TEST_PROFILE)
    Audit.events = []
    FakeModel.seen, FakeModel.specs, FakeModel.failure = [], [], None
    async with anyio.create_task_group() as tg:
        bus = EventBus()
        ctx = RealContext(plan=plan, config=app, bus=bus, task_group=tg)
        try:
            async with bus:
                plugin = AutoLearning()
                with ctx.installing("fake-model"):
                    await FakeModel().setup(ctx)
                with ctx.installing("audit"):
                    await Audit().setup(ctx)
                with ctx.installing("auto-learning"):
                    await plugin.setup(ctx)
                yield plugin, ctx, Audit.events, bus
        finally:
            tg.cancel_scope.cancel()
            if previous is not None:
                os.environ["COCO_AUTO_LEARNING"] = previous


def _memory_dir(root: Path, text: str) -> None:
    root.mkdir(parents=True)
    (root / "memory.md").write_text(text, encoding="utf-8")


def store_of(plugin: AutoLearning) -> Store:
    """The store a set-up plugin owns; setup always assigns it."""
    assert plugin._store is not None
    return plugin._store


async def test_a_distillation_merges_notes_and_advances_the_cursor(tmp_path):
    root = tmp_path / ".agents" / "coco"
    async with running(root) as (plugin, _, events, bus):
        store_of(plugin).append([_record("以后统一用 uv")])
        report = await plugin._run_once(force=True)
        await bus.drain()

        assert report["notes"] == 1
        assert "## decisions" in (root / "memory.md").read_text(encoding="utf-8")
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        assert state["summarized_seq"] == 1
        assert store_of(plugin).pending(max_chars=10_000) == []
        assert FakeModel.specs[0].id == "fake-1"
        assert FakeModel.specs[0].system and "## decisions" in FakeModel.specs[0].system
        assert any(event.kind == "auto-learning.summarized" for event in events)


async def test_an_effort_rides_the_summarizer_call(tmp_path):
    root = tmp_path / "coco"
    async with running(root, summarize={"effort": "high"}) as (plugin, _, _, _):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert FakeModel.specs[0].params["reasoning_effort"] == "high"


async def test_a_failed_distillation_keeps_the_records_pending(tmp_path):
    root = tmp_path / "coco"
    async with running(root) as (plugin, _, events, bus):
        FakeModel.failure = ProviderError("boom")
        store_of(plugin).append([_record("use uv")])

        report = await plugin._guarded("test", force=False)
        await bus.drain()

        assert "boom" in str(report["problem"])
        assert store_of(plugin).pending(max_chars=10_000), "the cursor did not advance"
        assert any(event.kind == "auto-learning.failed" for event in events)


async def test_an_empty_distillation_reply_keeps_the_records_pending(tmp_path):
    """A reasoning-heavy model can spend the whole output budget and return no
    text. The pass is a failure -- the cursor stays and the records are
    retried -- rather than a silent NONE."""
    root = tmp_path / "coco"
    FakeModel.answer = ""
    try:
        async with running(root) as (plugin, _, events, bus):
            store_of(plugin).append([_record("use uv")])
            report = await plugin._guarded("test", force=False)
            await bus.drain()
    finally:
        FakeModel.answer = "## decisions\n- use uv"

    assert "no text" in str(report["problem"])
    assert store_of(plugin).pending(max_chars=10_000), "the cursor did not advance"
    assert not (root / "memory.md").exists()
    assert any(event.kind == "auto-learning.failed" for event in events)


async def test_a_none_reply_advances_without_writing_memory(tmp_path):
    root = tmp_path / "coco"
    FakeModel.answer = "NONE"
    try:
        async with running(root) as (plugin, _, _, _):
            store_of(plugin).append([_record("hello")])
            report = await plugin._run_once(force=True)
    finally:
        FakeModel.answer = "## decisions\n- use uv"

    assert report["notes"] == 0
    assert not (root / "memory.md").exists()
    assert store_of(plugin).pending(max_chars=10_000) == []


async def test_history_registers_the_memory_once(tmp_path):
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## decisions\n- use uv\n")
    async with running(root) as (plugin, _, _, _):
        session = Session(id="s1", messages=[Message.human("first")])

        [registered] = plugin.history_messages(session) or []

        assert registered.provenance is Provenance.AGENT
        assert registered.text.startswith(memory.FRAME.format(root=str(root)))
        assert "use uv" in registered.text
        session.messages.insert(0, registered)
        assert plugin.history_messages(session) is None, "the frame is in the ledger"


async def test_a_registered_decision_rides_the_next_turn(tmp_path):
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## facts\n- python 3.14\n")
    async with running(root) as (plugin, ctx, _, _):
        session = Session(id="s2", messages=[Message.human("first")])
        [registered] = plugin.history_messages(session) or []
        session.messages.insert(0, registered)
        command = next(c for c in plugin.commands() if c.name == "learn")
        answer = await command.run(ctx, "always run the gates before claiming green")

        assert "recorded" in str(answer)
        assert "always run the gates" in (root / "memory.md").read_text(encoding="utf-8")
        [update] = plugin.history_messages(session) or []
        assert update.text.startswith(memory.UPDATE_FRAME)
        assert "gates" in update.text
        assert plugin._pending == [], "the update is handed over once"


async def test_the_memory_command_shows_what_was_learned(tmp_path):
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## facts\n- python 3.14\n")
    async with running(root) as (plugin, ctx, _, _):
        command = next(c for c in plugin.commands() if c.name == "memory")

        answer = await command.run(ctx, "")

        assert "python 3.14" in str(answer)


async def test_an_unknown_source_is_a_configuration_error(tmp_path):
    app = AppConfig(plugin_config={"auto-learning": section(tmp_path, sources=["nope"])})
    found = {"auto-learning": entry("auto-learning", AutoLearning)}
    plan = solve(list(found), found, app, TEST_PROFILE)
    async with anyio.create_task_group() as tg:
        ctx = RealContext(plan=plan, config=app, task_group=tg)
        with (
            pytest.raises(ConfigError, match="unknown sources"),
            ctx.installing("auto-learning"),
        ):
            await AutoLearning().setup(ctx)
        tg.cancel_scope.cancel()


async def test_a_scan_reads_the_configured_sources(tmp_path, monkeypatch):
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    directory = _claude_dir(tmp_path, cwd)
    (directory / "s.jsonl").write_text(
        _claude_line(
            type="user",
            message={"role": "user", "content": "use uv"},
            cwd=str(cwd),
            sessionId="s",
        )
        + "\n",
        encoding="utf-8",
    )
    root = tmp_path / "coco"
    async with running(
        root,
        sources=["claude"],
        claude_dir=str(tmp_path / "projects"),
        summarize={"model": ""},
    ) as (plugin, _, _, _):
        report = await plugin._run_once(force=False)

        assert report["records"] == 1
        assert store_of(plugin).pending(max_chars=10_000)
        assert FakeModel.seen == [], "no model configured means capture only"


async def test_capture_records_only_human_messages(tmp_path):
    root = tmp_path / "coco"
    async with running(root, capture_session=True) as (plugin, _, _, _):
        session = Session(
            id="s1",
            messages=[
                Message.human("以后统一用 uv"),
                Message.agent("done"),
                Message.context("registered memory"),
            ],
        )

        plugin.history_messages(session)
        pending = store_of(plugin).pending(max_chars=10_000)

        assert [record.text for _, record in pending] == ["以后统一用 uv"]
        assert pending[0][1].decision is True
        plugin.history_messages(session)
        assert len(store_of(plugin).pending(max_chars=10_000)) == 1, (
            "the same message is not captured twice"
        )


async def test_capture_runs_even_when_registration_is_off(tmp_path):
    root = tmp_path / "coco"
    async with running(root, capture_session=True, register=False) as (plugin, _, _, _):
        session = Session(id="s1", messages=[Message.human("use uv")])

        assert plugin.history_messages(session) is None
        assert [record.text for _, record in store_of(plugin).pending(max_chars=10_000)] == [
            "use uv"
        ]


def test_a_late_opencode_part_is_recovered_on_the_next_scan(tmp_path):
    """A message row can precede its text parts. The cursor moves past it,
    but the scan re-reads a short overlap, so the text is not lost."""
    cwd = tmp_path / "work"
    cwd.mkdir()
    db = tmp_path / "opencode.db"
    _opencode_db(db, [("s1", str(cwd), "m1", 1_700_000_000_000, "user")])
    first, cursors, _ = sources.opencode_records(cwd, db, {})
    store = Store(tmp_path / "coco")
    store.load()
    store.append(first)
    con = sqlite3.connect(db)
    con.execute(
        "insert into message values (?, ?, ?, ?)",
        ("m2", "s1", 1_700_000_001_000, json.dumps({"role": "user"})),
    )
    con.commit()
    con.close()
    without_parts, cursors, _ = sources.opencode_records(cwd, db, cursors)
    store.append(without_parts)
    con = sqlite3.connect(db)
    con.execute(
        "insert into part values (?, ?, ?, ?, ?)",
        ("m2p", "m2", "s1", 1_700_000_001_000, json.dumps({"type": "text", "text": "late"})),
    )
    con.commit()
    con.close()
    late, _, _ = sources.opencode_records(cwd, db, cursors)
    store.append(late)

    assert [record.text for _, record in store.pending(max_chars=10_000)] == [
        "text m1",
        "late",
    ]


def test_a_rotated_shell_history_does_not_duplicate_commands(tmp_path):
    history = tmp_path / "bash_history"
    history.write_text("uv run pytest\ngit status\n", encoding="utf-8")
    records, cursors, _ = sources.shell_records((history,), {})
    store = Store(tmp_path / "coco")
    store.load()
    store.append(records)
    history.write_text("git status\n", encoding="utf-8")  # rotated shorter
    rotated, _, _ = sources.shell_records((history,), cursors)
    store.append(rotated)

    assert [record.text for _, record in store.pending(max_chars=10_000)] == [
        "uv run pytest",
        "git status",
    ]
