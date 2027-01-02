"""Auto-learning: the record store, the memory merge, and the plugin's doors.

Every test runs against a temporary root; the developer's project tree, real
transcripts and credentials are never touched. Capture writes only the
operator's own messages, so the plugin's sources are its own sessions.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import anyio
import pytest
from coco.api.config import AppConfig
from coco.api.context import Context
from coco.api.errors import ProviderError
from coco.api.models import Event, Message, Provenance, Session
from coco.api.plugin import Plugin
from coco.api.provider import FacadePlugin, Model, ModelSpec
from coco.auto_learning import AutoLearning, memory
from coco.auto_learning.records import Record, decision_shaped
from coco.auto_learning.store import Store
from coco.auto_learning.text import clip, folded, injected, redact
from coco.core.bus import EventBus
from coco.core.context import RealContext
from coco.core.resolve import solve
from conftest import TEST_PROFILE, entry

pytestmark = pytest.mark.anyio


# --- text hygiene ---------------------------------------------------------------


def test_credentials_are_redacted_before_a_record_lands():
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
    assert injected("<system-reminder>be nice</system-reminder>")
    assert injected("<local-command-stdout>done</local-command-stdout>")
    assert not injected("please fix the build")


def test_clip_and_fold():
    assert clip("abcdef", 5) == "abcd…"
    assert clip("abcdef", 0) == "abcdef"
    assert folded("  a\n\t b  ") == "a b"


def test_decision_shaped_reads_both_languages():
    assert decision_shaped("以后统一用 uv 管理依赖")
    assert decision_shaped("we never use pip here")
    assert not decision_shaped("what does this function do?")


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


def test_store_keeps_one_managed_gitignore_block(tmp_path):
    store = Store(tmp_path)
    store.load()

    data = (tmp_path / ".gitignore").read_bytes()
    assert data == (
        b"# >>> coco auto-learning managed >>>\n*\n"
        b"# <<< coco auto-learning managed <<<\n"
    )
    assert data.count(b"# >>> coco auto-learning managed >>>") == 1
    assert data.count(b"# <<< coco auto-learning managed <<<") == 1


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
    data = store.records_path.read_bytes()
    assert b"\r" not in data, "records.jsonl stays LF-only on every platform"
    assert data.count(b"\n") == 2


def test_appended_record_bytes_are_lf_only(tmp_path):
    """Appends write explicit LF, never the platform's CRLF translation."""
    store = Store(tmp_path)
    store.load()
    store.append([_record("a"), _record("b")])

    data = store.records_path.read_bytes()
    assert b"\r" not in data
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 2


def test_a_torn_multibyte_line_is_skipped_and_later_records_survive(tmp_path):
    """A tail cut inside a UTF-8 character does not break load, pending or the
    next append: the torn line stays isolated on its own unreadable line."""
    store = Store(tmp_path)
    store.load()
    store.append([_record("first"), _record("café", ts=2.0)])
    raw = store.records_path.read_bytes()
    cut = raw.index(b"\xc3") + 1
    store.records_path.write_bytes(raw[:cut])

    store.append([_record("next", ts=3.0)])
    data = store.records_path.read_bytes()
    assert b"\r" not in data, "records.jsonl stays LF-only on every platform"
    lines = data.split(b"\n")
    assert lines[0] + b"\n" == raw[: raw.index(b"\n") + 1]
    assert lines[1] == raw[raw.index(b"\n") + 1 : cut]
    assert json.loads(lines[2].decode("utf-8"))["text"] == "next"
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 3

    restarted = Store(tmp_path)
    restarted.load()
    assert [
        record.text for _, record in restarted.pending(max_chars=10_000)
    ] == ["first", "next"]


def test_the_record_cap_folds_around_a_torn_multibyte_line(tmp_path):
    """Crossing max_records rewrites the file from the decodable lines, so a
    torn line is dropped instead of blocking the fold."""
    store = Store(tmp_path, max_records=3)
    store.load()
    store.append([_record("first"), _record("café", ts=2.0)])
    raw = store.records_path.read_bytes()
    store.records_path.write_bytes(raw[: raw.index(b"\xc3") + 1])

    assert store.append([_record("after", ts=3.0), _record("tail", ts=4.0)]) == 2
    assert [line["text"] for line in store._lines()] == ["first", "after", "tail"]
    data = store.records_path.read_bytes()
    assert b"\r" not in data
    assert data.count(b"\n") == 3

    restarted = Store(tmp_path, max_records=3)
    restarted.load()
    assert [record.text for _, record in restarted.pending(max_chars=10_000)] == [
        "first",
        "after",
        "tail",
    ]


def test_a_failed_append_leaves_the_store_state_consistent_and_retries(tmp_path):
    store = Store(tmp_path)
    store.load()
    store.append([_record("first")])
    saved = store.records_path.read_bytes()
    store.records_path.unlink()
    store.records_path.mkdir()
    ids, seq, count = set(store._ids), store._seq, store._count

    with pytest.raises(OSError):
        store.append([_record("second")])

    assert store._ids == ids
    assert store._seq == seq
    assert store._count == count
    assert store.pending(max_chars=10_000) == []

    store.records_path.rmdir()
    store.records_path.write_bytes(saved)
    assert store.append([_record("second")]) == 1
    assert [(number, record.text) for number, record in store.pending(max_chars=10_000)] == [
        (1, "first"),
        (2, "second"),
    ]
    assert store._seq == 3
    assert store._count == 2


def test_a_failed_fold_write_leaves_the_store_state_consistent(tmp_path, monkeypatch):
    store = Store(tmp_path, max_records=1)
    store.load()
    store.append([_record("first")])
    ids, seq, count = set(store._ids), store._seq, store._count

    def fail(path: Path, data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("coco.auto_learning.store.atomic_write_bytes", fail)
    with pytest.raises(OSError):
        store.append([_record("second")])

    assert store._ids == ids
    assert store._seq == seq
    assert store._count == count
    assert [line["text"] for line in store._lines()] == ["first"]

    monkeypatch.undo()
    assert store.append([_record("second")]) == 1
    assert [(number, record.text) for number, record in store.pending(max_chars=10_000)] == [
        (seq, "second"),
    ]


@pytest.mark.posix_only
def test_the_store_directory_and_records_are_private(tmp_path):
    """Learned records carry conversation content: under the usual umask the
    store directory lands 0700 and records.jsonl lands 0600; a pre-existing
    wider file and directory are tightened on the next write."""
    previous = os.umask(0o022)
    try:
        root = tmp_path / "fresh"
        store = Store(root)
        store.load()
        assert stat.S_IMODE(root.stat().st_mode) == 0o700

        store.append([_record("secret")])
        assert stat.S_IMODE(store.records_path.stat().st_mode) == 0o600

        store.records_path.chmod(0o644)
        store.root.chmod(0o755)
        store.append([_record("more", ts=2.0)])
        assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
        assert stat.S_IMODE(store.records_path.stat().st_mode) == 0o600
    finally:
        os.umask(previous)


@pytest.mark.posix_only
def test_the_record_cap_rewrite_keeps_records_private(tmp_path):
    """Crossing max_records rewrites records.jsonl; the rewritten file and the
    store directory stay 0600/0700, and a pre-existing wider mode is tightened."""
    previous = os.umask(0o022)
    try:
        store = Store(tmp_path, max_records=1)
        store.load()
        store.append([_record("first")])
        assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
        assert stat.S_IMODE(store.records_path.stat().st_mode) == 0o600

        store.records_path.chmod(0o644)
        store.root.chmod(0o755)
        store.append([_record("second", ts=2.0)])
        assert [line["text"] for line in store._lines()] == ["second"]
        assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
        assert stat.S_IMODE(store.records_path.stat().st_mode) == 0o600
    finally:
        os.umask(previous)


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
    assert memory.parse(text)["decisions"] == ["d3", "d4", "newest"]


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
    root: Path, *, project_root: Path | None = None, **overrides: Any
) -> AsyncGenerator[tuple[AutoLearning, Context, list[Event], EventBus]]:
    """Set the plugin up beside a fake model in a live task group.

    The suite-wide fixture disables auto-learning so other tests never touch
    the working tree; this module lifts the lever for the duration.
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
    if project_root is not None:
        plan = replace(plan, root=project_root)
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


async def test_an_unreadable_gitignore_does_not_fail_setup(tmp_path, monkeypatch):
    root = tmp_path / "coco"
    root.mkdir(parents=True)
    gitignore = root / ".gitignore"
    gitignore.write_bytes(b"mine.txt\n")
    original = Path.read_bytes

    def read_bytes(path: Path) -> bytes:
        if path == gitignore:
            raise PermissionError("denied")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    async with running(root) as (plugin, _, _, _):
        assert store_of(plugin).root == root
    monkeypatch.undo()

    assert gitignore.read_bytes() == b"mine.txt\n"


async def test_a_non_utf8_memory_does_not_fail_setup(tmp_path):
    """A memory.md hand-saved in another encoding reads as no memory: setup
    succeeds and the file is left untouched for the user to repair."""
    root = tmp_path / "coco"
    root.mkdir(parents=True)
    raw = b"# learned memory\n\n## decisions\n- use uv\xff\n"
    (root / "memory.md").write_bytes(raw)
    async with running(root) as (plugin, _, _, _):
        assert plugin._memory == ""
    assert (root / "memory.md").read_bytes() == raw


async def test_a_distillation_merges_captured_records_and_advances_the_cursor(tmp_path):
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


async def test_a_relative_root_and_prompt_follow_the_assembly_root(
    tmp_path, monkeypatch
):
    """A relative configured root resolves under the assembly root, not the
    process cwd, and the distillation prompt is labelled with that root."""
    work = tmp_path / "work"
    project = tmp_path / "project"
    work.mkdir()
    project.mkdir()
    monkeypatch.chdir(work)
    expected = (project / ".agents" / "coco").resolve()

    async with running(Path(".agents/coco"), project_root=project) as (
        plugin,
        _,
        _,
        _,
    ):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert store_of(plugin).root == expected
        assert (expected / "memory.md").read_text(encoding="utf-8").startswith(
            "# learned memory"
        )
        assert not (work / ".agents").exists()
        prompt = FakeModel.seen[0][0].text
        assert f"# Project\n{project.resolve()}\n" in prompt
        assert str(work.resolve()) not in prompt


async def test_an_absolute_root_stays_as_written(tmp_path, monkeypatch):
    """An absolute configured root is used as written even when the assembly
    root is elsewhere."""
    root = tmp_path / "coco"
    project = tmp_path / "project"
    project.mkdir()
    async with running(root, project_root=project) as (plugin, _, _, _):
        assert store_of(plugin).root == root.resolve()
        assert not (project / ".agents").exists()


async def test_an_effort_rides_the_summarizer_call(tmp_path):
    root = tmp_path / "coco"
    async with running(root, summarize={"effort": "high"}) as (plugin, _, _, _):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert FakeModel.specs[0].params["reasoning_effort"] == "high"


async def test_summarizer_params_carry_either_output_cap_key(tmp_path):
    """``summarize.params`` naming ``max_output_tokens`` is capped under that
    key with no ``max_tokens`` added; ``max_tokens`` and the default stay."""
    async with running(
        tmp_path / "r1", summarize={"params": {"max_output_tokens": 16384}}
    ) as (plugin, _, _, _):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert FakeModel.specs[0].params["max_output_tokens"] == 2_400
        assert "max_tokens" not in FakeModel.specs[0].params

    async with running(
        tmp_path / "r2", summarize={"params": {"max_output_tokens": 1024}}
    ) as (plugin, _, _, _):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert FakeModel.specs[0].params["max_output_tokens"] == 1024
        assert "max_tokens" not in FakeModel.specs[0].params

    async with running(
        tmp_path / "r3", summarize={"params": {"max_tokens": 16384}}
    ) as (plugin, _, _, _):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert FakeModel.specs[0].params["max_tokens"] == 2_400
        assert "max_output_tokens" not in FakeModel.specs[0].params

    async with running(tmp_path / "r4") as (plugin, _, _, _):
        store_of(plugin).append([_record("use uv")])
        await plugin._run_once(force=True)

        assert FakeModel.specs[0].params["max_tokens"] == 2_400
        assert "max_output_tokens" not in FakeModel.specs[0].params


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
        async with running(root) as (plugin, _, _, _):
            store_of(plugin).append([_record("use uv")])
            report = await plugin._guarded("test", force=False)
    finally:
        FakeModel.answer = "## decisions\n- use uv"

    assert "no text" in str(report["problem"])
    assert store_of(plugin).pending(max_chars=10_000), "the cursor did not advance"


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
        session.messages.append(registered)
        assert plugin.history_messages(session) is None, "the frame is in the ledger"


async def test_a_registered_decision_rides_the_next_turn(tmp_path):
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## facts\n- python 3.14\n")
    async with running(root) as (plugin, ctx, _, _):
        session = Session(id="s2", messages=[Message.human("first")])
        await ctx.set_resource_session(session.id)
        [registered] = plugin.history_messages(session) or []
        session.messages.append(registered)
        command = next(c for c in plugin.commands() if c.name == "learn")
        answer = await command.run(ctx, "always run the gates before claiming green")

        assert "recorded" in str(answer)
        assert "always run the gates" in (root / "memory.md").read_text(encoding="utf-8")
        [update] = plugin.history_messages(session) or []
        assert update.text.startswith(memory.UPDATE_FRAME)
        assert "gates" in update.text
        assert plugin._pending == {}, "the update is handed over once"


async def test_a_decision_stays_with_the_session_that_recorded_it(tmp_path):
    """A decision recorded in session A is not drained by session B's next
    turn; it stays pending until session A asks, then arrives once."""
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## facts\n- python 3.14\n")
    async with running(root) as (plugin, ctx, _, _):
        first = Session(id="session-a", messages=[Message.human("first")])
        second = Session(id="session-b", messages=[Message.human("second")])
        for session in (first, second):
            [registered] = plugin.history_messages(session) or []
            session.messages.append(registered)
        await ctx.set_resource_session(first.id)
        command = next(c for c in plugin.commands() if c.name == "learn")
        answer = await command.run(ctx, "always run the gates before claiming green")
        assert "recorded" in str(answer)

        assert plugin.history_messages(second) is None, (
            "another session must not drain the recording session's decision"
        )
        assert plugin._pending[first.id] == ["always run the gates before claiming green"]

        [update] = plugin.history_messages(first) or []
        assert update.text.startswith(memory.UPDATE_FRAME)
        assert "gates" in update.text
        assert plugin._pending == {}, "the update is handed over once"
        assert plugin.history_messages(first) is None
        assert plugin.history_messages(second) is None


async def test_a_decision_recorded_without_an_active_session_stays_queued(tmp_path):
    """With no active session the decision queues under the empty key, which
    no named session drains."""
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## facts\n- python 3.14\n")
    async with running(root) as (plugin, ctx, _, _):
        session = Session(id="session-a", messages=[Message.human("first")])
        [registered] = plugin.history_messages(session) or []
        session.messages.append(registered)
        command = next(c for c in plugin.commands() if c.name == "learn")
        answer = await command.run(ctx, "always run the gates before claiming green")
        assert "recorded" in str(answer)

        assert plugin.history_messages(session) is None
        assert plugin._pending[""] == ["always run the gates before claiming green"]


async def test_the_memory_command_shows_what_was_learned(tmp_path):
    root = tmp_path / "coco"
    _memory_dir(root, "# learned memory\n\n## facts\n- python 3.14\n")
    async with running(root) as (plugin, ctx, _, _):
        command = next(c for c in plugin.commands() if c.name == "memory")

        answer = await command.run(ctx, "")

        assert "python 3.14" in str(answer)


async def test_learn_reports_when_nothing_is_pending(tmp_path):
    root = tmp_path / "coco"
    async with running(root) as (plugin, ctx, _, _):
        answer = await plugin.commands()[0].run(ctx, "")

        assert "nothing to learn yet" in str(answer)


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


async def test_capture_retries_a_failed_append_on_the_next_turn(tmp_path, monkeypatch):
    root = tmp_path / "coco"
    async with running(root, capture_session=True) as (plugin, _, events, bus):
        store = store_of(plugin)
        original = store.append
        calls: list[list[Record]] = []

        def flaky(records: list[Record]) -> int:
            calls.append(list(records))
            if len(calls) == 1:
                raise OSError("disk full")
            return original(records)

        monkeypatch.setattr(store, "append", flaky)
        session = Session(id="s1", messages=[Message.human("use uv")])

        plugin.history_messages(session)
        await bus.drain()

        assert len(calls) == 1
        assert plugin._seen_users == set()
        assert store.pending(max_chars=10_000) == []
        assert any(event.kind == "auto-learning.failed" for event in events)

        plugin.history_messages(session)
        await bus.drain()

        assert len(calls) == 2
        assert [record.text for _, record in store.pending(max_chars=10_000)] == ["use uv"]
        assert len(plugin._seen_users) == 1


async def test_capture_runs_even_when_registration_is_off(tmp_path):
    root = tmp_path / "coco"
    async with running(root, capture_session=True, register=False) as (plugin, _, _, _):
        session = Session(id="s1", messages=[Message.human("use uv")])

        assert plugin.history_messages(session) is None
        assert [record.text for _, record in store_of(plugin).pending(max_chars=10_000)] == [
            "use uv"
        ]
