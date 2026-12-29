"""The history plugin: rings keyed on the sessions store's lifecycle events.

Driven through the real bus and context, like the trace tests: what is
checked is the wiring -- subscription, active-session tracking, keyed
persistence -- against the plugin's own file, plus the end-to-end chain from
the store's emissions to the plugin's rings.
"""

from pathlib import Path
from typing import Any, cast

import pytest

from coco.api.config import AppConfig
from coco.api.errors import ConfigError
from coco.api.history import PromptHistory
from coco.api.models import Event, Message, Session
from coco.api.sessions import Sessions
from coco.core.bus import EventBus
from coco.history import HISTORY_APPENDED, History
from coco.sessions import SESSION_BEGUN, SESSION_LOADED, SessionStore

from conftest import assembly, plan_of, real_ctx

pytestmark = pytest.mark.anyio


@pytest.fixture
def state_home(tmp_path, monkeypatch):
    """A relocated state home, so the plugin's store never reaches a real one."""
    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "state"


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    """A relocated data home; the sessions store's grant under it, keyed as
    ``plan_of`` keys the plugin."""
    monkeypatch.setenv("COCO_DATA_HOME", str(tmp_path / "data" / "coco"))
    return tmp_path / "data" / "coco" / "SessionStore" / "sessions"


#: The granted slot under the plugin's key -- ``plan_of`` keys a plugin by
#: its class name -- and the ring file inside it.
GRANT = Path("History") / "history"


def _plugin(ctx) -> History:
    return ctx.select(PromptHistory)


async def test_the_ring_keys_on_the_session_lifecycle(state_home):
    """A begun/loaded session names the ring: appends land under its id, a
    switch to another session empties it, switching back restores the ring."""
    events = [
        Event(kind=SESSION_BEGUN, detail={"id": "s1"}),
        Event(kind=SESSION_BEGUN, detail={"id": "s2"}),
        Event(kind=SESSION_LOADED, detail={"id": "s1"}),
    ]

    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        plugin = _plugin(ctx)
        ctx.emit(events[0])
        await bus.drain()
        plugin.append("a")
        plugin.append("a")  # adjacent dupe collapses
        plugin.append("b")
        assert plugin.current() == ["a", "b"]

        ctx.emit(events[1])
        await bus.drain()
        assert plugin.current() == []

        ctx.emit(events[2])
        await bus.drain()
        assert plugin.current() == ["a", "b"]

        ring_file = state_home / GRANT / "history.yaml"
        assert "s1" in ring_file.read_text(encoding="utf-8")
        await asm.rollback()


async def test_an_existing_history_file_carries_over(state_home):
    """The rings that predate the grant lived at the state home's own
    ``history.yaml``: the first setup moves that file into the granted
    directory, and the format and the keying are unchanged."""
    state_home.mkdir(parents=True)
    legacy = state_home / "history.yaml"
    legacy.write_text("s9:\n- older one\n- older two\n", encoding="utf-8")

    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s9"}))
        await bus.drain()
        assert _plugin(ctx).current() == ["older one", "older two"]
        await asm.rollback()

    granted = state_home / GRANT / "history.yaml"
    assert granted.read_text(encoding="utf-8") == "s9:\n- older one\n- older two\n"
    assert not legacy.exists(), "the file moved, it was not copied"


async def test_a_ring_written_since_the_grant_is_never_overwritten(state_home):
    """The move is once: a granted file that exists already is the ring file,
    and a legacy file still sitting beside it is left alone."""
    (state_home / GRANT).mkdir(parents=True)
    (state_home / GRANT / "history.yaml").write_text("s1:\n- newer\n", encoding="utf-8")
    (state_home / "history.yaml").write_text("s9:\n- older\n", encoding="utf-8")

    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()
        assert _plugin(ctx).current() == ["newer"]
        await asm.rollback()

    assert (state_home / "history.yaml").read_text(encoding="utf-8") == "s9:\n- older\n"


async def test_a_non_utf8_history_file_yields_an_empty_ring(state_home):
    """A history.yaml hand-saved in another encoding reads as no rings: the
    lifecycle events stay silent, and the next append rewrites a valid file."""
    (state_home / GRANT).mkdir(parents=True)
    (state_home / GRANT / "history.yaml").write_bytes(b"s1:\n- ok\n\xffjunk\n")

    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()
        assert _plugin(ctx).current() == []
        _plugin(ctx).append("recovered")
        await bus.drain()
        assert _plugin(ctx).current() == ["recovered"]
        await asm.rollback()

    assert "recovered" in (state_home / GRANT / "history.yaml").read_text(
        encoding="utf-8"
    )


async def test_the_rings_land_in_the_granted_slot(state_home):
    """The default file is the core's grant under the state home,
    ``<state home>/history/history/`` -- the plugin's key, the slot, the
    file -- and the core created the directory."""
    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        with ctx.installing("History"):
            assert ctx.store("history") == state_home / GRANT
        await asm.rollback()


async def test_the_caps_hold(state_home):
    """The ring keeps its last hundred lines; a pasted document is dropped."""
    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()
        plugin = _plugin(ctx)
        plugin.append("x" * 3000)
        for n in range(150):
            plugin.append(f"line {n}")
        assert plugin.current() == [f"line {n}" for n in range(50, 150)]
        await asm.rollback()


async def test_without_session_events_the_ring_stays_process_local(state_home):
    """No lifecycle seen, no file: the ring lives and dies with the process."""
    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        plugin = _plugin(ctx)
        plugin.append("in memory")
        assert plugin.current() == ["in memory"]
        assert not (state_home / GRANT / "history.yaml").exists()
        await asm.rollback()


async def test_the_append_lands_as_an_event(state_home):
    """The write is recorded under the plugin's own kind for the journalers."""
    seen: list[Event] = []
    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()

        async def record(event: Event) -> None:
            seen.append(event)

        with ctx.installing("recorder"):
            ctx.subscribe(record, name="recorder")
        plugin = _plugin(ctx)
        plugin.append("recorded")
        await bus.drain()
        appended = [e for e in seen if e.kind == HISTORY_APPENDED]
        assert appended and appended[-1].detail == {"session": "s1", "lines": "1"}
        await asm.rollback()


async def test_the_store_lifecycle_reaches_the_plugin(state_home, data_home):
    """The real chain: the store's begin/load emissions name the session, the
    plugin tracks it, and the ring keys accordingly -- with both kinds
    captured for the journalers."""
    seen: list[Event] = []

    async def record(event: Event) -> None:
        seen.append(event)

    bus = EventBus()
    async with assembly(plan_of(History, SessionStore), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        with ctx.installing("recorder"):
            ctx.subscribe(record, name="recorder")
        store = ctx.select(Sessions)
        plugin = _plugin(ctx)

        session = Session(id="cli")
        store.begin(session)
        session.append(Message.human("hello"))
        store.turn_done(session)
        session.append(Message.human("second"))
        store.turn_done(session)
        await bus.drain()
        plugin.append("ringed")

        loaded = store.load(session.id[:6])
        await bus.drain()
        assert loaded.id == session.id
        assert plugin.current() == ["ringed"]

        begun = [e for e in seen if e.kind == SESSION_BEGUN]
        loaded = [e for e in seen if e.kind == SESSION_LOADED]
        assert begun and begun[-1].detail == {"id": session.id}
        assert loaded and loaded[-1].detail == {"id": session.id}
        appended = [e for e in seen if e.kind == HISTORY_APPENDED]
        assert appended[-1].detail == {"session": session.id, "lines": "1"}
        await asm.rollback()


async def test_a_refusing_bus_never_blocks_the_store(state_home, data_home):
    """The store's emissions are best-effort: with the bus closed, try_emit
    drops the refusal and begin still lands its file."""
    bus = EventBus()
    async with assembly(plan_of(SessionStore), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        store = ctx.select(Sessions)
        # A bus-less context is the closest shape to a refusing bus: the
        # emission raises a contract violation and try_emit drops it.
        cast(Any, ctx)._bus = None

        session = Session(id="cli")
        store.begin(session)
        assert (data_home / f"{session.id}.jsonl").exists()
        await asm.rollback()


async def test_the_relocation_levers_move_the_file(state_home, tmp_path, monkeypatch):
    """COCO_STATE_HOME relocates the grant; an explicit COCO_CONFIG_HOME
    keeps the state home beside the configuration -- the same levers the
    core names, resolved through the grant rather than by the plugin."""
    monkeypatch.delenv("COCO_STATE_HOME", raising=False)
    config_home = tmp_path / "config"
    monkeypatch.setenv("COCO_CONFIG_HOME", str(config_home))

    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()
        _plugin(ctx).append("beside the config")
        assert (config_home / GRANT / "history.yaml").exists()
        await asm.rollback()

    monkeypatch.setenv("COCO_STATE_HOME", str(tmp_path / "state-elsewhere"))
    bus = EventBus()
    async with assembly(plan_of(History), bus=bus, config=AppConfig()) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()
        _plugin(ctx).append("in the state home")
        await asm.rollback()
    assert (tmp_path / "state-elsewhere" / GRANT / "history.yaml").exists()


async def test_the_path_field_relocates_the_file(state_home, tmp_path):
    """``path`` wins over every state-home lever: the rings land in the named
    file, parent directories created, and nothing lands at the default."""
    relocated = tmp_path / "elsewhere" / "rings.yaml"
    config = AppConfig(plugin_config={"History": {"path": str(relocated)}})

    bus = EventBus()
    async with assembly(plan_of(History, config=config), bus=bus, config=config) as (ctx, asm):
        await asm.setup_all()
        ctx.emit(Event(kind=SESSION_BEGUN, detail={"id": "s1"}))
        await bus.drain()
        _plugin(ctx).append("relocated")
        await asm.rollback()

    assert "s1" in relocated.read_text(encoding="utf-8")
    assert not (state_home / "history.yaml").exists()


def test_a_path_that_is_not_text_is_rejected(state_home):
    """The section converts through ``HistoryConfig`` before any setup: a
    non-text path is a configuration error naming the field, where the
    plugin used to coerce whatever it found."""
    junk = AppConfig(plugin_config={"History": {"path": 7}})

    with pytest.raises(ConfigError, match=r"\$\.path") as exc:
        real_ctx(History, config=junk)

    assert "plugin 'History' configuration failed validation" in str(exc.value)
