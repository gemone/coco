"""The session store: naming, persistence, loading, retention.

The wall clock is the store's only nondeterminism -- ``updated`` stamps come
straight out of it -- so these tests pin the clock instead of racing one. Ids
are uuid4 hex: opaque, so tests script ``uuid.uuid4`` where the shape would
otherwise matter and compare ids only for equality.
"""

import json
import re
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any

import pytest
import coco.sessions as sessions_module
from coco.api.config import AppConfig
from coco.api.models import Message, Session, ToolCall
from coco.api.sessions import Sessions
from coco.sessions import SessionStore
from coco.core.context import RealContext
from coco.core.resolve import solve
from msgspec.structs import replace
from platformdirs.unix import Unix

from conftest import entry

pytestmark = pytest.mark.anyio

_UPDATED = "%Y-%m-%d %H:%M:%S"

#: Captured before any fixture patches it: the fakes fall back to it for
#: formats they do not own, and falling back through the patch recurses.
_REAL_STRFTIME = time.strftime


def _stamp(moment: datetime) -> str:
    """The stamp by hand: ``datetime.strftime`` routes through ``time.strftime``
    on CPython, and the fake has replaced exactly that."""
    return (
        f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}"
        f" {moment.hour:02d}:{moment.minute:02d}:{moment.second:02d}"
    )


def _lines(path: Path) -> list[dict[str, Any]]:
    """The file's lines, decoded: what the store wrote, read back raw."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """No ``COCO_DATA_HOME`` leaking in from the developer's shell, and the
    platformdirs default parked on tmp: a test that forgets to opt in must not
    touch the developer's real store."""
    monkeypatch.delenv("COCO_DATA_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    """A relocated user data home: every user-scope store lands here."""
    home = tmp_path / "data"
    home.mkdir()
    monkeypatch.setenv("COCO_DATA_HOME", str(home))
    return home


@pytest.fixture
def frozen(monkeypatch):
    """Pins the store's clock: every write shares one ``updated`` stamp."""

    def fake(fmt: str, *args: object) -> str:
        if fmt == _UPDATED:
            return "2024-01-01 09:00:00"
        return _REAL_STRFTIME(fmt)

    monkeypatch.setattr(time, "strftime", fake)


@pytest.fixture
def steps(monkeypatch):
    """Steps the clock one minute per call: consecutive writes get distinct,
    ordered stamps, so ``updated`` ordering is observable without a sleep."""

    def fake(fmt: str, *args: object) -> str:
        if fmt == _UPDATED:
            moment = datetime(2024, 1, 1, 9, 0, tzinfo=UTC) + timedelta(
                minutes=next(_MINUTES)
            )
            return _stamp(moment)
        return _REAL_STRFTIME(fmt)

    monkeypatch.setattr(time, "strftime", fake)


_MINUTES = count()


async def store_for(config: Mapping[str, Any] | None = None) -> SessionStore:
    """A set-up ``SessionStore``: the plan knows the plugin under its real
    entry-point key, the config section is whatever the test passes."""
    found = {"sessions": entry("sessions", SessionStore)}
    plan = solve(list(found), found, AppConfig(), profile="sessions")
    ctx = RealContext(plan=plan, config=AppConfig(plugin_config={"sessions": dict(config or {})}))
    store = SessionStore()
    with ctx.installing("sessions"):
        await store.setup(ctx)
    return store


def write_session(store: SessionStore, session: Session) -> None:
    """Name and land one session, the way the drive does."""
    store.begin(session)
    session.append(Message.human(f"question {session.id}"))
    store.turn_done(session)


async def test_a_landing_folds_nothing_and_the_picker_folds_only_what_changed(data_home, monkeypatch):
    """The landing's retention pass lists the store; folding every session
    each turn makes a turn cost the whole store's bytes. The pass skips the
    session that just landed -- it is protected by construction -- and other
    sessions are memoized on size and mtime, so a landing folds nothing. The
    picker still re-folds the one file that changed, once."""
    store = await store_for()
    first = Session(id="cli")
    write_session(store, first)  # also warms the picker cache for `first`
    second = Session(id="cli")
    store.begin(second)
    second.append(Message.human("later question"))
    store.list_sessions()  # the picker has seen both: their summaries are cached

    folded: list[str] = []
    real = sessions_module._fold

    def counting(path):
        folded.append(path.name)
        return real(path)

    monkeypatch.setattr(sessions_module, "_fold", counting)
    store.turn_done(second)
    store.turn_done(second)
    assert folded == [], "a landing never folds a transcript"

    infos = {i.id: i for i in store.list_sessions()}
    assert folded == [f"{second.id}.jsonl"], "the picker folds the changed file once"
    assert infos[first.id].turns == 1
    assert infos[second.id].turns == 1, "the changed file's fresh count is visible"

    store.list_sessions()
    assert folded == [f"{second.id}.jsonl"], "an unchanged listing folds nothing again"


# --- naming -------------------------------------------------------------------


async def test_a_new_session_gets_a_uuid_and_a_resumed_one_keeps_its_id(data_home):
    """The placeholder id is the drive's, not the session's: ``begin`` names a
    new session with uuid4 hex and leaves a resumed one alone."""
    store = await store_for()

    new = Session(id="cli")
    store.begin(new)
    assert re.fullmatch(r"[0-9a-f]{32}", new.id)

    resumed = Session(id="20240101-090000")
    store.begin(resumed)
    assert resumed.id == "20240101-090000"


async def test_a_colliding_pick_regenerates_instead_of_sharing(data_home, monkeypatch):
    """Two chats whose naming picked the same id -- or whose pick already
    belongs to a file on disk -- still cannot share a file: the begin line is
    created exclusively, the loser's write raises ``FileExistsError``, and the
    pick regenerates a fresh id instead of overwriting the winner."""
    store = await store_for()
    collision = uuid.uuid4().hex
    fresh = uuid.uuid4().hex
    assert fresh != collision
    picks = iter([collision, fresh])
    monkeypatch.setattr(sessions_module.uuid, "uuid4", lambda: uuid.UUID(next(picks)))

    (data_home / "sessions").mkdir(parents=True)
    (data_home / "sessions" / f"{collision}.jsonl").write_text("")
    session = Session(id="cli")
    store.begin(session)

    assert session.id == fresh
    lines = _lines(data_home / "sessions" / f"{fresh}.jsonl")
    assert lines[0]["kind"] == "begin"
    assert lines[0]["id"] == fresh


async def test_begin_reserves_the_id_against_other_processes(data_home):
    """``begin`` writes a begin line the moment it names a session, so two
    chats in different processes regenerate instead of sharing one id. The
    begin line carries no messages, so listings skip the file until
    ``turn_done`` fills it in."""
    store = await store_for()
    session = Session(id="cli")
    store.begin(session)

    path = data_home / "sessions" / f"{session.id}.jsonl"
    assert path.exists(), "the id is reserved on disk"
    lines = _lines(path)
    assert lines[0]["seq"] == 0
    assert lines[0]["kind"] == "begin"
    assert lines[0]["id"] == session.id
    assert isinstance(lines[0]["created"], str)
    assert store.list_sessions() == (), "an empty reservation is not a session"
    assert store.latest() is None

    session.append(Message.human("now it is one"))
    store.turn_done(session)
    assert len(store.list_sessions()) == 1


# --- the transcript on disk -----------------------------------------------------


async def test_the_title_is_the_first_user_message_clipped(data_home):
    """The picker shows the first user message; one that runs long is clipped
    with an ellipsis. A session with no user text yet is ``(empty)``."""
    store = await store_for()

    empty = Session(id="cli")
    store.begin(empty)
    store.turn_done(empty)

    short = Session(id="cli")
    store.begin(short)
    short.append(Message.human("short question"))
    store.turn_done(short)

    long = Session(id="cli")
    store.begin(long)
    long.append(Message.human("x" * 60))
    store.turn_done(long)

    titles = {i.id: i.title for i in store.list_sessions()}
    assert titles[empty.id] == "(empty)"
    assert titles[short.id] == "short question"
    assert titles[long.id] == "x" * 40 + "…"


async def test_a_written_session_round_trips_through_load(data_home):
    """user / assistant-with-tool_calls / tool -- written and loaded back
    equals the original, provenance and tool data included: the file is the
    session, not a summary of it."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("hello"))
    session.append(
        Message.agent(
            "working",
            tool_calls=(ToolCall(id="c1", name="ls", arguments='{"path": "."}'),),
        )
    )
    session.append(Message.tool("c1", "file list"))
    store.turn_done(session)

    loaded = store.load(session.id)
    assert loaded.id == session.id
    assert list(loaded.messages) == list(session.messages)


async def test_load_takes_the_file_id_not_the_file_field(data_home):
    """The filename is the id: ``load`` names the session from the listing,
    and the begin line's ``id`` field is informational. Rename the file and
    the session loads under its new name."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    (data_home / "sessions" / f"{session.id}.jsonl").rename(
        data_home / "sessions" / "19990101-010101.jsonl"
    )
    loaded = store.load("19990101")
    assert loaded.id == "19990101-010101"


async def test_the_begin_line_pins_created_while_updated_stamps_each_turn(data_home, frozen):
    """``created`` is the begin line's stamp and never moves; ``updated`` is
    stamped per landing (pinned here, so both read the same)."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    path = data_home / "sessions" / f"{session.id}.jsonl"
    first = _lines(path)
    session.append(Message.agent("a reply"))
    store.turn_done(session)
    second = _lines(path)
    assert first[0] == second[0], "the begin line never moves"
    assert second[1]["updated"] == first[1]["updated"] == first[0]["created"]


async def test_a_torn_file_does_not_block_the_next_turn(data_home):
    """A previous file that does not parse is not a brick wall: the next
    landing appends past the junk, and the fold reads the good lines only."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    path = data_home / "sessions" / f"{session.id}.jsonl"
    path.write_text("::: not json :::\n", encoding="utf-8")
    session.append(Message.human("again"))
    store.turn_done(session)
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == ["again"]


async def test_the_listing_skips_a_corrupt_file(data_home):
    """One damaged file must not remove the others from the picker -- or from
    ``latest``: junk text and a decodable-but-not-a-transcript file are
    skipped."""
    store = await store_for()

    good = Session(id="cli")
    write_session(store, good)
    junk_dir = data_home / "sessions"
    (junk_dir / "19990101-000000.jsonl").write_text("---\n- [a, b")
    (junk_dir / "19990101-000100.jsonl").write_text(
        '{"seq":0,"kind":"note","updated":"2024-01-01 09:00:00"}\n'
    )
    (junk_dir / "notes.txt").write_text("not a session file")

    infos = store.list_sessions()
    assert [i.id for i in infos] == [good.id]
    newest = store.latest()
    assert newest is not None
    assert newest.id == good.id


async def test_the_listing_is_newest_first_and_latest_picks_the_top(data_home, steps):
    """``updated`` orders the picker: a later store writes a later stamp, and
    both the listing and ``latest`` agree on the order. ``turns`` counts the
    user messages -- the same number the loop names the turn by."""
    store = await store_for()

    first = Session(id="cli")
    write_session(store, first)
    second = Session(id="cli")
    write_session(store, second)

    infos = store.list_sessions()
    assert [i.id for i in infos] == [second.id, first.id]
    newest = store.latest()
    assert newest is not None
    assert newest.id == second.id
    assert infos[1].turns == 1


# --- retention ------------------------------------------------------------------


async def test_pruning_drops_the_oldest_beyond_keep(data_home, steps):
    """``keep=2``: three sessions, two files -- the oldest is gone and the
    current session is never a candidate. The clock steps per write, so the
    ``updated`` ordering the prune reads is chronological, no tiebreak
    involved."""
    store = await store_for({"keep": 2})

    ids = []
    for _ in range(3):
        session = Session(id="cli")
        write_session(store, session)
        ids.append(session.id)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.jsonl"))
    assert stems == sorted(ids[1:])


async def test_keep_one_keeps_only_the_current(data_home):
    """``keep=1``: every finished session but the current one goes; the
    current session is excluded before the cut, not saved by luck."""
    store = await store_for({"keep": 1})

    first = Session(id="cli")
    write_session(store, first)
    current = Session(id="cli")
    write_session(store, current)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.jsonl"))
    assert stems == [current.id]


async def test_keep_zero_keeps_everything(data_home):
    """``keep=0`` disables the pass entirely: nothing is ever dropped."""
    store = await store_for({"keep": 0})

    ids = []
    for _ in range(3):
        session = Session(id="cli")
        write_session(store, session)
        ids.append(session.id)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.jsonl"))
    assert stems == sorted(ids)


# --- the load side ----------------------------------------------------------------


async def test_an_ambiguous_prefix_names_the_candidates(data_home, monkeypatch):
    """A prefix matching several sessions is a question for the caller: the
    error lists what matched so the picker can ask. A prefix matching nothing
    says so. The ids are scripted uuid4 hex sharing a prefix -- random picks
    never collide on one."""
    store = await store_for()
    picks = iter(["cafe" + "0" * 28, "cafe" + "1" * 28])
    monkeypatch.setattr(sessions_module.uuid, "uuid4", lambda: uuid.UUID(next(picks)))

    write_session(store, Session(id="cli"))
    write_session(store, Session(id="cli"))

    with pytest.raises(ValueError, match="matches several"):
        store.load("cafe")

    with pytest.raises(ValueError, match="no session starts with"):
        store.load("beef")


def test_the_store_provides_the_capability_under_the_plugin_key():
    """``provides`` registers ``Sessions`` under ``sessions``: the profile
    lists the plugin by that name and ``ctx.select(Sessions)`` resolves
    through it."""
    assert SessionStore.provides == ((Sessions, "sessions"),)


# --- scope and relocation -----------------------------------------------------------


async def test_project_scope_writes_beside_the_working_tree(tmp_path, monkeypatch):
    """``location: project`` drops the store into ``.coco/sessions``, relative
    to the working tree: it travels with the repository and takes no override."""
    monkeypatch.chdir(tmp_path)
    store = await store_for({"location": "project"})

    session = Session(id="cli")
    write_session(store, session)

    stems = sorted(p.stem for p in (tmp_path / ".coco" / "sessions").glob("*.jsonl"))
    assert stems == [session.id]


async def test_an_unknown_location_falls_back_to_the_user_scope(data_home):
    """A config value outside the two names is not a crash: it lands in the
    default scope, same as omitting the key."""
    store = await store_for({"location": "mars"})

    session = Session(id="cli")
    write_session(store, session)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.jsonl"))
    assert stems == [session.id]


async def test_without_the_override_the_platform_names_the_directory(monkeypatch, tmp_path):
    """No ``COCO_DATA_HOME``: platformdirs decides -- pinned to the Unix
    resolver here so the assertion holds on every platform the suite runs on."""
    monkeypatch.setattr(sessions_module, "PlatformDirs", Unix)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert (tmp_path / "coco" / "sessions" / f"{session.id}.jsonl").is_file()


async def test_the_override_expanduser_tildes(data_home, tmp_path, monkeypatch):
    """``COCO_DATA_HOME=~/...`` resolves against the real home: a test can move
    ``$HOME`` instead of spelling an absolute path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("COCO_DATA_HOME", "~/relocated-data")
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert (tmp_path / "relocated-data" / "sessions" / f"{session.id}.jsonl").is_file()


# --- the JSONL fold ---------------------------------------------------------------


async def test_a_folded_conversation_lands_as_a_compact_line(data_home):
    """Handing ``turn_done`` a conversation no longer than what is already on
    disk is a fold: one compact line resets accumulation, later turns append
    after it, and a load reads the folded list as the whole history."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    session.append(Message.agent("reply"))
    store.turn_done(session)

    session.messages[:] = [session.messages[0]]
    store.turn_done(session)

    session.append(Message.human("after"))
    store.turn_done(session)

    lines = _lines(data_home / "sessions" / f"{session.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn", "compact", "turn"]
    assert [line["seq"] for line in lines] == [0, 1, 2, 3]
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == ["first", "after"]


async def test_a_restarted_store_appends_after_the_compact_line(data_home):
    """A fold survives the restart: a fresh store resumes the loaded session,
    and its landing is a turn line carrying only what the turn added -- the
    compact payload is not re-landed, and the whole file still folds to the
    conversation."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    session.append(Message.agent("reply"))
    store.turn_done(session)
    session.messages[:] = [session.messages[0]]
    store.turn_done(session)

    resumed = await store_for()
    loaded = resumed.load(session.id)
    loaded.append(Message.human("after"))
    resumed.turn_done(loaded)

    lines = _lines(data_home / "sessions" / f"{session.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn", "compact", "turn"]
    assert [line["seq"] for line in lines] == [0, 1, 2, 3]
    assert [m["content"] for m in lines[3]["messages"]] == ["after"]
    again = resumed.load(session.id)
    assert [m.content for m in again.messages] == ["first", "after"]


async def test_a_torn_tail_line_is_ignored(data_home):
    """A line torn mid-append is skipped on read, and the next landing
    terminates it and writes after it instead of concatenating onto it: the
    crash costs at most the turn it was landing."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    path = data_home / "sessions" / f"{session.id}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"seq":2,"kind":"turn","updated":"2024-01-01 09:00')

    assert [i.id for i in store.list_sessions()] == [session.id]
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == [f"question {session.id}"]

    session.append(Message.human("next"))
    store.turn_done(session)
    again = store.load(session.id)
    assert [m.content for m in again.messages] == [f"question {session.id}", "next"]


async def test_a_failed_append_leaves_its_turn_for_the_next_landing(data_home, monkeypatch):
    """An append that fails leaves the cursor where it was: the file keeps the
    landings before it, and the next ``turn_done`` re-lands everything the
    failed one was carrying, lost turn included."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    store.turn_done(session)
    path = data_home / "sessions" / f"{session.id}.jsonl"

    real = sessions_module._append
    failed = {"once": False}

    def fail_once(path: Path, line: dict[str, Any]) -> None:
        if not failed["once"]:
            failed["once"] = True
            raise OSError("disk full")
        real(path, line)

    monkeypatch.setattr(sessions_module, "_append", fail_once)

    session.append(Message.human("lost"))
    with pytest.raises(OSError):
        store.turn_done(session)
    assert len(_lines(path)) == 2, "the failed line never reached the file"
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == ["first"]

    session.append(Message.human("after"))
    store.turn_done(session)
    lines = _lines(path)
    assert len(lines) == 3
    assert lines[2]["seq"] == 2
    assert [m["content"] for m in lines[2]["messages"]] == ["lost", "after"]
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == ["first", "lost", "after"]


async def test_a_stamped_message_round_trips_through_load(data_home):
    """The drive's clock rides along: a stamped message lands as ``ts`` in the
    line and comes back with its ``timestamp``; an unstamped one comes back
    unstamped. Both compare equal to what went in, so the file is the session,
    not a summary of it."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(replace(Message.human("hello"), timestamp=1735689600.0))
    session.append(Message.agent("reply"))
    store.turn_done(session)

    lines = _lines(data_home / "sessions" / f"{session.id}.jsonl")
    landed = lines[1]["messages"]
    assert landed[0]["ts"] == 1735689600.0
    assert "ts" not in landed[1]

    loaded = store.load(session.id)
    assert list(loaded.messages) == list(session.messages)
    assert loaded.messages[0].timestamp == 1735689600.0


async def test_a_thinking_message_round_trips_through_load(data_home):
    """The model's thinking rides along like the stamp: a message carrying
    ``reasoning`` lands with a ``reasoning`` key and comes back with it; a
    message without one keeps the key out of the line, like ``ts``."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(replace(Message.agent("reply"), reasoning="pondering"))
    session.append(Message.human("plain"))
    store.turn_done(session)

    lines = _lines(data_home / "sessions" / f"{session.id}.jsonl")
    landed = lines[1]["messages"]
    assert landed[0]["reasoning"] == "pondering"
    assert "reasoning" not in landed[1], "no thinking, no key"

    loaded = store.load(session.id)
    assert list(loaded.messages) == list(session.messages)
    assert loaded.messages[0].reasoning == "pondering"
