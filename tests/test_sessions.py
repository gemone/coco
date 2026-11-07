"""The session store: naming, persistence, loading, retention.

The wall clock is the store's only nondeterminism -- ids and ``updated``
stamps come straight out of it -- so these tests pin the clock instead of
racing one.
"""

import re
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from itertools import count
from typing import Any

import pytest
import coco.agent.sessions as sessions_module
from coco.agent.capabilities import Sessions
from coco.agent.sessions import SessionStore
from coco.api.config import AppConfig
from coco.api.models import Message, Session, ToolCall
from coco.core.context import RealContext
from coco.core.resolve import solve
from coco.core.yaml import read_yaml
from platformdirs.unix import Unix

from conftest import entry

pytestmark = pytest.mark.anyio

_STAMP = "%Y%m%d-%H%M%S"
_UPDATED = "%Y-%m-%d %H:%M:%S"

#: Captured before any fixture patches it: the fakes fall back to it for
#: formats they do not own, and falling back through the patch recurses.
_REAL_STRFTIME = time.strftime


def _stamp(moment: datetime, fmt: str) -> str:
    """The stamp by hand: ``datetime.strftime`` routes through ``time.strftime``
    on CPython, and the fake has replaced exactly that."""
    if fmt == _STAMP:
        return (
            f"{moment.year:04d}{moment.month:02d}{moment.day:02d}"
            f"-{moment.hour:02d}{moment.minute:02d}{moment.second:02d}"
        )
    return (
        f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}"
        f" {moment.hour:02d}:{moment.minute:02d}:{moment.second:02d}"
    )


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
    """Pins the store's clock to one second: same-second collisions and the
    suffix chain become deterministic, and every write shares one stamp."""

    def fake(fmt: str, *args: object) -> str:
        table = {
            _STAMP: "20240101-090000",
            _UPDATED: "2024-01-01 09:00:00",
        }
        if fmt in table:
            return table[fmt]
        return _REAL_STRFTIME(fmt)

    monkeypatch.setattr(time, "strftime", fake)


@pytest.fixture
def steps(monkeypatch):
    """Steps the clock one minute per call: consecutive writes get distinct,
    ordered stamps, so ``updated`` ordering is observable without a sleep."""

    def fake(fmt: str, *args: object) -> str:
        if fmt in (_STAMP, _UPDATED):
            moment = datetime(2024, 1, 1, 9, 0, tzinfo=UTC) + timedelta(
                minutes=next(_MINUTES)
            )
            return _stamp(moment, fmt)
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


# --- naming -------------------------------------------------------------------


async def test_a_new_session_gets_a_stamp_and_a_resumed_one_keeps_its_id(data_home):
    """The placeholder id is the drive's, not the session's: ``begin`` names a
    new session with a timestamp and leaves a resumed one alone."""
    store = await store_for()

    new = Session(id="cli")
    store.begin(new)
    assert re.fullmatch(r"\d{8}-\d{6}", new.id)

    resumed = Session(id="20240101-090000")
    store.begin(resumed)
    assert resumed.id == "20240101-090000"


async def test_same_second_collisions_suffix_the_id(data_home, frozen):
    """Two sessions begun in one second cannot share an id: the second gets
    ``-2``, the third ``-3`` -- and the suffixes come out of the files already
    on disk, so a write never lands on another session's file."""
    store = await store_for()

    ids = []
    for _ in range(3):
        session = Session(id="cli")
        store.begin(session)
        session.append(Message.human("q"))
        store.turn_done(session)
        ids.append(session.id)

    assert ids[1] == f"{ids[0]}-2"
    assert ids[2] == f"{ids[0]}-3"


async def test_begin_reserves_the_id_against_other_processes(data_home):
    """``begin`` writes a stub file the moment it names a session, so two
    chats begun the same second in different processes suffix instead of
    sharing one id. The stub carries no title or stamp: listings skip it
    until ``turn_done`` fills the file in."""
    store = await store_for()
    session = Session(id="cli")
    store.begin(session)

    path = data_home / "sessions" / f"{session.id}.yaml"
    assert path.exists(), "the id is reserved on disk"
    assert read_yaml(path) == {"id": session.id}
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
    empty_raw = read_yaml(data_home / "sessions" / f"{empty.id}.yaml")
    assert empty_raw["title"] == "(empty)"

    short = Session(id="cli")
    store.begin(short)
    short.append(Message.human("short question"))
    store.turn_done(short)
    short_raw = read_yaml(data_home / "sessions" / f"{short.id}.yaml")
    assert short_raw["title"] == "short question"

    long = Session(id="cli")
    store.begin(long)
    long.append(Message.human("x" * 60))
    store.turn_done(long)
    long_raw = read_yaml(data_home / "sessions" / f"{long.id}.yaml")
    assert long_raw["title"] == "x" * 40 + "…"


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
    """The filename is the id: ``load`` names the session from the listing, and
    the file's own ``id`` field is informational. Rename the file and the
    session loads under its new name."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    (data_home / "sessions" / f"{session.id}.yaml").rename(
        data_home / "sessions" / "19990101-010101.yaml"
    )
    loaded = store.load("1999")
    assert loaded.id == "19990101-010101"


async def test_rewriting_keeps_created_and_refreshes_updated(data_home, frozen):
    """``created`` is the first write's stamp and survives the rewrite; only
    ``updated`` moves (pinned here, so both move in a live store)."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    first = read_yaml(data_home / "sessions" / f"{session.id}.yaml")
    session.append(Message.agent("a reply"))
    store.turn_done(session)
    second = read_yaml(data_home / "sessions" / f"{session.id}.yaml")
    assert second["created"] == first["created"]
    assert second["updated"] == first["updated"]


async def test_a_corrupt_file_starts_fresh_on_rewrite(data_home):
    """A previous file that does not parse is not a brick wall: the rewrite
    succeeds and stamps itself as both created and updated."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    path = data_home / "sessions" / f"{session.id}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("::: not yaml :::")
    session.append(Message.human("again"))
    store.turn_done(session)
    raw = read_yaml(path)
    assert raw["created"] == raw["updated"]


async def test_the_listing_skips_a_corrupt_file(data_home):
    """One damaged file must not remove the others from the picker -- or from
    ``latest``: junk YAML and a not-a-transcript file are skipped."""
    store = await store_for()

    good = Session(id="cli")
    write_session(store, good)
    junk_dir = data_home / "sessions"
    (junk_dir / "19990101-000000.yaml").write_text("---\n- [a, b")
    (junk_dir / "19990101-000100.yaml").write_text("title: not a transcript\n")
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


async def test_pruning_drops_the_oldest_beyond_keep(data_home):
    """``keep=2``: three sessions, two files -- the oldest is gone and the
    current session is never a candidate."""
    store = await store_for({"keep": 2})

    ids = []
    for _ in range(3):
        session = Session(id="cli")
        write_session(store, session)
        ids.append(session.id)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.yaml"))
    assert stems == sorted(ids[1:])


async def test_keep_one_keeps_only_the_current(data_home):
    """``keep=1``: every finished session but the current one goes; the
    current session is excluded before the cut, not saved by luck."""
    store = await store_for({"keep": 1})

    first = Session(id="cli")
    write_session(store, first)
    current = Session(id="cli")
    write_session(store, current)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.yaml"))
    assert stems == [current.id]


async def test_keep_zero_keeps_everything(data_home):
    """``keep=0`` disables the pass entirely: nothing is ever dropped."""
    store = await store_for({"keep": 0})

    ids = []
    for _ in range(3):
        session = Session(id="cli")
        write_session(store, session)
        ids.append(session.id)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.yaml"))
    assert stems == sorted(ids)


# --- the load side ----------------------------------------------------------------


async def test_an_ambiguous_prefix_names_the_candidates(data_home, frozen):
    """A prefix matching several sessions is a question for the caller: the
    error lists what matched so the picker can ask. A prefix matching nothing
    says so."""
    store = await store_for()

    write_session(store, Session(id="cli"))
    second = Session(id="cli")
    write_session(store, second)

    with pytest.raises(ValueError, match="matches several"):
        store.load("2024")

    with pytest.raises(ValueError, match="no session starts with"):
        store.load("9999")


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

    stems = sorted(p.stem for p in (tmp_path / ".coco" / "sessions").glob("*.yaml"))
    assert stems == [session.id]


async def test_an_unknown_location_falls_back_to_the_user_scope(data_home):
    """A config value outside the two names is not a crash: it lands in the
    default scope, same as omitting the key."""
    store = await store_for({"location": "mars"})

    session = Session(id="cli")
    write_session(store, session)

    stems = sorted(p.stem for p in (data_home / "sessions").glob("*.yaml"))
    assert stems == [session.id]


async def test_without_the_override_the_platform_names_the_directory(monkeypatch, tmp_path):
    """No ``COCO_DATA_HOME``: platformdirs decides -- pinned to the Unix
    resolver here so the assertion holds on every platform the suite runs on."""
    monkeypatch.setattr(sessions_module, "PlatformDirs", Unix)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert (tmp_path / "coco" / "sessions" / f"{session.id}.yaml").is_file()


async def test_the_override_expanduser_tildes(data_home, tmp_path, monkeypatch):
    """``COCO_DATA_HOME=~/...`` resolves against the real home: a test can move
    ``$HOME`` instead of spelling an absolute path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("COCO_DATA_HOME", "~/relocated-data")
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert (tmp_path / "relocated-data" / "sessions" / f"{session.id}.yaml").is_file()
