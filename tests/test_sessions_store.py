"""The session store: naming, persistence, loading, retention.

The wall clock is the store's only nondeterminism -- ``updated`` stamps come
straight out of it -- so these tests pin the clock instead of racing one. Ids
are uuid4 hex: opaque, so tests script ``uuid.uuid4`` where the shape would
otherwise matter and compare ids only for equality.
"""

import base64
import hashlib
import json
import os
import re
import stat
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path
from typing import Any

import pytest
import coco.sessions as sessions_module
from coco.core import paths
from coco.api.config import AppConfig
from coco.api.errors import CocoError, ConfigError
from coco.api.models import (
    ImagePart,
    Message,
    Session,
    TextPart,
    ToolCall,
    estimate_message_tokens,
    estimate_prompt_tokens,
)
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


def _external_turn(path: Path, content: str) -> None:
    """Append one turn line behind the store's back."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "seq": 2,
                    "kind": "turn",
                    "updated": "2099-01-01 00:00:00",
                    "messages": [
                        {"role": "user", "provenance": "human", "content": content}
                    ],
                }
            )
            + "\n"
        )


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """No ``COCO_DATA_HOME`` leaking in from the developer's shell, and the
    platformdirs default parked on tmp: a test that forgets to opt in must not
    touch the developer's real store."""
    monkeypatch.delenv("COCO_DATA_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))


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
    app = AppConfig(plugin_config={"sessions": dict(config or {})})
    plan = solve(list(found), found, app, profile="sessions")
    ctx = RealContext(plan=plan, config=app)
    store = SessionStore()
    with ctx.installing("sessions"):
        await store.setup(ctx)
    return store


def store_dir(data_home: Path) -> Path:
    """The user-scope store's directory: the core's grant,
    ``<data home>/<plugin key>/<slot>/`` -- the key and the slot are both
    ``sessions``."""
    return data_home / "sessions" / "sessions"


def write_session(store: SessionStore, session: Session) -> None:
    """Name and land one session, the way the drive does."""
    store.begin(session)
    session.append(Message.human(f"question {session.id}"))
    store.turn_done(session)


async def test_a_landing_updates_its_summary_without_folding(data_home, monkeypatch):
    """Landing a turn updates that session's cached summary in place, so the
    listing that the resource sync runs after every landing costs no fold --
    not for the file that just changed, and not for the unchanged ones."""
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
    assert folded == [], "the listing answers the changed file from its updated summary"
    assert infos[first.id].turns == 1
    assert infos[second.id].turns == 1, "the changed file's fresh count is visible"

    store.list_sessions()
    assert folded == [], "an unchanged listing folds nothing again"


async def test_an_incremental_summary_matches_a_full_fold(data_home, steps):
    """Every field the listing shows -- title, updated, turns, project, cwd
    and model -- matches what a fresh fold of the landed file produces."""
    store = await store_for()
    session = Session(id="cli", project="/w/proj", cwd="/w/proj/sub", model="local/fast")
    store.begin(session)
    session.append(Message.human("first question"))
    session.append(Message.agent("reply"))
    store.turn_done(session)
    session.append(Message.human("second question"))
    store.turn_done(session)

    incremental = {i.id: i for i in store.list_sessions()}
    session.model = "local/slow"
    store.turn_done(session)
    incremental = {i.id: i for i in store.list_sessions()}

    fresh = await store_for()
    assert incremental == {i.id: i for i in fresh.list_sessions()}

    session.messages[:] = [Message.human("folded question")]
    store.turn_done(session, compact=True)
    incremental = {i.id: i for i in store.list_sessions()}
    fresh = await store_for()
    assert incremental == {i.id: i for i in fresh.list_sessions()}


async def test_a_registered_context_message_is_neither_title_nor_turn(data_home):
    """A framework-registered memory frame or compaction summary is a
    user-role message with agent provenance: the picker keeps the operator's
    first human message as the title, counts only human turns, and a compact
    landing's summary agrees with a fresh store reading the file."""
    store = await store_for()
    session = Session(id="cli")
    store.begin(session)
    session.messages.insert(0, Message.context("# project memory\n- always run pytest with -q"))
    session.append(Message.human("Please refactor the parser module"))
    session.append(Message.agent("Done."))
    store.turn_done(session)

    [info] = store.list_sessions()
    assert info.title == "Please refactor the parser module"
    assert info.turns == 1

    session.messages[:] = [Message.context("[conversation summary]\nThe user refactors…")]
    session.append(Message.human("Please refactor the parser module"))
    store.turn_done(session, compact=True)
    incremental = {i.id: i for i in store.list_sessions()}
    fresh = await store_for()
    assert incremental == {i.id: i for i in fresh.list_sessions()}
    [info] = incremental.values()
    assert info.title == "Please refactor the parser module"
    assert info.turns == 1


async def test_a_landing_without_a_prior_listing_still_populates_the_summary(data_home, monkeypatch):
    """The first listing after a turn folds nothing even when no cache entry
    existed before the landing: ``turn_done`` computes the summary itself."""
    store = await store_for()
    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first question"))
    store.turn_done(session)

    folded: list[str] = []
    real = sessions_module._fold

    def counting(path):
        folded.append(path.name)
        return real(path)

    monkeypatch.setattr(sessions_module, "_fold", counting)
    [info] = store.list_sessions()
    assert folded == []
    assert info.title == "first question"
    assert info.turns == 1


async def test_an_external_edit_still_invalidates_the_summary(data_home):
    """A transcript changed behind the store's back mismatches its cached
    signature, so the next listing folds it again and shows the new turn."""
    store = await store_for()
    session = Session(id="cli")
    write_session(store, session)
    assert store.list_sessions()[0].turns == 1

    _external_turn(store_dir(data_home) / f"{session.id}.jsonl", "outside")

    [info] = store.list_sessions()
    assert info.updated == "2099-01-01 00:00:00"
    assert info.turns == 2


async def test_landings_after_an_external_edit_keep_folding(data_home):
    """Two landings before any listing after an external edit must not let the
    second overwrite the cache from stale in-memory messages: the listing
    still reports the externally written turn."""
    store = await store_for()
    session = Session(id="cli")
    write_session(store, session)
    _external_turn(store_dir(data_home) / f"{session.id}.jsonl", "outside")

    session.append(Message.human("second"))
    store.turn_done(session)
    session.append(Message.human("third"))
    store.turn_done(session)

    [info] = store.list_sessions()
    assert info.turns == 4


async def test_a_listing_between_drifted_landings_keeps_the_external_turn(data_home):
    """A resource sync listing between two drifted landings folds the external
    turn, and the next landing keeps it rather than rebuilding the summary
    from the stale in-memory session."""
    store = await store_for()
    session = Session(id="cli")
    write_session(store, session)
    _external_turn(store_dir(data_home) / f"{session.id}.jsonl", "outside")

    session.append(Message.human("second"))
    store.turn_done(session)
    assert store.list_sessions()[0].turns == 3

    session.append(Message.human("third"))
    store.turn_done(session)

    [info] = store.list_sessions()
    assert info.turns == 4


async def test_an_external_title_edit_survives_later_landings(data_home):
    """An externally appended title line stays the listing title across
    subsequent landings, even though the in-memory session never saw it."""
    store = await store_for()
    session = Session(id="cli")
    write_session(store, session)
    path = store_dir(data_home) / f"{session.id}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "title", "title": "outside title"}) + "\n")

    session.append(Message.human("second"))
    store.turn_done(session)
    [info] = store.list_sessions()
    assert info.title == "outside title"
    assert info.turns == 2

    session.append(Message.human("third"))
    store.turn_done(session)
    [info] = store.list_sessions()
    assert info.title == "outside title"
    assert info.turns == 3


async def test_a_rename_cleared_cache_still_detects_an_external_edit(data_home):
    """A rename pops the cached summary; an external edit arriving before the
    next landing is still detected, so the landing does not hide it."""
    store = await store_for()
    session = Session(id="cli")
    write_session(store, session)
    store.rename(session.id, "renamed")
    _external_turn(store_dir(data_home) / f"{session.id}.jsonl", "outside")

    session.append(Message.human("second"))
    store.turn_done(session)

    [info] = store.list_sessions()
    assert info.title == "renamed"
    assert info.turns == 3


async def test_a_rename_refreshes_and_survives_the_next_landing(data_home, monkeypatch):
    """A rename invalidates the summary and its title override survives the
    next incremental landing without folding the transcript."""
    store = await store_for()
    session = Session(id="cli")
    write_session(store, session)
    store.rename(session.id, "chosen title")
    assert store.list_sessions()[0].title == "chosen title"

    folded: list[str] = []
    real = sessions_module._fold

    def counting(path):
        folded.append(path.name)
        return real(path)

    monkeypatch.setattr(sessions_module, "_fold", counting)
    store.rename(session.id, "second title")
    session.append(Message.human("follow-up"))
    store.turn_done(session)

    [info] = store.list_sessions()
    assert folded == []
    assert info.title == "second title"
    assert info.turns == 2


async def test_pruning_still_drops_the_oldest_with_incremental_summaries(data_home, steps):
    """``keep=2``: the oldest session is pruned and gone from the listing,
    while the surviving summaries reflect their own landed turns."""
    store = await store_for({"keep": 2})
    sessions = []
    for index in range(3):
        session = Session(id="cli")
        store.begin(session)
        session.append(Message.human(f"question {index}"))
        store.turn_done(session)
        sessions.append(session)

    infos = store.list_sessions()
    assert [i.id for i in infos] == [sessions[2].id, sessions[1].id]
    assert [i.title for i in infos] == ["question 2", "question 1"]
    assert all(i.turns == 1 for i in infos)
    assert not (store_dir(data_home) / f"{sessions[0].id}.jsonl").exists()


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

    (store_dir(data_home) / f"{collision}.jsonl").write_text("")
    session = Session(id="cli")
    store.begin(session)

    assert session.id == fresh
    lines = _lines(store_dir(data_home) / f"{fresh}.jsonl")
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

    path = store_dir(data_home) / f"{session.id}.jsonl"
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


async def test_a_begin_only_reservation_loads_by_its_exact_id(data_home):
    """The resource ``new`` action reserves a session with a begin line only:
    listings skip it (no ``updated`` stamp), but ``load`` of its exact id must
    return the empty reservation instead of reporting no such session --
    otherwise the front's ``/sessions <id>`` switch fails and the reservation
    is unreachable."""
    store = await store_for()

    reserved = store.begin_new()
    assert store.list_sessions() == ()  # begin-only: no updated stamp

    loaded = store.load(reserved)
    assert loaded.id == reserved
    assert list(loaded.messages) == []

    with pytest.raises(ValueError, match="no session starts with"):
        store.load("does-not-exist")


async def test_a_sessions_model_round_trips_and_follows_its_conversation(data_home):
    """The conversation's selected model lands on its lines, folds into the
    listing and load, updates in place with a metadata landing, and travels
    with a fork."""
    store = await store_for()

    session = Session(id="cli", model="local/fast")
    store.begin(session)
    session.append(Message.human("hello"))
    store.turn_done(session)
    path = store_dir(data_home) / f"{session.id}.jsonl"
    lines = _lines(path)
    assert lines[0]["model"] == "local/fast"
    assert lines[1]["model"] == "local/fast"
    assert store.load(session.id).model == "local/fast"
    assert store.list_sessions()[0].model == "local/fast"

    session.model = "local/slow"
    store.turn_done(session)
    assert store.load(session.id).model == "local/slow"
    assert store.list_sessions()[0].model == "local/slow"

    forked = store.fork(session)
    assert forked.model == "local/slow"
    assert store.load(forked.id).model == "local/slow"


async def test_a_legacy_session_without_a_model_loads_with_no_selection(data_home):
    """Transcripts written before model metadata fold with an empty model,
    leaving the host free to apply its own fallback."""
    store = await store_for()
    path = store_dir(data_home) / "legacy.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seq": 0, "kind": "begin", "id": "legacy", "created": "2024-01-01 09:00:00"})
        + "\n"
        + json.dumps(
            {
                "seq": 1,
                "kind": "turn",
                "updated": "2024-01-01 09:01:00",
                "messages": [{"role": "user", "content": "legacy question"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert store.load("legacy").model == ""
    assert store.list_sessions()[0].model == ""


async def test_load_takes_the_file_id_not_the_file_field(data_home):
    """The filename is the id: ``load`` names the session from the listing,
    and the begin line's ``id`` field is informational. Rename the file and
    the session loads under its new name."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    (store_dir(data_home) / f"{session.id}.jsonl").rename(
        store_dir(data_home) / "19990101-010101.jsonl"
    )
    loaded = store.load("19990101")
    assert loaded.id == "19990101-010101"


async def test_the_begin_line_pins_created_while_updated_stamps_each_turn(data_home, frozen):
    """``created`` is the begin line's stamp and never moves; ``updated`` is
    stamped per landing (pinned here, so both read the same)."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    path = store_dir(data_home) / f"{session.id}.jsonl"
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
    path = store_dir(data_home) / f"{session.id}.jsonl"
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
    junk_dir = store_dir(data_home)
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

    stems = sorted(p.stem for p in (store_dir(data_home)).glob("*.jsonl"))
    assert stems == sorted(ids[1:])


async def test_keep_one_keeps_only_the_current(data_home):
    """``keep=1``: every finished session but the current one goes; the
    current session is excluded before the cut, not saved by luck."""
    store = await store_for({"keep": 1})

    first = Session(id="cli")
    write_session(store, first)
    current = Session(id="cli")
    write_session(store, current)

    stems = sorted(p.stem for p in (store_dir(data_home)).glob("*.jsonl"))
    assert stems == [current.id]


async def test_keep_zero_keeps_everything(data_home):
    """``keep=0`` disables the pass entirely: nothing is ever dropped."""
    store = await store_for({"keep": 0})

    ids = []
    for _ in range(3):
        session = Session(id="cli")
        write_session(store, session)
        ids.append(session.id)

    stems = sorted(p.stem for p in (store_dir(data_home)).glob("*.jsonl"))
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


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ({"location": "mars"}, "$.location"),
        ({"keep": -1}, "$.keep"),
        ({"keep": "many"}, "$.keep"),
    ],
    ids=["unknown-location", "negative-keep", "keep-as-word"],
)
async def test_a_value_the_spec_refuses_is_a_configuration_error(section: dict, field: str):
    """The section converts through ``SessionsConfig`` before any setup: a
    location outside the two names or a keep that is not a non-negative
    number names the plugin and the field -- where the store used to fall
    back to the user scope, or to an unguarded ``int()``."""
    with pytest.raises(ConfigError) as exc:
        await store_for(section)

    assert "plugin 'sessions' configuration failed validation" in str(exc.value)
    assert field in str(exc.value)


async def test_a_numeric_string_keep_converts(data_home):
    """``keep: "1"`` lands in the int field, as in every declared section:
    the quoted value prunes exactly like the bare one."""
    store = await store_for({"keep": "1"})

    first = Session(id="cli")
    write_session(store, first)
    current = Session(id="cli")
    write_session(store, current)

    stems = sorted(p.stem for p in (store_dir(data_home)).glob("*.jsonl"))
    assert stems == [current.id]


async def test_the_store_lands_in_the_granted_slot(data_home):
    """The user scope is the core's grant, ``<data home>/<plugin key>/<slot>/``
    -- the key and the slot are both ``sessions`` -- and the core created the
    directory: the store computes no address of its own."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert store._dir == data_home / "sessions" / "sessions"
    assert store._dir.is_dir()
    assert (store_dir(data_home) / f"{session.id}.jsonl").is_file()
    assert not (data_home / "sessions" / f"{session.id}.jsonl").exists()


@pytest.mark.posix_only
async def test_without_the_override_the_platform_names_the_directory(monkeypatch, tmp_path):
    """No ``COCO_DATA_HOME``: platformdirs decides -- pinned to the Unix
    resolver here so the assertion holds on every platform the suite runs on."""
    monkeypatch.setattr(paths, "PlatformDirs", Unix)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert (tmp_path / "coco" / "sessions" / "sessions" / f"{session.id}.jsonl").is_file()


async def test_the_override_expanduser_tildes(data_home, tmp_path, monkeypatch):
    """``COCO_DATA_HOME=~/...`` resolves against the real home: a test can move
    ``$HOME`` instead of spelling an absolute path."""
    import os as _os
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path)) if _os.name == "nt" else None
    monkeypatch.setenv("COCO_DATA_HOME", "~/relocated-data")
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    assert (tmp_path / "relocated-data" / "sessions" / "sessions" / f"{session.id}.jsonl").is_file()


async def test_a_store_that_predates_the_grant_carries_over(data_home):
    """Before the grant the store wrote one level up, straight into
    ``<data home>/sessions/``: on setup those transcripts, their reasoning
    sidecars and the assets tree move into the grant -- moved, not copied --
    and the listing, the load and the reasoning reader see them there."""
    legacy = data_home / "sessions"
    legacy.mkdir(parents=True)
    (legacy / "seed01.jsonl").write_text(
        json.dumps({"seq": 0, "kind": "begin", "id": "seed01", "created": "2024-01-01 09:00:00"}) + "\n"
        + json.dumps({"seq": 1, "kind": "turn", "updated": "2024-01-01 09:01:00",
                      "messages": [{"role": "user", "provenance": "human", "content": "older question"}]}) + "\n",
        encoding="utf-8",
    )
    (legacy / "seed01.reasoning.jsonl").write_text(
        json.dumps({"seq": 1, "ts": 1.0, "call": "0", "text": "older thinking"}) + "\n", encoding="utf-8"
    )
    (legacy / "assets" / "seed01").mkdir(parents=True)
    asset = legacy / "assets" / "seed01" / f"{hashlib.sha256(b'x').hexdigest()}.png"
    asset.write_bytes(b"x")
    (legacy / "notes.txt").write_text("not a session file", encoding="utf-8")

    store = await store_for()

    granted = store_dir(data_home)
    assert (granted / "seed01.jsonl").is_file()
    assert not (legacy / "seed01.jsonl").exists()
    assert (granted / "seed01.reasoning.jsonl").is_file()
    assert (granted / "assets" / "seed01" / asset.name).is_file()
    assert not (legacy / "assets").exists(), "the emptied tree left with its files"
    assert (legacy / "notes.txt").is_file(), "nothing that is not the store's moves"
    [info] = store.list_sessions()
    assert info.id == "seed01"
    assert store.load("seed01").messages[0].text == "older question"
    assert store.reasoning("seed01") == [{"seq": 1, "ts": 1.0, "call": "0", "text": "older thinking"}]


async def test_a_session_in_the_grant_is_never_overwritten(data_home):
    """The move is per file and never replaces: a legacy file whose name
    already exists in the grant -- a session the older process still had open
    -- stays where it is, and the granted copy is what loads."""
    legacy = data_home / "sessions"
    granted = store_dir(data_home)
    granted.mkdir(parents=True)
    for directory in (legacy, granted):
        (directory / "seed01.jsonl").write_text(
            json.dumps({"seq": 0, "kind": "begin", "id": "seed01", "created": "2024-01-01 09:00:00"}) + "\n"
            + json.dumps({"seq": 1, "kind": "turn", "updated": "2024-01-01 09:01:00",
                          "messages": [{"role": "user", "provenance": "human",
                                        "content": "newer" if directory == granted else "older"}]}) + "\n",
            encoding="utf-8",
        )

    store = await store_for()

    assert store.load("seed01").messages[0].text == "newer"
    assert (legacy / "seed01.jsonl").is_file()


def test_a_store_before_setup_has_no_directory():
    """The grant is setup's to give: a store nothing has set up refuses to
    land a turn rather than writing into a directory of its own."""
    with pytest.raises(RuntimeError, match="before its setup"):
        SessionStore().turn_done(Session(id="cli", messages=[Message.human("hi")]))


# --- the JSONL fold ---------------------------------------------------------------


async def test_a_folded_conversation_lands_as_a_compact_line(data_home):
    """Declaring the landing a fold writes one compact line: the payload
    resets accumulation, later turns append after it, and a load reads the
    folded list as the whole history."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    session.append(Message.agent("reply"))
    store.turn_done(session)

    session.messages[:] = [session.messages[0]]
    store.turn_done(session, compact=True)

    session.append(Message.human("after"))
    store.turn_done(session)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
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
    store.turn_done(session, compact=True)

    resumed = await store_for()
    loaded = resumed.load(session.id)
    loaded.append(Message.human("after"))
    resumed.turn_done(loaded)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn", "compact", "turn"]
    assert [line["seq"] for line in lines] == [0, 1, 2, 3]
    assert [m["content"] for m in lines[3]["messages"]] == ["after"]
    again = resumed.load(session.id)
    assert [m.content for m in again.messages] == ["first", "after"]


async def test_a_declared_fold_lands_compact_even_when_no_shorter(data_home):
    """A rewritten list as long as what is already on disk lands as a compact
    line when the caller declares the fold, and a load reads it once."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    session.append(Message.agent("reply"))
    store.turn_done(session)

    session.messages[:] = [Message.human("rewritten"), Message.agent("summary")]
    store.turn_done(session, compact=True)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn", "compact"]
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == ["rewritten", "summary"]


async def test_a_shortened_list_lands_compact_even_undeclared(data_home):
    """A list shorter than the disk cursor without ``compact=True`` can only
    be a rewrite, so it lands compact as a fallback: the cursor resets and the
    next turn appends only what it added instead of replaying the list."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    session.append(Message.agent("reply"))
    session.append(Message.human("third"))
    store.turn_done(session)

    session.messages[:] = [session.messages[0]]
    store.turn_done(session)
    session.append(Message.human("after"))
    store.turn_done(session)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    assert [line["kind"] for line in lines] == ["begin", "turn", "compact", "turn"]
    assert [m["content"] for m in lines[3]["messages"]] == ["after"], "the cursor did not replay"
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == ["first", "after"]


async def test_a_torn_tail_line_is_ignored(data_home):
    """A line torn mid-append is skipped on read, and the next landing
    terminates it and writes after it instead of concatenating onto it: the
    crash costs at most the turn it was landing."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)
    path = store_dir(data_home) / f"{session.id}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"seq":2,"kind":"turn","updated":"2024-01-01 09:00')

    assert [i.id for i in store.list_sessions()] == [session.id]
    loaded = store.load(session.id)
    assert [m.content for m in loaded.messages] == [f"question {session.id}"]

    session.append(Message.human("next"))
    store.turn_done(session)
    again = store.load(session.id)
    assert [m.content for m in again.messages] == [f"question {session.id}", "next"]


async def test_a_line_torn_inside_a_utf8_character_is_skipped(data_home):
    """A torn line that cuts a multi-byte UTF-8 character is skipped like any
    other torn line: the valid messages before it still fold, the picker keeps
    the other sessions, and landing a new turn on another session succeeds."""
    store = await store_for()

    damaged = Session(id="cli")
    write_session(store, damaged)
    damaged.append(Message.human("done ✓"))
    store.turn_done(damaged)
    path = store_dir(data_home) / f"{damaged.id}.jsonl"
    torn = json.dumps(
        {
            "seq": 2,
            "kind": "turn",
            "updated": "2024-01-01 09:00:00",
            "messages": [
                {"role": "assistant", "provenance": "agent", "content": "done ✓"}
            ],
        },
        ensure_ascii=False,
    ).encode()
    path.write_bytes(path.read_bytes() + torn[: torn.index(b"done ") + 5 + 2])

    other = Session(id="cli")
    write_session(store, other)

    infos = store.list_sessions()
    assert {i.id for i in infos} == {damaged.id, other.id}
    loaded = store.load(damaged.id)
    assert [m.content for m in loaded.messages] == [
        f"question {damaged.id}",
        "done ✓",
    ]

    other.append(Message.human("next"))
    store.turn_done(other)
    assert [m.content for m in store.load(other.id).messages] == [
        f"question {other.id}",
        "next",
    ]


async def test_a_failed_append_leaves_its_turn_for_the_next_landing(data_home, monkeypatch):
    """An append that fails leaves the cursor where it was: the file keeps the
    landings before it, and the next ``turn_done`` re-lands everything the
    failed one was carrying, lost turn included."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    store.turn_done(session)
    path = store_dir(data_home) / f"{session.id}.jsonl"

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


async def test_a_retried_landing_does_not_duplicate_reasoning_sidecar_lines(data_home, monkeypatch):
    """A failed landing whose retry succeeds must not duplicate the thinking
    sidecar: the transcript line is the commit point, and the sidecar lines
    land only after it."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("hello"))
    session.append(replace(Message.agent("reply"), reasoning="thinking"))
    path = store_dir(data_home) / f"{session.id}.jsonl"

    real = sessions_module._append
    failed = {"once": False}

    def fail_once(path: Path, line: dict[str, Any]) -> None:
        if not failed["once"] and path.name == f"{session.id}.jsonl":
            failed["once"] = True
            raise OSError("disk full")
        real(path, line)

    monkeypatch.setattr(sessions_module, "_append", fail_once)

    session.append(Message.human("lost"))
    with pytest.raises(OSError):
        store.turn_done(session)
    assert not (store_dir(data_home) / f"{session.id}.reasoning.jsonl").exists()

    session.append(Message.human("after"))
    store.turn_done(session)
    entries = store.reasoning(session.id)
    assert [e["text"] for e in entries] == ["thinking"]
    assert [e["seq"] for e in entries] == [1]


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

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    landed = lines[1]["messages"]
    assert landed[0]["ts"] == 1735689600.0
    assert "ts" not in landed[1]

    loaded = store.load(session.id)
    assert list(loaded.messages) == list(session.messages)
    assert loaded.messages[0].timestamp == 1735689600.0


async def test_a_thinking_message_lands_its_text_in_the_sidecar(data_home):
    """The turn line keeps only ``reasoning_chars``: the body appends to the
    ``{id}.reasoning.jsonl`` sidecar as one ``{seq, ts, call, text}`` line.
    Loading leaves ``reasoning`` as ``None`` -- there is no body on the line --
    and ``reasoning`` reads the full text back."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(
        replace(Message.agent("reply"), reasoning="pondering", timestamp=1735689600.0)
    )
    session.append(Message.human("plain"))
    store.turn_done(session)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    landed = lines[1]["messages"]
    assert landed[0]["reasoning_chars"] == len("pondering")
    assert "reasoning" not in landed[0], "the body lives in the sidecar"
    assert "reasoning_chars" not in landed[1], "no thinking, no marker"

    sidecar = _lines(store_dir(data_home) / f"{session.id}.reasoning.jsonl")
    assert sidecar == [
        {"seq": 1, "ts": 1735689600.0, "call": "0", "text": "pondering"}
    ]

    loaded = store.load(session.id)
    assert loaded.messages[0].reasoning is None, "the ledger keeps no body"
    assert [line["text"] for line in store.reasoning(session.id)] == ["pondering"]


async def test_the_sidecar_call_key_is_the_first_tool_call_id(data_home):
    """A thinking reply that asked for a tool names that call in the sidecar,
    so the entry identifies what the thinking was about."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(
        replace(
            Message.agent("", tool_calls=(ToolCall(id="tc-1", name="find"),)),
            reasoning="look it up",
        )
    )
    store.turn_done(session)

    [entry] = store.reasoning(session.id)
    assert entry["call"] == "tc-1"
    assert entry["text"] == "look it up"


async def test_a_reasoning_sidecar_and_marker_are_stripped_when_absent(data_home):
    """The marker never reaches ``msgspec``: a transcript carrying only
    ``reasoning_chars`` folds back into a plain message."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(replace(Message.agent("reply"), reasoning="hmm"))
    store.turn_done(session)

    loaded = store.load(session.id)

    assert loaded.messages == [Message.agent("reply")]
    assert loaded.messages[0].reasoning is None


async def test_an_old_inline_reasoning_session_still_loads(data_home):
    """A transcript written before the sidecar keeps its inline ``reasoning``:
    the fold is unchanged for it, and the sidecar reader reads empty."""
    home = store_dir(data_home)
    home.mkdir(parents=True)
    line = {
        "seq": 0,
        "kind": "turn",
        "updated": "2024-01-01 09:00:00",
        "messages": [
            {"role": "user", "provenance": "human", "content": "hi"},
            {
                "role": "assistant",
                "provenance": "agent",
                "content": "done",
                "reasoning": "old thinking",
            },
        ],
    }
    (home / "old.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")

    store = await store_for()
    loaded = store.load("old")

    assert loaded.messages[-1].reasoning == "old thinking"
    assert store.reasoning("old") == []


async def test_a_compact_landing_splits_reasoning_too(data_home):
    """The fold path -- a compact line carrying the whole list -- appends the
    thinking to the sidecar under its own seq, and keeps only the marker on
    the line."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("hi"))
    session.append(replace(Message.agent("old"), reasoning="first"))
    store.turn_done(session)

    folded = Session(
        id=session.id,
        messages=[Message.human("hi"), replace(Message.agent("summary"), reasoning="folded")],
    )
    store.turn_done(folded, compact=True)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    assert lines[-1]["kind"] == "compact"
    assert lines[-1]["messages"][-1]["reasoning_chars"] == len("folded")
    assert "reasoning" not in lines[-1]["messages"][-1]
    sidecar = _lines(store_dir(data_home) / f"{session.id}.reasoning.jsonl")
    assert [entry["text"] for entry in sidecar] == ["first", "folded"]


async def test_a_loaded_compact_landing_excludes_its_usage_from_anchoring(data_home):
    """A compact landing re-lands the list after a fold: the usage kept on
    its messages is still persisted and loaded as audit data, but only
    messages appended on later turn lines can anchor a prompt estimate."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("first"))
    session.append(replace(Message.agent("reply"), usage={"input_tokens": 5000, "output_tokens": 9}))
    store.turn_done(session)

    folded = Session(
        id=session.id,
        messages=[
            Message.human("summary"),
            replace(Message.agent("kept"), usage={"input_tokens": 4000, "output_tokens": 9}),
        ],
        usage_anchor_from=2,
    )
    store.turn_done(folded, compact=True)

    loaded = store.load(session.id)
    assert loaded.usage_anchor_from == 2, "both compact-landed messages predate the fold"
    assert loaded.messages[1].usage == {"input_tokens": 4000, "output_tokens": 9}

    loaded.append(
        replace(Message.agent("fresh"), usage={"input_tokens": 300, "output_tokens": 4})
    )
    store.turn_done(loaded)

    resumed = store.load(session.id)
    assert resumed.usage_anchor_from == 2, "the turn line's message can anchor"
    assert resumed.messages[-1].usage == {"input_tokens": 300, "output_tokens": 4}


async def test_a_turn_only_session_anchors_from_the_start(data_home):
    """Without a compact landing every loaded message can anchor."""
    stored = await store_for()
    session = Session(id="cli")
    stored.begin(session)
    session.append(Message.human("first"))
    session.append(replace(Message.agent("reply"), usage={"input_tokens": 50, "output_tokens": 9}))
    stored.turn_done(session)

    loaded = stored.load(session.id)
    assert loaded.usage_anchor_from == 0
    assert loaded.messages[-1].usage == {"input_tokens": 50, "output_tokens": 9}


async def test_fork_and_load_preserve_a_usage_boundary(data_home):
    """A folded source session forked through the store keeps its usage
    boundary: the fork lands with it and a reload does not let the kept
    tail's pre-fold usage anchor again."""
    stored = await store_for()
    source = Session(id="cli")
    stored.begin(source)
    source.append(Message.human("old"))
    source.append(Message.human("recent question"))
    source.append(replace(Message.agent("kept"), usage={"input_tokens": 5000, "output_tokens": 9}))
    source.apply_fold(
        [Message.human("[conversation summary]\nsum"), Message.human("recent question"),
         replace(Message.agent("kept"), usage={"input_tokens": 5000, "output_tokens": 9})]
    )
    stored.turn_done(source, compact=True)

    forked = stored.fork(source)
    assert forked.usage_anchor_from == 3
    reloaded = stored.load(forked.id)
    assert reloaded.usage_anchor_from == 3
    assert estimate_prompt_tokens(
        reloaded.messages, anchor_from=reloaded.usage_anchor_from
    ) == sum(estimate_message_tokens(m) for m in reloaded.messages)


async def test_adopt_and_load_preserve_a_usage_boundary(data_home):
    """``adopt`` lands the source boundary on disk: a target reloaded after
    the commit keeps the same boundary, whether the landing shrank the list
    or not."""
    stored = await store_for()
    target = Session(id="cli")
    stored.begin(target)
    target.append(Message.human("old"))
    target.append(Message.human("recent question"))
    target.append(replace(Message.agent("kept"), usage={"input_tokens": 5000, "output_tokens": 9}))
    target.apply_fold(
        [Message.human("[conversation summary]\nsum"), Message.human("recent question"),
         replace(Message.agent("kept"), usage={"input_tokens": 5000, "output_tokens": 9})]
    )
    stored.turn_done(target, compact=True)
    target.append(replace(Message.agent("fresh"), usage={"input_tokens": 200, "output_tokens": 4}))
    stored.turn_done(target)
    assert target.usage_anchor_from == 3

    branch = stored.fork(target)
    stored.adopt(branch, target)
    reloaded = stored.load(target.id)
    assert reloaded.usage_anchor_from == 3
    assert estimate_prompt_tokens(
        reloaded.messages, anchor_from=reloaded.usage_anchor_from
    ) == 200 + estimate_message_tokens(reloaded.messages[-1])

    # An adopted source whose boundary is smaller than its payload lands as a
    # compact line on a longer target; reload keeps the explicit boundary, so
    # the post-fold reply still anchors.
    source = Session(
        id="other",
        messages=[
            *reloaded.messages[:2],
            replace(Message.agent("after fold"), usage={"input_tokens": 150, "output_tokens": 3}),
        ],
        usage_anchor_from=2,
    )
    stored.adopt(source, target)
    loaded = stored.load(target.id)
    assert loaded.usage_anchor_from == 2
    assert len(loaded.messages) == 3
    assert estimate_prompt_tokens(
        loaded.messages, anchor_from=loaded.usage_anchor_from
    ) == 150 + estimate_message_tokens(loaded.messages[-1])


async def test_adopt_lands_a_diverged_branch_as_a_fold(data_home):
    """``adopt`` only lands a suffix when the target's landed transcript is
    a prefix of the source: a branch forked from an earlier turn and grown
    along another path lands as a fold, so the adopted transcript replaces
    the target's instead of mixing with its stale messages."""
    stored = await store_for()
    target = Session(id="cli")
    stored.begin(target)
    for text in ("q1", "a1", "q2", "a2"):
        target.append(Message.human(text) if text.startswith("q") else Message.agent(text))
        stored.turn_done(target)

    branch = target.fork()
    branch.messages[:] = [
        Message.human("q1"),
        Message.agent("a1"),
        Message.human("alt q2"),
        Message.agent("alt a2"),
        Message.human("alt q3"),
    ]
    stored.adopt(branch, target)

    lines = _lines(store_dir(data_home) / f"{target.id}.jsonl")
    assert lines[-1]["kind"] == "compact", "a diverged branch must not land as a suffix"
    assert [m.content for m in stored.load(target.id).messages] == [
        "q1", "a1", "alt q2", "alt a2", "alt q3",
    ]


async def test_adopt_lands_a_same_length_diverged_branch(data_home):
    """A diverged branch of the same message count as the target's landed
    history is not an empty delta: it lands as a fold and replaces the
    target's transcript."""
    stored = await store_for()
    target = Session(id="cli")
    stored.begin(target)
    target.append(Message.human("q1"))
    stored.turn_done(target)
    target.append(Message.agent("a1"))
    stored.turn_done(target)

    branch = target.fork()
    branch.messages[:] = [Message.human("q1"), Message.agent("alt a1")]
    stored.adopt(branch, target)

    assert [m.content for m in stored.load(target.id).messages] == ["q1", "alt a1"]


async def test_adopt_lands_a_compacted_branch_that_grew_past_the_target(data_home):
    """A branch whose history was folded to a summary and then grown past
    the target's landed count replaces the target's transcript wholesale,
    summary and all."""
    stored = await store_for()
    target = Session(id="cli")
    stored.begin(target)
    for text in ("q1", "a1", "q2", "a2"):
        target.append(Message.human(text) if text.startswith("q") else Message.agent(text))
        stored.turn_done(target)

    branch = target.fork()
    branch.apply_fold([Message.human("[conversation summary]\nsum")])
    branch.append(Message.human("q3"))
    branch.append(Message.agent("a3"))
    stored.adopt(branch, target)

    assert [m.content for m in stored.load(target.id).messages] == [
        "[conversation summary]\nsum", "q3", "a3",
    ]


async def test_adopt_folds_an_unseen_target_from_its_file(data_home):
    """An adopted target the store has not seen folds its landed prefix
    from the file: a diverged branch against an in-memory-less target still
    lands as a fold instead of a suffix against a zero cursor."""
    stored = await store_for()
    target = Session(id="cli")
    stored.begin(target)
    target.append(Message.human("q1"))
    stored.turn_done(target)
    target.append(Message.agent("a1"))
    stored.turn_done(target)

    reborn = await store_for()
    fresh = Session(id="cli")  # no in-memory history: the file is the truth
    branch = Session(
        id="branch",
        messages=[Message.human("q1"), Message.agent("alt a1"), Message.human("q2")],
    )
    reborn.adopt(branch, fresh)

    assert [m.content for m in reborn.load("cli").messages] == ["q1", "alt a1", "q2"]


async def test_a_compact_landing_persists_an_explicit_boundary_smaller_than_its_payload(data_home):
    """A compact landing carries its session boundary explicitly: a boundary
    smaller than the payload survives reload, and replies after it anchor."""
    stored = await store_for()
    session = Session(id="cli")
    stored.begin(session)
    session.append(Message.human("summary turn"))
    session.append(replace(Message.agent("kept"), usage={"input_tokens": 5000, "output_tokens": 9}))
    session.append(replace(Message.agent("post-fold"), usage={"input_tokens": 80, "output_tokens": 4}))
    session.usage_anchor_from = 2
    stored.turn_done(session, compact=True)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    assert lines[-1]["kind"] == "compact"
    assert lines[-1]["usage_anchor_from"] == 2

    loaded = stored.load(session.id)
    assert loaded.usage_anchor_from == 2
    assert estimate_prompt_tokens(
        loaded.messages, anchor_from=loaded.usage_anchor_from
    ) == 80 + estimate_message_tokens(loaded.messages[-1])


async def test_a_legacy_compact_line_without_a_boundary_falls_back_to_its_payload_length(data_home):
    """A compact line written before the boundary field reads as fully
    pre-fold: the fallback is the payload length, so kept usage does not
    anchor until a later turn line records a fresh boundary."""
    stored = await store_for()
    path = store_dir(data_home) / "legacy.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seq": 0, "kind": "begin", "id": "legacy", "created": "2024-01-01 09:00:00"})
        + "\n"
        + json.dumps(
            {
                "seq": 1,
                "kind": "compact",
                "updated": "2024-01-01 09:01:00",
                "messages": [
                    {"role": "user", "provenance": "human", "content": "hello"},
                    {
                        "role": "assistant",
                        "provenance": "agent",
                        "content": "kept",
                        "usage": {"input_tokens": 5000, "output_tokens": 9},
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = stored.load("legacy")
    assert loaded.usage_anchor_from == 2
    assert loaded.messages[-1].usage == {"input_tokens": 5000, "output_tokens": 9}

    loaded.append(replace(Message.agent("fresh"), usage={"input_tokens": 60, "output_tokens": 2}))
    stored.turn_done(loaded)
    resumed = stored.load("legacy")
    assert resumed.usage_anchor_from == 2


async def test_dropping_a_session_removes_its_reasoning_sidecar(data_home):
    store = await store_for()
    session = Session(id="cli")
    store.begin(session)
    session.append(replace(Message.agent("reply"), reasoning="thinking"))
    store.turn_done(session)
    sidecar = store_dir(data_home) / f"{session.id}.reasoning.jsonl"
    assert sidecar.exists()

    store.drop(session.id)

    assert not sidecar.exists()
    assert store.reasoning(session.id) == []


# --- sidecar image assets ---------------------------------------------------------


#: Not a real PNG: the store treats image bytes as opaque, so any payload proves
#: the round trip. Only the media type picks the extension.
_PAYLOAD = b"\x89PNG\r\n\x1a\n not actually a png"


def _image(
    name: str = "shot.png",
    media_type: str = "image/png",
    payload: bytes = _PAYLOAD,
) -> ImagePart:
    """One inline image, base64-encoded the way the attachment parser hands it
    over."""
    return ImagePart(media_type=media_type, data=base64.b64encode(payload).decode(), name=name)


async def test_an_image_lands_as_a_sidecar_asset_and_round_trips(data_home):
    """The JSONL keeps a ref, the bytes live beside it: the asset's name is the
    payload's sha256 plus the media type's extension, and loading fills the
    ``data`` back in from the file rather than from the line."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("look", images=(_image(),)))
    store.turn_done(session)

    digest = hashlib.sha256(_PAYLOAD).hexdigest()
    asset = store_dir(data_home) / "assets" / session.id / f"{digest}.png"
    assert asset.read_bytes() == _PAYLOAD

    line = _lines(store_dir(data_home) / f"{session.id}.jsonl")[1]["messages"][0]
    assert line["content"][0] == {"type": "text", "text": "look"}
    assert line["content"][1] == {
        "type": "image",
        "media_type": "image/png",
        "name": "shot.png",
        "ref": f"{digest}.png",
    }

    loaded = store.load(session.id)
    image = loaded.messages[0].images[0]
    assert image.data == _image().data
    assert image.media_type == "image/png"
    assert image.name == "shot.png"
    assert loaded.messages[0].text == "look"


async def test_the_same_image_lands_once_per_session(data_home):
    """A repeated image is deduplicated by content: one asset file, referenced
    by every message that carries it."""
    store = await store_for()

    image = _image()
    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("one", images=(image,)))
    session.append(Message.human("two", images=(image,)))
    store.turn_done(session)

    assets = store_dir(data_home) / "assets" / session.id
    assert sorted(p.name for p in assets.iterdir()) == [f"{hashlib.sha256(_PAYLOAD).hexdigest()}.png"]
    loaded = store.load(session.id)
    assert [m.images[0].data for m in loaded.messages] == [image.data, image.data]


async def test_a_text_only_transcript_keeps_the_bare_string_shape(data_home):
    """No image, no part list and no assets directory: the line is exactly what
    it was before the contract grew a content union."""
    store = await store_for()

    session = Session(id="cli")
    write_session(store, session)

    lines = _lines(store_dir(data_home) / f"{session.id}.jsonl")
    assert lines[1]["messages"] == [
        {"role": "user", "provenance": "human", "content": f"question {session.id}"}
    ]
    assert not (store_dir(data_home) / "assets").exists()


async def test_listing_and_titles_never_resolve_assets(data_home, monkeypatch):
    """The picker needs structure, not pixels: folding for the listing reads no
    asset, and a message with no text titles by its first image's name."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("", images=(_image(),)))
    store.turn_done(session)

    def boom(*args: object, **kwargs: object) -> dict[str, Any]:
        raise AssertionError("a listing must not resolve an asset")

    monkeypatch.setattr(sessions_module, "_resolve_image", boom)
    infos = store.list_sessions()
    assert [i.id for i in infos] == [session.id]
    assert infos[0].title == "shot.png"


async def test_pruning_removes_the_session_assets(data_home):
    """Dropping a transcript drops its sidecar directory with it: an asset
    directory with no transcript is dead weight."""
    store = await store_for({"keep": 1})

    first = Session(id="cli")
    store.begin(first)
    first.append(Message.human("", images=(_image(),)))
    store.turn_done(first)
    assets = store_dir(data_home) / "assets" / first.id
    assert assets.is_dir()

    write_session(store, Session(id="cli"))

    assert not (store_dir(data_home) / f"{first.id}.jsonl").exists()
    assert not assets.exists()


async def test_a_missing_asset_degrades_to_a_placeholder(data_home):
    """An asset deleted behind the store's back costs its image, not the
    session: that part reads as text naming what is gone."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("look", images=(_image(),)))
    store.turn_done(session)
    assets = store_dir(data_home) / "assets" / session.id
    for asset in assets.iterdir():
        asset.unlink()

    loaded = store.load(session.id)
    content = loaded.messages[0].content
    assert isinstance(content, tuple)
    assert [type(part) for part in content] == [TextPart, TextPart]
    assert isinstance(content[1], TextPart)
    assert content[1].text == "[image missing: shot.png]"
    assert loaded.messages[0].images == ()
    assert loaded.messages[0].text == "look[image missing: shot.png]"


async def test_a_renamed_transcript_degrades_its_images(data_home):
    """Assets are keyed by the transcript's stem. Rename the file and the
    sidecar directory no longer matches, so the images degrade while the
    session still loads under its new name -- the filename is the id."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(Message.human("look", images=(_image(),)))
    store.turn_done(session)
    (store_dir(data_home) / f"{session.id}.jsonl").rename(
        store_dir(data_home) / "19990101-010101.jsonl"
    )

    loaded = store.load("19990101")
    assert loaded.id == "19990101-010101"
    assert loaded.messages[0].images == ()
    assert loaded.messages[0].text == "look[image missing: shot.png]"


async def test_an_invalid_ref_degrades_instead_of_escaping(data_home):
    """A ref must be exactly 64 lowercase hex characters plus a known image
    extension, and its resolved path must stay inside the session's asset
    directory. A traversal segment, uppercase hex, an unknown extension, and a
    symlink pointing outside all degrade to the placeholder."""
    store = await store_for()

    stem = "20240101-090000"
    sessions_dir = store_dir(data_home)
    assets = sessions_dir / "assets" / stem
    assets.mkdir(parents=True)
    outside = sessions_dir / "assets" / "secret.png"
    outside.write_bytes(b"secret")
    digest = "0" * 63 + "1"
    (assets / f"{digest}.png").symlink_to(outside)

    def message(ref: str) -> dict[str, Any]:
        return {
            "role": "user",
            "provenance": "human",
            "content": [{"type": "image", "media_type": "image/png", "name": "evil.png", "ref": ref}],
        }

    (sessions_dir / f"{stem}.jsonl").write_text(
        json.dumps(
            {
                "seq": 1,
                "kind": "turn",
                "updated": "2024-01-01 09:00:00",
                "messages": [
                    message("../../secret.png"),
                    message("A" * 64 + ".png"),
                    message("0" * 64 + ".svg"),
                    message(f"{digest}.png"),
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = store.load(stem)
    assert loaded.id == stem
    assert [m.images for m in loaded.messages] == [(), (), (), ()]
    assert [m.text for m in loaded.messages] == ["[image missing: evil.png]"] * 4


async def test_a_symlinked_session_asset_dir_degrades(data_home):
    """A ref is contained by the session's own directory, reached through the
    assets root's real path: an asset directory symlinked elsewhere serves
    nothing and its images degrade like missing assets."""
    store = await store_for()

    stem = "20240101-090001"
    sessions_dir = store_dir(data_home)
    outside = data_home / "outside"
    outside.mkdir()
    digest = "1" * 64
    (outside / f"{digest}.png").write_bytes(_PAYLOAD)
    assets = sessions_dir / "assets"
    assets.mkdir(parents=True)
    (assets / stem).symlink_to(outside)

    (sessions_dir / f"{stem}.jsonl").write_text(
        json.dumps(
            {
                "seq": 1,
                "kind": "turn",
                "updated": "2024-01-01 09:00:01",
                "messages": [
                    {
                        "role": "user",
                        "provenance": "human",
                        "content": [
                            {
                                "type": "image",
                                "media_type": "image/png",
                                "name": "evil.png",
                                "ref": f"{digest}.png",
                            }
                        ],
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = store.load(stem)
    assert loaded.messages[0].images == ()
    assert loaded.messages[0].text == "[image missing: evil.png]"


async def test_invalid_base64_is_a_caught_store_error(data_home):
    """A contract-level image whose payload is not base64 fails the landing as
    a ``CocoError`` -- what the drive catches -- instead of escaping as an
    uncaught ``binascii`` error from the store's append path."""
    store = await store_for()

    session = Session(id="cli")
    store.begin(session)
    session.append(
        Message.human(
            "look",
            images=(ImagePart(media_type="image/png", data="aGk", name="bad.png"),),
        )
    )
    with pytest.raises(CocoError, match="invalid base64"):
        store.turn_done(session)


async def test_a_session_id_must_be_one_path_segment(data_home):
    """A caller-supplied id names the transcript and the asset directory, so a
    dot segment or a separator is refused before any path is composed."""
    store = await store_for()

    with pytest.raises(ValueError, match="single path segment"):
        store.begin(Session(id="../../escape"))

    session = Session(id="ok")
    store.begin(session)
    session.id = "../../escape"
    session.append(Message.human("hi"))
    with pytest.raises(ValueError, match="single path segment"):
        store.turn_done(session)
    assert not (data_home.parent / "escape.jsonl").exists()


@pytest.mark.posix_only
async def test_the_store_files_and_directory_are_private(data_home):
    """Sessions carry conversation content: under the usual umask the store
    directory lands 0700 and the transcript and reasoning sidecar land 0600;
    a pre-existing wider transcript is tightened on the next append."""
    previous = os.umask(0o022)
    try:
        store = await store_for()
        session = Session(id="cli")
        store.begin(session)
        session.append(Message.human("hello"))
        session.append(replace(Message.agent("reply"), reasoning="thinking"))
        store.turn_done(session)

        store_root = store_dir(data_home)
        transcript = store_root / f"{session.id}.jsonl"
        sidecar = store_root / f"{session.id}.reasoning.jsonl"
        assert stat.S_IMODE(store_root.stat().st_mode) == 0o700
        assert stat.S_IMODE(transcript.stat().st_mode) == 0o600
        assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600

        transcript.chmod(0o644)
        store.rename(session.id, "renamed")
        assert stat.S_IMODE(transcript.stat().st_mode) == 0o600
    finally:
        os.umask(previous)


async def test_fork_cuts_before_the_next_human_turn_and_leaves_the_source_intact(data_home):
    """``until_turn`` keeps the first N human turns and their replies: 1 keeps
    the prefix before the second human turn, the source file is untouched,
    and out-of-range turns raise."""
    store = await store_for()
    session = Session(id="cli", project="proj", cwd="/w/proj", model="p/m")
    store.begin(session)
    session.append(Message.human("q1"))
    session.append(Message.agent("a1"))
    store.turn_done(session)
    session.append(Message.human("q2"))
    session.append(Message.agent("a2"))
    store.turn_done(session)
    source_file = (store_dir(data_home) / f"{session.id}.jsonl").read_text()

    forked = store.fork(session, until_turn=1)

    assert [m.content for m in forked.messages] == ["q1", "a1"]
    assert (forked.project, forked.cwd, forked.model) == ("proj", "/w/proj", "p/m")
    assert forked.fold_count == 0
    assert [m.content for m in store.load(forked.id).messages] == ["q1", "a1"]
    assert (store_dir(data_home) / f"{session.id}.jsonl").read_text() == source_file
    assert [m.content for m in store.load(session.id).messages] == ["q1", "a1", "q2", "a2"]

    for bad in (0, 3):
        with pytest.raises(ValueError):
            store.fork(session, until_turn=bad)
