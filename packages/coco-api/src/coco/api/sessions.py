"""The session-store contract: one plugin persists the conversation.

The drive owns the in-memory :class:`~coco.api.models.Session`; a store plugin
turns it into files. The capability is driver-selected (`ctx.select`), the
store plugin provides it under its own name, and the drive calls it at the
session's boundaries: named at ``begin``, appended after every turn via
``turn_done``.
"""

from dataclasses import dataclass
from typing import Protocol

from coco.api.models import Session


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """One stored session's listing line.

    ``project`` and ``cwd`` are optional metadata for multi-project hosts.
    Stores that predate them leave both empty; a host classifies such sessions
    as unassigned rather than guessing.  ``model`` is the conversation's own
    selected ``provider/model`` when it has one; empty means it has none.
    """

    id: str
    title: str
    updated: str
    turns: int
    project: str = ""
    cwd: str = ""
    model: str = ""


class SessionCatalogue(Protocol):
    """Optional project-filtered listing capability.

    The base :class:`Sessions` protocol stays unchanged so existing stores keep
    working.  A store that can filter by project provides this capability
    alongside ``Sessions``; hosts without it filter ``list_sessions()`` on the
    optional metadata instead.
    """

    def list_project_sessions(self, project: str) -> tuple[SessionInfo, ...]: ...


class Sessions(Protocol):
    """One stored conversation per file; append-only at the line level.

    The store is driver-selected and called at the session's boundaries:
    ``begin`` names a fresh session (reserving its id on disk so two chats
    begun the same second never share one), ``turn_done`` appends the turn's
    authoritative messages. ``load`` folds a file back into a ``Session``;
    ``list_sessions``/``latest`` read the directory.

    A turn is a transaction. ``fork`` branches a stored conversation into a
    fresh session -- the persisted level of ``Session.fork``'s in-memory clone
    -- and ``adopt`` commits one branch back into another with the minimal
    delta write. ``drop`` is rollback cleanup: the branch's transcript and
    assets go away, an unknown id touches nothing.
    """

    def begin(self, session: Session) -> None: ...

    def turn_done(self, session: Session, *, compact: bool = False) -> None:
        """Land the session's messages at the end of a turn.

        ``compact=True`` declares that this landing replaces the whole list --
        a compaction or trim pass rewrote ``session.messages`` -- so it lands as
        a compact line that resets accumulation. The default lands only what
        the turn added as a turn line.
        """
        ...

    def fork(self, source: Session, *, until_turn: int | None = None) -> Session:
        """Branch ``source`` into a fresh stored session.

        ``until_turn`` keeps only the history before the ``(until_turn + 1)``-th
        human turn (the first ``until_turn`` turns and their replies, 1-based);
        ``None`` copies the whole history. Out-of-range values raise
        ``ValueError``. The source is untouched.
        """
        ...

    def adopt(self, source: Session, target: Session) -> None: ...

    def drop(self, session_id: str) -> None: ...

    def list_sessions(self) -> tuple[SessionInfo, ...]: ...

    def load(self, id_prefix: str) -> Session: ...

    def latest(self) -> Session | None: ...
