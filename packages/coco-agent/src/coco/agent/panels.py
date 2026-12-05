"""The agent's panels: the approval bar and the session picker, contributed
to the front.

``agent-panels`` is the plugin. The front resolves a panel by its name when
the gate asks -- a registry read it makes per request, so setup order is
nobody's problem -- and renders the view the panel returns. The panel itself
never touches a widget: its ``open`` is the first view, its ``submit`` answers
through the host. For the approval that answer is the verdict: ``allow``
approves, any other value refuses, and the front takes the bar down. For the
sessions the answer is a line: the chosen row's ``/sessions <id>`` rides the
drive's own command path.

The model menu still lives in the front.
"""

from collections.abc import Mapping
from datetime import datetime

from coco.api import PanelAction, PanelHost, PanelOption, PanelPlugin, PanelView, Sessions
from coco.api.context import Context
from coco.api.hooks import hookimpl

#: The approval panel's address: the name the front's gate asks for.
APPROVAL = "approval"

#: The two answers the approval bar's buttons carry.
ALLOW = "allow"
DENY = "deny"

#: The sessions panel's address: the name a bare ``/sessions`` opens.
SESSIONS = "sessions"

#: The picker's first row: a fresh conversation, the drive's ``/sessions new``.
NEW = "new"


def _turn_count(turns: int) -> str:
    """`n turns`, singular without the s."""
    return "1 turn" if turns == 1 else f"{turns} turns"


def _session_stamp(updated: str) -> str:
    """The picker row's stamp: MM-dd HH:mm out of the stored timestamp; the
    raw text when it does not parse."""
    try:
        moment = datetime.fromisoformat(updated)
    except ValueError:
        return updated
    return moment.strftime("%m-%d %H:%M")


class ApprovalPanel:
    """The gate's question as a bar view, answered through the host.

    ``open`` renders the question with its two actions -- allow, bound to
    the ``approve`` key, and deny to ``refuse``. ``submit`` turns the pressed
    value into the pending ask's verdict and closes the bar: ``allow``
    approves, anything else refuses, so an unknown value never approves.
    """

    name = APPROVAL

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        return PanelView(
            kind="bar",
            title=APPROVAL,
            question=str(payload or ""),
            actions=(
                PanelAction(ALLOW, "allow (y)", "approve"),
                PanelAction(DENY, "deny (n)", "refuse"),
            ),
        )

    async def submit(self, ctx: Context, value: str | Mapping[str, str], host: PanelHost) -> None:
        host.answer(value == ALLOW)


class SessionsPanel:
    """The saved sessions as a picker view, switched through the host.

    ``open`` lists what the store has, newest first as the store orders it,
    under a ``(new session)`` row; the ids stay off the rows and ride the
    options as their values. Without a store the profile persists nothing,
    and the view says so. ``submit`` sends the chosen row's ``/sessions <id>``
    -- ``/sessions new`` for the first -- the same line a typed switch takes,
    and closes. The store is read here, on the front's thread, where the
    drive touches it; the list is never carried across a thread.
    """

    name = SESSIONS

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        store = ctx.try_select(Sessions)
        if store is None:
            return PanelView(kind="info", title=SESSIONS, body="session persistence is off")
        rows = [PanelOption("(new session)", NEW)]
        rows.extend(
            PanelOption(
                f"{_session_stamp(info.updated)}  {info.title} ({_turn_count(info.turns)})",
                info.id,
            )
            for info in store.list_sessions()
        )
        return PanelView(kind="options", title=SESSIONS, options=tuple(rows))

    async def submit(self, ctx: Context, value: str | Mapping[str, str], host: PanelHost) -> None:
        host.send(f"/sessions {value}")


class AgentPanels(PanelPlugin):
    """The ``agent-panels`` plugin: the approval panel and the sessions
    picker."""

    def __init__(self) -> None:
        self._approval = ApprovalPanel()
        self._sessions = SessionsPanel()

    @hookimpl
    def panels(self) -> tuple[ApprovalPanel | SessionsPanel, ...]:
        return (self._approval, self._sessions)
