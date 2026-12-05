"""The agent's panels: the approval panel's view and answer, the sessions
panel's rows and switch line, the plugin's registration, and the front's
panel server resolving and dispatching over them.

The panel tests need no assembly: a panel is a plain object, its context a
namespace answering ``try_select``, and its host a recorder. The server tests
give the front a context whose ``panels`` hook answers a fixed list -- the
registry read the front makes per request -- and drive ``_handle`` and
``_open_panel`` directly; the thread crossing and the live assembly live in
test_bridge.py.
"""

from types import SimpleNamespace
from typing import Any, cast

import anyio
import pytest
from coco.agent.bridge import Bridge, Intent
from coco.agent.panels import (
    ALLOW,
    APPROVAL,
    DENY,
    NEW,
    SESSIONS,
    AgentPanels,
    ApprovalPanel,
    SessionsPanel,
)
from coco.agent.tui import ChatApp, ChatUI
from coco.api import PanelAction, PanelOption, PanelPlugin, PanelSpec, PanelView, SessionInfo, Sessions
from coco.api.context import Context
from coco.api.hooks import hookimpl
from coco.core.discovery import plugins
from conftest import RecordingFront, assembly, plan_of

pytestmark = pytest.mark.anyio

CTX = cast(Context, None)  # the shipped approval panel reads nothing off the context


class Host:
    """A panel host stand-in: what the panel asked of the front."""

    def __init__(self) -> None:
        self.answers: list[bool] = []
        self.lines: list[str] = []

    def send(self, line: str) -> None:
        self.lines.append(line)

    def answer(self, ok: bool) -> None:
        self.answers.append(ok)


def store_of(*infos: SessionInfo) -> Context:
    """A context whose ``Sessions`` capability answers the given listing --
    the newest first, as the store orders it."""
    store = SimpleNamespace(list_sessions=lambda: tuple(infos))
    return cast(Context, SimpleNamespace(try_select=lambda capability: store))


def test_the_approval_panel_opens_the_question_as_a_bar():
    """``open`` renders the gate's question as a bar with two actions: allow
    bound to the approve key, deny to refuse; no question is an empty one."""
    panel = ApprovalPanel()
    assert panel.name == APPROVAL
    view = panel.open(CTX, "run pytest -q?")
    assert view == PanelView(
        kind="bar",
        title="approval",
        question="run pytest -q?",
        actions=(PanelAction("allow", "allow (y)", "approve"), PanelAction("deny", "deny (n)", "refuse")),
    )
    assert panel.open(CTX).question == ""
    assert (ALLOW, DENY) == ("allow", "deny")


@pytest.mark.parametrize(("value", "answer"), [("allow", True), ("deny", False), ("y", False), ("", False)])
async def test_the_approval_panel_answers_through_the_host(value: str, answer: bool):
    """``submit`` turns the pressed value into the pending ask's verdict
    through the host and closes silently: allow approves, anything else
    refuses -- an unknown value never approves."""
    host = Host()
    result = await ApprovalPanel().submit(CTX, value, host)
    assert result is None
    assert host.answers == [answer]


async def test_a_form_submission_to_the_approval_panel_refuses():
    """A form mapping is no allow: the bar takes a string, and anything else
    refuses."""
    host = Host()
    await ApprovalPanel().submit(CTX, {"choice": "allow"}, host)
    assert host.answers == [False]


# --- the sessions panel -------------------------------------------------------


def test_the_sessions_panel_lists_the_store_under_a_new_session_row():
    """``open`` reads the store itself: ``(new session)`` first, then one row
    per stored session in the store's order -- the id is the row's value, and
    the label is the stamp, the title and the turn count."""
    panel = SessionsPanel()
    assert panel.name == SESSIONS
    view = panel.open(
        store_of(
            SessionInfo("20261108-150001", "hello there", "2026-11-08 15:30:12", 2),
            SessionInfo("20261107-090005", "earlier question", "2026-11-07 09:00:05", 1),
        )
    )
    assert view == PanelView(
        kind="options",
        title="sessions",
        options=(
            PanelOption("(new session)", "new"),
            PanelOption("11-08 15:30  hello there (2 turns)", "20261108-150001"),
            PanelOption("11-07 09:00  earlier question (1 turn)", "20261107-090005"),
        ),
    )
    assert (SESSIONS, NEW) == ("sessions", "new")


def test_the_sessions_panel_without_a_store_says_persistence_is_off():
    """No ``Sessions`` capability: an info view says so, and lists nothing."""
    ctx = cast(Context, SimpleNamespace(try_select=lambda capability: None))
    assert SessionsPanel().open(ctx) == PanelView(
        kind="info", title="sessions", body="session persistence is off"
    )


async def test_the_sessions_panel_sends_the_chosen_row_through_the_host():
    """``submit`` sends the chosen row's ``/sessions <id>`` -- ``/sessions
    new`` for the first row -- through the host and closes silently."""
    host = Host()
    assert await SessionsPanel().submit(CTX, "20261108-150001", host) is None
    assert await SessionsPanel().submit(CTX, NEW, host) is None
    assert host.lines == ["/sessions 20261108-150001", "/sessions new"]
    assert host.answers == []


def test_the_plugin_offers_both_panels():
    """``AgentPanels.panels`` delivers the approval panel and the sessions
    panel, in that order."""
    first, second = AgentPanels().panels()
    assert isinstance(first, ApprovalPanel)
    assert isinstance(second, SessionsPanel)
    assert (first.name, second.name) == (APPROVAL, SESSIONS)


async def test_the_panels_plugin_declares_the_spec_and_itself(coco_home):
    """Through the live assembly: setup declares PanelSpec -- once, whoever
    declares it first -- and registers the plugin, so the relay answers with
    both panels whichever order the plugins set up in."""

    class Front(PanelPlugin):
        """A front shaped like the real one: it declares the same spec."""

        @hookimpl
        def panels(self):
            return ()

    for order in ((AgentPanels, Front), (Front, AgentPanels)):
        async with assembly(plan_of(*order)) as (ctx, asm):
            await asm.setup_all()
            found = [panel for batch in ctx.hook.panels() for panel in batch]
            assert [type(panel) for panel in found] == [ApprovalPanel, SessionsPanel]


def test_the_panels_plugin_is_discovered_under_its_own_key():
    """``agent-panels`` is a plugin entry point of the agent distribution."""
    found = plugins()["agent-panels"]
    assert found.cls is AgentPanels
    assert found.dist == "coco-agent"


# --- the front's panel server -----------------------------------------------


class FakePanel:
    """A panel the server tests script: its ``open`` view, its ``submit``
    answer, and what it was asked."""

    name = "fake"

    def __init__(self, result: object = None) -> None:
        self.result = result
        self.seen: list[tuple[object, object]] = []

    def open(self, ctx: Context, payload: str | None = None) -> PanelView:
        return PanelView(kind="bar", title="fake", question=payload or "")

    async def submit(self, ctx: Context, value: Any, host: Any) -> object:
        self.seen.append((value, host))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def server(*panels: object, hook: bool = True) -> tuple[ChatUI, RecordingFront, Context]:
    """A front whose registry answers ``panels`` -- ``hook=False`` registers
    no ``panels`` hook at all -- over a recording app: the trio side of the
    tty branch without the thread."""
    relay = SimpleNamespace(panels=lambda: [panels]) if hook else SimpleNamespace()
    ctx = cast(Context, SimpleNamespace(hook=relay))
    ui = ChatUI()
    ui._ctx = ctx
    app = RecordingFront()
    ui._app = cast(ChatApp, app)
    ui._ready.set()
    return ui, app, ctx


async def served(ui: ChatUI, app: RecordingFront, ctx: Context, *intents: Intent) -> Bridge:
    """Run the panel server over ``intents``: each is queued and handled,
    then the close ends the server. The bridge comes back holding whatever
    the panels asked of it."""
    bridge = Bridge()
    await bridge.start()
    handled = len(app.log)

    async def until_handled() -> None:
        with anyio.fail_after(5.0):
            while len(app.log) == handled:
                await anyio.sleep(0.01)

    async with anyio.create_task_group() as tg:
        tg.start_soon(ui._serve, ctx, bridge, cast(ChatApp, app))
        for intent in intents:
            handled = len(app.log)
            bridge.intent(intent)
            await until_handled()
        bridge.close()
    return bridge


async def test_the_server_hands_a_submission_to_the_panel_with_the_bridge_as_host():
    """A submit intent reaches the panel as ``submit(ctx, value, bridge)``:
    the bridge is the host the panel answers through, and the approval
    panel's silent ``None`` closes the panel."""
    panel = FakePanel()
    ui, app, ctx = server(panel)
    bridge = await served(ui, app, ctx, Intent("submit", "fake", "the value"))
    assert panel.seen == [("the value", bridge)]
    assert app.log == [("close_panel", ())]

    ui, app, ctx = server(ApprovalPanel())
    bridge = await served(ui, app, ctx, Intent("submit", APPROVAL, DENY), Intent("submit", APPROVAL, ALLOW))
    assert list(bridge._pending) == [("answer", False), ("answer", True)]
    assert app.log == [("close_panel", ()), ("close_panel", ())]


async def test_a_sessions_submission_leaves_the_switch_line_for_the_drive():
    """The shipped sessions panel answers ``None``: the panel closes, and the
    ``/sessions <id>`` it sent through the host is what the drive's
    ``receive`` hands over -- the intent never does, the line does."""
    ui, app, ctx = server(SessionsPanel())
    bridge = await served(ui, app, ctx, Intent("submit", SESSIONS, "20261108-150001"))
    assert app.log == [("close_panel", ())]
    assert await bridge.receive() == "/sessions 20261108-150001"
    assert await bridge.receive() is None, "closed and drained"


async def test_the_drive_opens_the_sessions_panel_without_a_bridge_hop():
    """``open_panel`` is the drive's entry, run on the loop's thread: the
    panel's first view resolves there -- the store is listed on the caller's
    own thread -- and crosses straight to the app, with no intent queued. No
    panel under the name is a notice, handled all the same; a front with no
    app has no surface, and answers False so the drive lists the sessions."""
    ui, app, _ = server(SessionsPanel())
    store = SimpleNamespace(list_sessions=lambda: (SessionInfo("s1", "one", "2026-11-08 15:30:12", 1),))
    ui._ctx = cast(
        Context,
        SimpleNamespace(
            hook=SimpleNamespace(panels=lambda: [(SessionsPanel(),)]),
            try_select=lambda capability: store,
        ),
    )
    assert ui.open_panel(SESSIONS) is True
    view = SessionsPanel().open(ui._ctx)
    assert view.options[1].value == "s1", "the row carries the store's id"
    assert app.log == [("show_panel", (SESSIONS, view))]

    assert ui.open_panel("model") is True
    assert app.log[-1] == ("show_notice", ("(no panel 'model' in this profile)",))

    ui._app = None
    assert ui.open_panel(SESSIONS) is False, "line mode has no panel surface"
    assert len(app.log) == 2, "and reports nothing: the drive lists instead"


async def test_the_panels_answer_decides_what_follows():
    """A string closes the panel and reports; a view re-renders the panel in
    place; ``None`` closes silently; a value that is neither a string nor a
    form closes and says so."""
    ui, app, ctx = server(FakePanel("selected glm/glm-5.3"))
    await served(ui, app, ctx, Intent("submit", "fake", "glm/glm-5.3"))
    assert app.log == [("close_panel", ()), ("show_notice", ("selected glm/glm-5.3",))]

    view = PanelView(kind="bar", title="fake", question="again?")
    ui, app, ctx = server(FakePanel(view))
    await served(ui, app, ctx, Intent("submit", "fake", "x"))
    assert app.log == [("show_panel", ("fake", view))]

    ui, app, ctx = server(FakePanel())
    await served(ui, app, ctx, Intent("submit", "fake", 42))
    assert app.log == [
        ("close_panel", ()),
        ("show_notice", ("(panel 'fake': a submission is a string or a form, not int)",)),
    ]


async def test_a_failing_panel_closes_and_is_reported_and_the_server_goes_on():
    """A ``submit`` that raises closes the panel and is reported by name;
    the server stays up for the next intent."""
    panel = FakePanel(RuntimeError("boom"))
    ui, app, ctx = server(panel)
    await served(ui, app, ctx, Intent("submit", "fake", "x"), Intent("submit", "fake", "y"))
    assert app.log == [
        ("close_panel", ()),
        ("show_notice", ("(panel 'fake' failed: boom)",)),
        ("close_panel", ()),
        ("show_notice", ("(panel 'fake' failed: boom)",)),
    ]
    assert len(panel.seen) == 2


async def test_an_open_shows_the_first_view_or_says_there_is_no_panel():
    """An open intent shows the panel's first view; a panel under no name,
    or no registry at all, is a notice and nothing mounted."""
    ui, app, ctx = server(FakePanel())
    await served(ui, app, ctx, Intent("open", "fake"), Intent("open", "model"))
    assert app.log == [
        ("show_panel", ("fake", PanelView(kind="bar", title="fake"))),
        ("show_notice", ("(no panel 'model' in this profile)",)),
    ]

    ui, app, ctx = server(FakePanel(), hook=False)
    await served(ui, app, ctx, Intent("open", "fake"), Intent("submit", "fake", "x"))
    assert [name for name, _ in app.log] == ["show_notice", "close_panel", "show_notice"]


async def test_the_first_panel_under_a_name_wins_and_the_clash_is_reported_once():
    """Two panels under one name: the first delivered answers every request,
    and the clash is reported once per name, not per request."""
    first, second = FakePanel(), FakePanel()
    ui, app, _ctx = server(first, second)
    assert ui._panel("fake") is first
    assert ui._panel("fake") is first
    assert ui._panel("other") is None
    assert [entry for entry in app.log if entry[0] == "show_notice"] == [
        ("show_notice", ("(two panels named 'fake': the first delivered wins)",))
    ]


async def test_an_open_that_raises_is_reported_and_leaves_no_view():
    """A panel whose ``open`` raises is reported by name and resolves to no
    view: the front goes without, the way a broken view renders generic."""

    class Broken(FakePanel):
        def open(self, ctx: Context, payload: str | None = None) -> PanelView:
            raise RuntimeError("no view today")

    ui, app, _ctx = server(Broken())
    assert ui._open_panel("fake", "run?") is None
    assert app.log == [("show_notice", ("(panel 'fake' failed to open: no view today)",))]
    assert ui._open_panel("missing") is None
    assert len(app.log) == 1, "a missing panel is the caller's to report, once"


async def test_a_registry_that_raises_is_reported_and_reads_as_no_panels():
    """A contributor whose ``panels`` raises fails open: one notice, no
    panels -- and the next read asks again."""

    def broken() -> list[object]:
        raise RuntimeError("registry down")

    ctx = cast(Context, SimpleNamespace(hook=SimpleNamespace(panels=broken)))
    ui = ChatUI()
    ui._ctx = ctx
    app = RecordingFront()
    ui._app = cast(ChatApp, app)
    ui._ready.set()
    assert ui._panel("fake") is None
    assert ui._panel("fake") is None
    assert app.log == [("show_notice", ("(panels failed: registry down)",))] * 2
