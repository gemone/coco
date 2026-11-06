"""The textual front: widget wiring, the input seam, the approval modal.

textual's pilot runs the app on the test's own asyncio loop, and
``call_from_thread`` refuses a same-thread call -- so these tests drive the
plain-method half of the seam directly (``show_*``, ``ask_approval``, key
handlers). The thread crossing itself lives in ``ChatUI`` and ``Bridge``,
covered by their own tests.
"""

import io
from collections.abc import Callable, Mapping
from typing import cast

#: The user rail glyph (U+276F), built from its code point because the lint
#: reads the literal as ambiguous.
USER_GLYPH = chr(0x276F)

import pytest
from coco.agent.bridge import Bridge
from coco.agent.tui import (
    AddModelScreen,
    AgentBlock,
    ApprovalScreen,
    ChatApp,
    ChatUI,
    CommandPanel,
    MenuPanel,
    NoticeBlock,
    ToolBlock,
    UserBlock,
    _args_summary,
    _suggest_name,
)
from coco.api.models import Event, EventKind
from coco.core.crypto import is_encrypted
from coco.core.paths import config_file, credentials_file
from coco.core.toml import read_toml
from rich.console import Console
from rich.text import Text
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    """textual runs on asyncio; the pilot needs the same backend."""
    return "asyncio"


def queued(bridge: Bridge) -> list[tuple[str, object]]:
    """A snapshot of the bridge's queue -- the trio side sees it via receive."""
    return list(bridge._pending)


def transcript(app: ChatApp) -> VerticalScroll:
    """The scrollable transcript container."""
    return app.query_one("#log", VerticalScroll)


def blocks(app: ChatApp) -> list[Static]:
    """The transcript's blocks in mount order, without the banner."""
    return [
        child
        for child in transcript(app).children
        if isinstance(child, Static) and not child.has_class("banner")
    ]


def block_text(block: Static) -> str:
    """One block's rendered text: plain Text renders directly, Markdown and the
    tool rail's two-column grid through a Rich console."""
    content = block.content
    if isinstance(content, Text):
        return str(content)
    console = Console(
        width=120, record=True, file=io.StringIO(), color_system=None, force_terminal=False
    )
    console.print(content)
    return console.export_text()


def tool_blocks(app: ChatApp) -> list[ToolBlock]:
    """Only the tool blocks, in mount order."""
    return [block for block in blocks(app) if isinstance(block, ToolBlock)]


def status_text(app: ChatApp) -> str:
    """The context line's rendered text: the model label left, turn state right."""
    return block_text(app.query_one("#status", Static))


def menu_panel(app) -> MenuPanel | None:
    """The inline menu while it is mounted; None when docked away."""
    found = list(app.query(MenuPanel))
    return found[0] if found else None


def command_panel(app) -> CommandPanel | None:
    """The slash completion panel while it is mounted; None when docked away."""
    found = list(app.query(CommandPanel))
    return found[0] if found else None


def command_names(app) -> list[str]:
    """The completion rows' bare names, in list order."""
    panel = command_panel(app)
    assert panel is not None
    options = panel.query_one(OptionList)
    return [str(options.get_option_at_index(i).id) for i in range(options.option_count)]


#: The catalogue ``ChatUI.setup`` hands the app: front built-ins, drive
#: built-ins, then plugin commands.
COMMANDS = [
    ("menu", "open the menu"),
    ("model", "switch the model config"),
    ("quit", "leave the session"),
    ("tools", "list the aggregated toolset"),
]


async def open_menu(pilot) -> None:
    """The unified entry: the /menu line, typed into the prompt."""
    await pilot.press(*"/menu")
    await pilot.press("enter")
    await pilot.pause()


async def test_compose_mounts_the_transcript_and_prompt():
    """The screen is the two surfaces that matter: a scrollable transcript to
    render blocks into, an input to type at."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        assert transcript(app) is not None
        assert app.query_one(Input) is not None


async def test_the_layout_is_the_conversation_a_framed_editor_and_a_status_bar():
    """Top to bottom: the conversation owns the head, then the framed editor,
    then the status bar -- three distinct zones, no rule or hint furniture."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        children = list(app.screen.children)
        assert [child.id for child in children] == ["log", "prompt-row", "status"]
        assert isinstance(children[0], VerticalScroll)
        assert isinstance(children[1], Horizontal)
        assert not app.query("#hints") and not app.query("Footer")


async def test_the_prompt_is_an_accent_glyph_and_a_borderless_input():
    """The input line is a two-column rail: the accent glyph then a one-row
    Input with no border, focused for typing."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt", Static)
        assert str(prompt.content) == f"{USER_GLYPH} "
        inp = app.query_one(Input)
        assert not inp.styles.border_top[0]
        assert inp.size.height == 1
        assert app.focused is inp


async def test_the_prompt_placeholder_belongs_to_an_empty_session():
    """The design's placeholder shows only until the transcript gets its first
    conversation block; the mount-time banner does not count."""
    app = ChatApp(Bridge())
    async with app.run_test():
        inp = app.query_one(Input)
        assert inp.placeholder
        app.show_user("hi")
        assert inp.placeholder == ""


async def test_a_submitted_line_crosses_the_bridge_and_clears_the_input():
    """Typing then enter hands the drive one raw line; the prompt empties."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        assert queued(bridge) == [("line", "hi")]
        assert app.query_one(Input).value == ""


async def test_a_submitted_line_echoes_into_the_transcript():
    """The prompt clears on submit, so the front renders the question itself;
    slash commands stay out -- the drive answers them with notices."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        echoed = blocks(app)[-1]
        assert isinstance(echoed, UserBlock)
        assert block_text(echoed) == f"{USER_GLYPH} hi"
        await pilot.press(*"/tools")
        await pilot.press("enter")
        # the banner legitimately names /tools; the echo (a user block) must not exist
        assert not any(block_text(block) == f"{USER_GLYPH} /tools" for block in blocks(app))


async def test_show_methods_append_to_the_transcript():
    """Every render entry point lands a block; a tool completion updates its
    running block instead of appending one."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        before = len(blocks(app))
        app.show_user("hello")
        app.show_assistant("echo: hello")
        app.show_tool({"call": "t1", "tool": "t", "args": '{"a": 1}'})
        app.show_tool({"call": "t1", "tool": "t", "result": "ok"})
        app.show_notice("model -> echo")
        assert len(blocks(app)) == before + 4


async def test_ctrl_c_queues_a_cancel():
    """The cancel binding reaches the drive's watcher through the bridge."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        assert ("cancel", None) in queued(bridge)


async def test_ctrl_d_closes_the_bridge_and_exits_cleanly():
    """ctrl+d is the polite exit: the bridge closes, the app leaves."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+d")
    assert bridge.closed()


async def test_the_approval_modal_answers_through_the_bridge():
    """An ask pushes the modal; y answers True, escape answers False. While the
    modal holds the floor the ribbon waits; the answer flips it to thinking."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.ask_approval('t {"x": 1}')
        await pilot.pause()
        assert "⚠ waiting for approval" in status_text(app)
        await pilot.press("y")
        assert ("answer", True) in queued(bridge)
        assert "⠋ thinking" in status_text(app)

        app.ask_approval('t {"x": 1}')
        await pilot.pause()
        await pilot.press("escape")
        assert ("answer", False) in queued(bridge)

        app.ask_approval('t {"x": 1}')
        await pilot.pause()
        await pilot.press("n")
        assert ("answer", False) in queued(bridge)


async def test_the_approval_modal_renders_its_question_and_hint():
    """A long preview must not collapse the modal: the container takes a real
    width and height, titles the tool, wraps the full question and ends with
    the muted key hint."""
    bridge = Bridge()
    app = ChatApp(bridge)
    question = "run_command  " + "x" * 200
    async with app.run_test(size=(100, 30)) as pilot:
        app.ask_approval(question)
        await pilot.pause()
        assert isinstance(app.screen, ApprovalScreen)
        box = app.screen.query_one("#approval")
        assert box.size.height >= 4
        assert 0 < box.size.width <= 80
        assert box.border_title == "approve run_command"
        rendered = app.screen.query_one("#approval-question", Static)
        assert str(rendered.content) == question
        assert rendered.size.height > 1, "the long question wraps"
        hint = app.screen.query_one("#approval-hint", Static)
        assert str(hint.content) == "y allow    n deny    esc deny"
        await pilot.press("y")
        assert ("answer", True) in queued(bridge)


async def test_the_session_opens_empty_with_a_ready_ribbon():
    """The head of the screen belongs to the conversation, so a fresh session
    starts with no blocks at all; the ribbon sinks to the bottom at ready,
    labelled with the echo front."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        assert not transcript(app).children
        assert status_text(app).strip().startswith("echo")
        assert status_text(app).strip().endswith("ready")


async def test_the_ribbon_tracks_the_turn_state():
    """Turn events walk the right side: thinking, the running tool, thinking
    again, ready on the reply."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.turn_started()
        assert "⠋ thinking" in status_text(app)

        app.tool_started("x")
        assert "▸ running x" in status_text(app)

        app.tool_finished()
        assert "⠋ thinking" in status_text(app)

        app.turn_finished()
        assert status_text(app).strip().endswith("ready")


async def test_the_ribbon_counts_seconds_since_the_turn_started():
    """The elapsed field is mm:ss from TURN_STARTED -- the first seconds of a
    turn read 0:0x, and tool states keep the same clock running."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        assert "  0:0" in status_text(app)
        app.tool_started("x")
        assert "▸ running x  0:0" in status_text(app)


async def test_the_ribbon_names_the_echo_front():
    """With no provider selected the left half is just ``echo``."""
    app = ChatApp(Bridge())
    async with app.run_test():
        assert status_text(app).strip().startswith("echo")


async def test_the_ribbon_with_no_selection_says_so():
    """A provider front starts with no config selected -- no configuration
    default exists -- and the ribbon says exactly that."""
    app = ChatApp(Bridge(), provider="openai", entries=[("deepseek", "deepseek-flash")])
    async with app.run_test():
        assert status_text(app).strip().startswith("openai  (no model selected)")


async def test_the_ribbon_names_the_selected_config_and_wire_model():
    """A provider front shows provider, selected config name and its wire
    model, two spaces between segments."""
    app = ChatApp(Bridge(), provider="openai", entries=[("deepseek", "deepseek-flash")])
    async with app.run_test():
        app.show_model("deepseek")
        assert status_text(app).strip().startswith("openai  deepseek (deepseek-flash)")


async def test_show_model_repaints_the_label_from_the_entries():
    """The drive's /model choice maps back to the entry's wire model; None
    clears the selection; an unknown name shows verbatim."""
    app = ChatApp(
        Bridge(),
        provider="openai",
        entries=[("fast", "gpt-4o-mini"), ("big", "gpt-4o")],
    )
    async with app.run_test():
        app.show_model("fast")
        assert status_text(app).strip().startswith("openai  fast (gpt-4o-mini)")

        app.show_model("big")
        assert status_text(app).strip().startswith("openai  big (gpt-4o)")

        app.show_model(None)
        assert status_text(app).strip().startswith("openai  (no model selected)")

        app.show_model("mystery")
        label = status_text(app).strip()
        assert label.startswith("openai  mystery")
        assert "(" not in label


class RecordingApp:
    """A ChatApp stand-in: records every method call ``_to_app`` would cross."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def call_from_thread(self, fn: Callable[..., object], *args: object) -> None:
        self.calls.append((getattr(fn, "__name__", "?"), args))

    def turn_started(self) -> None: ...

    def tool_started(self, tool: str) -> None: ...

    def tool_finished(self) -> None: ...

    def turn_finished(self) -> None: ...

    def show_tool(self, detail: Mapping[str, str]) -> None: ...

    def show_assistant(self, text: str) -> None: ...


async def test_render_drives_the_tui_sequence():
    """``ChatUI._render`` emits the exact sequence the TUI paints -- the ribbon
    state per event, the tool lines, the reply."""
    ui = ChatUI()
    app = RecordingApp()
    ui._app = cast(ChatApp, app)

    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": '{"a": 1}'}))
    await ui._render(Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "t", "result": "ok"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))

    assert app.calls == [
        ("turn_started", ()),
        ("show_tool", ({"tool": "t", "args": '{"a": 1}'},)),
        ("tool_started", ("t",)),
        ("show_tool", ({"tool": "t", "result": "ok"},)),
        ("tool_finished", ()),
        ("show_assistant", ("echo: hi",)),
        ("turn_finished", ()),
    ]


async def test_history_walks_submitted_lines():
    """ctrl+p steps back through the ring (newest first), ctrl+n steps forward,
    and the bottom restores the draft the walk displaced."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        inp = app.query_one(Input)
        await pilot.press(*"one")
        await pilot.press("enter")
        await pilot.press(*"two")
        await pilot.press("enter")
        await pilot.press("ctrl+p")
        assert inp.value == "two"
        await pilot.press("ctrl+p")
        assert inp.value == "one"
        await pilot.press("ctrl+n")
        assert inp.value == "two"
        await pilot.press("ctrl+n")
        assert inp.value == ""


async def test_adjacent_duplicate_submits_ring_once():
    """A submit equal to the newest entry is not stored again: two ctrl+p from
    the bottom step onto two, then one."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        inp = app.query_one(Input)
        await pilot.press(*"one")
        await pilot.press("enter")
        for _ in range(2):
            await pilot.press(*"two")
            await pilot.press("enter")
        await pilot.press("ctrl+p")
        assert inp.value == "two"
        await pilot.press("ctrl+p")
        assert inp.value == "one"


async def test_the_transcript_lays_blocks_in_order():
    """The user block opens the turn, the tool block follows it, the reply
    closes -- one widget each, in mount order."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.show_user("hello")
        app.show_tool({"call": "t1", "tool": "t", "args": '{"a": 1}'})
        app.show_tool({"call": "t1", "tool": "t", "result": "ok"})
        app.show_assistant("echo: hello")
        assert [type(block) for block in blocks(app)] == [UserBlock, ToolBlock, AgentBlock]
        assert block_text(blocks(app)[0]) == f"{USER_GLYPH} hello"
        assert block_text(blocks(app)[1]).startswith("● t  1")
        assert "echo: hello" in block_text(blocks(app)[2])


async def test_the_block_grammar_and_the_in_place_tool_lifecycle():
    """The five entry points render the rail's block grammar; a completion
    updates the running block instead of appending a second one."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.show_user("hello")
        app.show_assistant("echo: hello")
        app.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "pytest -q"}'})
        running = tool_blocks(app)[0]
        assert running.state == "running"
        assert block_text(running) == "▸ run_command  pytest -q"

        app.show_tool({"call": "t1", "tool": "run_command", "result": "exit 1\nstdout:"})
        app.show_notice("model -> echo")

        assert [type(block) for block in blocks(app)] == [
            UserBlock,
            AgentBlock,
            ToolBlock,
            NoticeBlock,
        ]
        assert block_text(blocks(app)[0]) == f"{USER_GLYPH} hello"
        assert "echo: hello" in block_text(blocks(app)[1])
        tool = blocks(app)[2]
        assert isinstance(tool, ToolBlock)
        assert tool is running, "the completion paints the same widget"
        assert tool.state == "done"
        assert block_text(tool).startswith("● run_command  pytest -q")
        assert "exit 1" in block_text(tool)
        assert block_text(blocks(app)[3]) == "⚠ model -> echo"


async def test_results_pair_with_their_call_id_inside_one_batch():
    """Two starts of the same tool, one finish: only that call's block settles;
    the other stays running until its own result arrives."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.show_tool({"call": "t1", "tool": "read", "args": '{"path": "one"}'})
        app.show_tool({"call": "t2", "tool": "read", "args": '{"path": "two"}'})
        app.show_tool({"call": "t2", "tool": "read", "result": "ok"})
        first, second = tool_blocks(app)
        assert first.call_id == "t1"
        assert first.state == "running"
        assert first.args_summary == "one"
        assert second.call_id == "t2"
        assert second.state == "done"
        assert second.args_summary == "two"
        app.show_tool({"call": "t1", "tool": "read", "result": "ok"})
        assert first.state == "done"


async def test_tool_results_without_a_call_pair_by_tool_name():
    """Line-mode-shaped events still pair: a finish updates the last running
    block of the same tool; with none, it lands a completed block directly."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.show_tool({"tool": "t", "args": '{"a": 1}'})
        app.show_tool({"tool": "t", "result": "ok"})
        assert len(tool_blocks(app)) == 1
        assert tool_blocks(app)[0].state == "done"

        app.show_tool({"tool": "u", "result": "exit 0"})
        assert len(tool_blocks(app)) == 2
        late = tool_blocks(app)[1]
        assert late.tool == "u"
        assert late.state == "done"
        assert "exit 0" in block_text(late)


async def test_a_failed_tool_shows_its_reason_on_the_rail():
    """An error result flips the rail to failed and surfaces the reason; the
    unknown-tool refusal is a failure too."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.show_tool({"call": "t1", "tool": "read_file", "args": '{"path": "missing.txt"}'})
        app.show_tool({"call": "t1", "tool": "read_file", "result": "(error: boom)"})
        failed = tool_blocks(app)[0]
        assert failed.state == "failed"
        assert failed.result == "(error: boom)"
        assert block_text(failed).startswith("✕ read_file  missing.txt")
        assert "boom" in block_text(failed)

        app.show_tool({"tool": "nope", "result": "(unknown tool: nope)"})
        assert tool_blocks(app)[1].state == "failed"


async def test_ctrl_t_folds_the_latest_tool_result():
    """A completed result folds to one dim summary line; ctrl+t unfolds the
    stored text, folds it back, and follows the latest completion."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_tool({"call": "t1", "tool": "run", "args": '{"command": "pytest"}'})
        app.show_tool(
            {"call": "t1", "tool": "run", "result": "exit 1\nline two\nline three"}
        )
        first = tool_blocks(app)[0]
        assert not first.expanded
        assert "3 lines" in block_text(first)
        assert "line two" not in block_text(first)

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert first.expanded
        assert "3 lines" in block_text(first)
        assert "  │ line two" in block_text(first)

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert not first.expanded
        assert "line two" not in block_text(first)

        app.show_tool({"call": "t2", "tool": "read", "result": "alpha\nbeta"})
        first, second = tool_blocks(app)
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert second.expanded
        assert not first.expanded
        assert "  │ alpha" in block_text(second)


async def test_args_summary_takes_the_first_value_and_clips():
    """The rail's summary is the first key's value, clipped to the rail width;
    unparsable arguments fall back to their raw text; no arguments is empty."""
    assert _args_summary('{"x": 1, "y": 2}') == "1"
    assert _args_summary('{"long": "' + "a" * 30 + '"}') == "a" * 23 + "…"
    assert _args_summary("not json") == "not json"
    assert _args_summary("x" * 30) == "x" * 23 + "…"
    assert _args_summary("{}") == ""
    assert _args_summary("") == ""


# --- the model menu and the add-model form ------------------------------------


async def test_tab_opens_the_menu_and_escape_closes_it():
    """The /menu line docks the menu above the editor -- no screen covers the
    conversation -- and escape takes it down again; tab is not an entry."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("tab")
        await pilot.pause()
        assert menu_panel(app) is None
        assert app.focused is app.query_one(Input), "tab must not steal the prompt"
        await open_menu(pilot)
        assert menu_panel(app) is not None
        assert not isinstance(app.screen, ModalScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert menu_panel(app) is None


async def test_a_modal_keeps_the_menu_from_opening_beneath_it():
    """The entry is guarded: with the form (a modal) on screen, nothing opens
    the panel beneath it."""
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai")
    async with app.run_test() as pilot:
        app.push_screen(AddModelScreen(app, "openai"))
        await pilot.pause()
        app.toggle_menu()
        await pilot.pause()
        assert isinstance(app.screen, AddModelScreen)
        assert menu_panel(app) is None


async def test_the_menu_lists_rows_and_a_model_row_sends_the_slash_line():
    """Rows: the provider's named configs (no default marker), echo, add, then
    the other providers -- configured ones as switch rows, the rest as add
    rows; a model row queues the drive's /model line and closes the menu."""
    bridge = Bridge()
    app = ChatApp(
        bridge,
        provider="openai",
        entries=[("fast", "gpt-4o-mini")],
        configured={"openai-responses", "anthropic"},
    )
    async with app.run_test() as pilot:
        await open_menu(pilot)
        menu = menu_panel(app)
        assert menu is not None
        options = menu.query_one(OptionList)
        ids = [options.get_option_at_index(i).id for i in range(options.option_count)]
        assert ids == [
            "model:fast",
            "echo",
            "add",
            "provider:openai-responses",
            "provider:anthropic",
        ]
        first = str(options.get_option_at_index(0).prompt)
        assert first == "openai · fast (gpt-4o-mini)"
        assert all(
            "default" not in str(options.get_option_at_index(i).prompt)
            for i in range(options.option_count)
        ), "no configuration default exists, so no row is marked"
        await pilot.press("enter")  # the first row, model:fast, is highlighted
        await pilot.pause()
        assert queued(bridge) == [("line", "/model fast")]
        assert menu_panel(app) is None


async def test_the_echo_and_provider_rows_ask_for_restarts():
    """echo restarts into the bundled agent profile; a provider row restarts
    into that provider's profile -- both through the bridge's restart channel,
    which closes the bridge the receive loop reads."""
    for index, expected in ((1, "agent"), (4, "anthropic")):
        bridge = Bridge()
        app = ChatApp(
            bridge,
            provider="openai",
            entries=[("fast", "gpt-4o-mini")],
            configured={"openai-responses", "anthropic"},
        )
        async with app.run_test() as pilot:
            await open_menu(pilot)
            for _ in range(index):
                await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            assert bridge.restart_profile == expected
            assert bridge.restart_model is None, "a provider switch selects no config"
            assert bridge.closed()


async def test_the_menu_opens_only_on_first_run():
    """A normal mount lands on the prompt; with nothing configured the front
    opens on the menu instead, with a notice saying why, and escape still
    leaves a working prompt behind."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert menu_panel(app) is None

    first = ChatApp(Bridge(), open_menu=True)
    async with first.run_test() as pilot:
        await pilot.pause()
        assert menu_panel(first) is not None
        assert any(
            "no model provider configured" in block_text(block) for block in blocks(first)
        )
        await pilot.press("escape")
        await pilot.pause()
        assert menu_panel(first) is None


async def test_the_add_rows_push_the_form():
    """On a provider front the add row opens the form for the active provider;
    on the echo front there is no echo row to restart into itself, and every
    other provider shows up as an add row until its section parses."""
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai", entries=())
    async with app.run_test() as pilot:
        await open_menu(pilot)
        await pilot.press("enter")  # row 0 is echo (no model rows without entries)
        await pilot.pause()
        assert bridge.restart_profile == "agent"  # echo on a provider front is a switch
        assert bridge.restart_model is None
        bridge2 = Bridge()
        app2 = ChatApp(bridge2, provider="openai", entries=())
        async with app2.run_test() as pilot2:
            await open_menu(pilot2)
            await pilot2.press("down")  # past echo, onto "add"
            await pilot2.press("enter")
            await pilot2.pause()
            form = app2.screen
            assert isinstance(form, AddModelScreen)
            assert form._provider == "openai"

    echo_app = ChatApp(Bridge(), configured={"anthropic"})
    async with echo_app.run_test() as pilot:
        await open_menu(pilot)
        menu = menu_panel(echo_app)
        assert menu is not None
        options = menu.query_one(OptionList)
        ids = [options.get_option_at_index(i).id for i in range(options.option_count)]
        assert ids == [
            "add:openai",
            "add:openai-responses",
            "provider:anthropic",
        ]
        await pilot.press("enter")  # row 0 is add:openai
        await pilot.pause()
        assert isinstance(echo_app.screen, AddModelScreen)
        assert echo_app.screen._provider == "openai"


async def test_the_form_saves_config_credentials_and_asks_for_the_restart(coco_home):
    """A filled form lands a config entry plus an encrypted credential and asks
    the cli loop for the provider restart with the new config selected; no
    default is written -- none exists."""
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai")
    async with app.run_test() as pilot:
        app.push_screen(AddModelScreen(app, "openai"))
        await pilot.pause()
        await pilot.press(*"probe")
        await pilot.press("enter")  # name -> model id
        await pilot.press(*"gpt-4o-mini")
        await pilot.press("enter")  # model id -> base url
        await pilot.press(*"https://gw.example.com/v1")
        await pilot.press("enter")  # base url -> api key
        await pilot.press(*"sk-dummy")
        await pilot.press("enter")  # the last field submits
        await pilot.pause()

    text = (coco_home / "config.toml").read_text()
    assert "[openai.models.probe]" in text
    assert 'model = "gpt-4o-mini"' in text
    assert 'base_url = "https://gw.example.com/v1"' in text
    assert "default" not in text, "the save writes no default"
    creds = read_toml(credentials_file())
    assert is_encrypted(str(creds["openai_api_key"]))
    assert bridge.restart_profile == "openai"
    assert bridge.restart_model == "probe", "the new config comes back selected"


async def test_the_form_validates_before_writing_anything(coco_home):
    """An empty model id keeps the form up with the reason shown; no config, no
    credential, no restart."""
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai")
    async with app.run_test() as pilot:
        app.push_screen(AddModelScreen(app, "openai"))
        await pilot.pause()
        await pilot.press(*"probe")
        await pilot.press("enter")
        await pilot.press("enter")  # model id left empty
        await pilot.press("enter")  # base url left empty
        await pilot.press(*"sk-dummy")
        await pilot.press("enter")  # submit with no model id
        await pilot.pause()
        form = app.screen
        assert isinstance(form, AddModelScreen)
        assert form.query_one("#error", Static).content != ""
        assert not (coco_home / "config.toml").exists()
        assert not (coco_home / "credentials.toml").exists()
        assert bridge.restart_profile is None
        assert bridge.restart_model is None


async def test_the_form_keeps_unrelated_sections_and_other_models(coco_home):
    """The save rewrites the whole user config, so what it does not know about
    survives: an unrelated section, another provider's model, and the set
    default stay exactly as they were."""
    (coco_home / "config.toml").write_text(
        '[unrelated]\nx = 1\n\n[openai]\ndefault = "old"\n\n'
        '[openai.models.old]\nmodel = "gpt-3.5-turbo"\n'
    )
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai")
    async with app.run_test() as pilot:
        app.push_screen(AddModelScreen(app, "openai"))
        await pilot.pause()
        await pilot.press(*"probe")
        await pilot.press("enter")
        await pilot.press(*"gpt-4o-mini")
        await pilot.press("enter")
        await pilot.press("enter")  # no base url
        await pilot.press(*"sk-dummy")
        await pilot.press("enter")
        await pilot.pause()

    raw = read_toml(config_file())
    assert set(raw) == {"unrelated", "openai"}
    assert raw["openai"]["default"] == "old"
    assert set(raw["openai"]["models"]) == {"old", "probe"}
    assert raw["openai"]["models"]["probe"] == {"model": "gpt-4o-mini"}


async def test_preset_rows_open_the_form_prefilled():
    """A preset row carries provider and model into the form, suggests a config
    name (numbered past taken names) and marks the key optional when the
    provider already has a stored credential."""
    bridge = Bridge()
    app = ChatApp(
        bridge,
        presets=[("openai", "gpt-4o-mini", "fast and cheap"), ("anthropic", "claude-sonnet-5-5", "")],
        names={"openai": frozenset({"gpt-4o-mini"})},
        has_key={"openai": True},
    )
    async with app.run_test() as pilot:
        await open_menu(pilot)
        menu = menu_panel(app)
        assert menu is not None
        options = menu.query_one(OptionList)
        ids = [options.get_option_at_index(i).id for i in range(options.option_count)]
        assert ids[:2] == ["preset:openai:gpt-4o-mini", "preset:anthropic:claude-sonnet-5-5"]
        await pilot.press("enter")  # the first preset row
        await pilot.pause()
        form = app.screen
        assert isinstance(form, AddModelScreen)
        assert form._provider == "openai"
        assert form.query_one("#model", Input).value == "gpt-4o-mini"
        assert form.query_one("#name", Input).value == "gpt-4o-mini-2"  # deduped
        assert "stored" in str(form.query_one("#key", Input).placeholder)


async def test_a_stored_credential_lets_the_form_skip_the_key(coco_home):
    """With key_saved the empty key is legal and nothing is written to the
    credentials file -- the provider keeps the credential it already has."""
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai")
    async with app.run_test() as pilot:
        app.push_screen(
            AddModelScreen(app, "openai", model="gpt-4o", name="big", key_saved=True)
        )
        await pilot.pause()
        await pilot.press("enter")  # name prefilled
        await pilot.press("enter")  # model prefilled
        await pilot.press("enter")  # base empty
        await pilot.press("enter")  # key empty, allowed
        await pilot.pause()

    raw = read_toml(config_file())
    assert raw["openai"]["models"]["big"] == {"model": "gpt-4o"}
    assert not credentials_file().exists()
    assert bridge.restart_profile == "openai"
    assert bridge.restart_model == "big"


def test_suggested_names_fold_and_number():
    """model ids become config names: lowercase, foreign characters to dashes,
    numbered past collisions."""
    assert _suggest_name("GPT-4o.Mini", frozenset()) == "gpt-4o-mini"
    assert _suggest_name("gpt-4o-mini", frozenset({"gpt-4o-mini"})) == "gpt-4o-mini-2"
    assert _suggest_name("gpt-4o-mini", frozenset({"gpt-4o-mini", "gpt-4o-mini-2"})) == (
        "gpt-4o-mini-3"
    )


async def test_a_broken_credentials_file_keeps_the_form_up(coco_home):
    """Saving touches two files on the TUI thread; a file error must surface
    in the form, not kill the front -- a dead TUI thread leaves the trio side
    waiting on the bridge forever."""
    (coco_home / "credentials.toml").write_text("this is not toml [")
    bridge = Bridge()
    app = ChatApp(bridge, provider="openai")
    async with app.run_test() as pilot:
        app.push_screen(AddModelScreen(app, "openai", model="gpt-4o", name="big"))
        await pilot.pause()
        await pilot.press("enter")  # name prefilled
        await pilot.press("enter")  # model prefilled
        await pilot.press("enter")  # base empty
        await pilot.press(*"sk-dummy")
        await pilot.press("enter")
        await pilot.pause()
        form = app.screen
        assert isinstance(form, AddModelScreen)
        assert "cannot save" in str(form.query_one("#error", Static).content)
        assert bridge.restart_profile is None
        assert bridge.restart_model is None
        assert not bridge.closed()


async def test_the_echo_front_names_the_configured_providers():
    """Echo stays the front when no profile selects a provider, even with one
    configured; the transcript says so instead of passing echo off as the
    configured model."""
    app = ChatApp(Bridge(), configured={"openai"})
    async with app.run_test() as pilot:
        await pilot.pause()
        assert any(
            "echo model in use" in block_text(block) and "openai" in block_text(block)
            for block in blocks(app)
        )


async def test_a_denied_call_shows_as_a_failed_rail_block():
    """A refusal is a finished-with-result event like any other: the rail
    shows the attempted call and the reason it never ran."""
    app = ChatApp(Bridge(), provider="openai")
    async with app.run_test() as pilot:
        app.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "rm -rf /"}'})
        app.show_tool({"call": "t1", "tool": "run_command", "result": "(denied by operator)"})
        await pilot.pause()
        block = tool_blocks(app)[0]
        assert block.state == "failed"
        assert "denied by operator" in block_text(block)


async def test_a_narrow_terminal_drops_the_right_aligned_meta():
    """Under the width threshold the rail keeps glyph and text; exit codes and
    the ribbon's state give way to width instead of wrapping."""
    narrow = ChatApp(Bridge(), provider="openai")
    async with narrow.run_test(size=(50, 20)) as pilot:
        narrow.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "x"}'})
        narrow.show_tool({"call": "t1", "tool": "run_command", "result": "exit 0"})
        await pilot.pause()
        text = block_text(tool_blocks(narrow)[0])
        assert "run_command" in text and "exit 0" not in text
        assert "ready" not in block_text(narrow.query_one("#status", Static))

    wide = ChatApp(Bridge(), provider="openai")
    async with wide.run_test(size=(100, 30)) as pilot:
        wide.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "x"}'})
        wide.show_tool({"call": "t1", "tool": "run_command", "result": "exit 0"})
        await pilot.pause()
        assert "exit 0" in block_text(tool_blocks(wide)[0])
        assert "ready" in block_text(wide.query_one("#status", Static))


def test_no_color_maps_semantics_to_weight(monkeypatch):
    """NO_COLOR trades every colour for weight or plain text; the glyphs keep
    carrying the meaning."""
    monkeypatch.setenv("NO_COLOR", "1")
    app = ChatApp(Bridge())

    assert app._token("accent", "cyan") == "bold"
    assert app._token("text-muted", "dim") == "dim"
    assert app._token("success", "green") == ""
    assert app._token("error", "red") == "bold"


async def test_the_menu_line_opens_the_inline_panel_and_tab_toggles_it():
    """``/menu`` is the unified entry next to tab: the line never reaches the
    drive, the panel docks above the editor, and tab closes what tab opened."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"/menu")
        await pilot.press("enter")
        await pilot.pause()
        assert menu_panel(app) is not None
        assert queued(bridge) == [], "the menu line is the front's own"
        app.toggle_menu()
        await pilot.pause()
        assert menu_panel(app) is None


# --- slash completion ---------------------------------------------------------


async def test_a_slash_shows_every_command_and_the_word_narrows_it():
    """A bare slash word opens the candidate list; typing on filters by prefix,
    and a word no command starts with closes it."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        assert command_panel(app) is not None
        assert command_names(app) == ["menu", "model", "quit", "tools"]

        await pilot.press("t", "o")
        await pilot.pause()
        assert command_names(app) == ["tools"]

        await pilot.press("z")
        await pilot.pause()
        assert command_panel(app) is None


async def test_a_space_after_the_slash_closes_the_completion():
    """The panel is for the bare command word; the first space ends that state
    and takes the list down."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        assert command_panel(app) is not None
        await pilot.press("space")
        await pilot.pause()
        assert command_panel(app) is None


async def test_enter_accepts_the_highlighted_command_without_submitting():
    """Enter completes ``/to`` to ``/tools ``: nothing queued for the drive and
    no history entry -- the next enter owns submission."""
    bridge = Bridge()
    app = ChatApp(bridge, commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press(*"/to")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one(Input).value == "/tools "
        assert command_panel(app) is None
        assert queued(bridge) == []
        assert app._history == []


async def test_tab_accepts_the_highlighted_command():
    """Tab shares the accept path with enter and keeps its focus-swallowing
    job when no panel is up."""
    bridge = Bridge()
    app = ChatApp(bridge, commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press(*"/mo")
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        assert app.query_one(Input).value == "/model "
        assert command_panel(app) is None
        assert queued(bridge) == []
        assert app.focused is app.query_one(Input)


async def test_down_and_up_move_the_completion_highlight():
    """The app's arrow bindings walk the candidates while the panel is up; the
    menu's own list keeps its bindings when the panel is down."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        panel = command_panel(app)
        assert panel is not None
        assert panel.selected() == "menu"
        await pilot.press("down")
        assert panel.selected() == "model"
        await pilot.press("up")
        assert panel.selected() == "menu"


async def test_escape_closes_the_completion_panel():
    """Escape dismisses the list and leaves the typed word in the editor."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press(*"/to")
        await pilot.pause()
        assert command_panel(app) is not None
        await pilot.press("escape")
        await pilot.pause()
        assert command_panel(app) is None
        assert app.query_one(Input).value == "/to"


async def test_the_menu_and_the_completion_never_coexist():
    """Opening the menu takes the completion panel down; a subsequent accept
    path cannot run against a hidden list."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        assert command_panel(app) is not None
        app.toggle_menu()
        await pilot.pause()
        assert command_panel(app) is None
        assert menu_panel(app) is not None


async def test_an_accepted_command_line_still_reaches_the_drive():
    """Completing ``/tools`` fills the editor; the following enter submits the
    line to the drive exactly as a typed command would."""
    bridge = Bridge()
    app = ChatApp(bridge, commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press(*"/tools")
        await pilot.pause()
        await pilot.press("enter")  # accept
        await pilot.pause()
        assert app.query_one(Input).value == "/tools "
        await pilot.press("enter")  # submit
        assert queued(bridge) == [("line", "/tools ")]


async def test_the_layout_aligns_chrome_with_the_editors_inner_column():
    """The kimi-style gutter: transcript and status sit two columns in, the
    same column the editor's text starts at inside its border; the editor box
    itself spans the full width."""
    app = ChatApp(Bridge(), provider="openai")
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_user("hi")
        await pilot.pause()
        block = blocks(app)[0]
        assert block.region.x == 2
        assert app.query_one("#status", Static).content_region.x == 2
        assert app.query_one("#prompt-row", Horizontal).region.x == 0


async def test_the_status_fold_hint_appears_only_with_a_result_to_fold():
    """A second status line carries ctrl+t only while a completed result can
    be folded or unfolded; with nothing to fold the line does not exist."""
    app = ChatApp(Bridge(), provider="openai")
    async with app.run_test(size=(100, 30)) as pilot:
        assert "ctrl+t" not in status_text(app)
        app.show_tool({"call": "t1", "tool": "read_file", "args": '{"path": "x"}'})
        app.show_tool({"call": "t1", "tool": "read_file", "result": "line"})
        await pilot.pause()
        assert "ctrl+t expand" in status_text(app)
        app.action_toggle_detail()
        await pilot.pause()
        assert "ctrl+t collapse" in status_text(app)
