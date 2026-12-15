"""The textual front: widget wiring, the input seam, the panel surfaces.

textual's pilot runs the app on the test's own asyncio loop, and
``call_from_thread`` refuses a same-thread call -- so these tests drive the
plain-method half of the seam directly (``show_*``, ``show_panel``, key
handlers). The thread crossing itself lives in ``ChatUI`` and ``Bridge``,
covered by their own tests.
"""

import base64
import io
import sys
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any, cast

#: The user rail glyph (U+276F), built from its code point because the lint
#: reads the literal as ambiguous.
USER_GLYPH = chr(0x276F)

#: A minimal PNG: the magic the attachment loader sniffs, plus padding to
#: give it a size worth rendering.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 4

import pytest
from msgspec.structs import replace
from coco.agent import attachments, panels, statusbar
from coco.agent.bridge import Bridge, Intent
from coco.agent.catalogue import choices
from coco.agent.panels import ADD, ADD_MODEL, MODEL, PROFILE, ModelPanel, SessionsPanel, _parse_params
from coco.agent.chatui import ChatUI, LineUI, _labels, session_list
from coco.agent.tui import (
    AgentBlock,
    BarSurface,
    ChatApp,
    ChangeCard,
    ChangeNotice,
    ChangeRail,
    CommandPanel,
    InfoPanel,
    NoticeBlock,
    OptionsPanel,
    PanelFormScreen,
    ReasoningBlock,
    ToolBlock,
    UserBlock,
    ViewerScreen,
    _LIVE_PAINT_LIMIT,
    _LIVE_TAIL_MARK,
    _args_summary,
    _char_count,
    _duration,
    _file_change,
    _meta_text,
)
from coco.api import (
    PanelAction,
    PanelField,
    PanelOption,
    PanelSpec,
    PanelView,
    SessionInfo,
    ToolView,
    UiSpec,
)
from coco.api.context import Context
from coco.api.models import Event, EventKind, ImagePart, Message, ToolCall
from coco.core.paths import config_file, credentials_file, status_file
from coco.core.yaml import read_yaml, write_yaml
from coco.tools.views import ToolViews
from conftest import RecordingFront
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static, TextArea

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    """textual runs on asyncio; the pilot needs the same backend."""
    return "asyncio"


@pytest.fixture(autouse=True)
def adapter_types(monkeypatch):
    """The adapter names the model panel's new-provider form offers and
    validates against, pinned so the real discovery never decides what a
    test accepts."""
    monkeypatch.setattr(panels, "_adapter_types", lambda: TYPES)


#: The provider configuration the tests seed into config.yaml; the dotted
#: model name is deliberate.
CATALOGUE: dict[str, Any] = {
    "provider": {
        "glm": {
            "type": "openai",
            "url": "https://gw.example.com/v1",
            "secret": "glm_api_key",
            "model": {
                "glm-5.3": {"id": "glm-4.5", "params": {"max_tokens": 8192}},
                "fast": {"id": "glm-4.5-flash"},
            },
        },
        "anthropic": {
            "type": "anthropic",
            "model": {"big": {"id": "claude-opus-5-5"}},
        },
    }
}

#: The adapters a test front offers the add-provider form.
TYPES = ("anthropic", "openai")

#: The ribbon labels over the test catalogue: selection id -> label.
LABELS = {choice.selection: choice.label for choice in choices(CATALOGUE)}

#: The add-model row for the test catalogue's first provider.
ADD_GLM = f"{ADD_MODEL}glm"


def labels_of(catalogue: Mapping[str, Any]) -> dict[str, str]:
    """The ribbon labels over a catalogue: every selection id and its label."""
    return {choice.selection: choice.label for choice in choices(catalogue)}


def chat(bridge: Bridge | None = None, **kwargs: Any) -> ChatApp:
    """A ``ChatApp`` over the test catalogue's ribbon labels."""
    return ChatApp(bridge or Bridge(), **{"labels": LABELS, **kwargs})


def seed_config(coco_home, catalogue: Mapping[str, Any] = CATALOGUE) -> None:
    """Write the catalogue to the user config, where the model panel reads it."""
    write_yaml(coco_home / "config.yaml", catalogue)


def queued(bridge: Bridge) -> list[tuple[str, object]]:
    """A snapshot of the bridge's queue -- the trio side sees it via receive."""
    return list(bridge._pending)


def intents(bridge: Bridge) -> list[Intent]:
    """The panel intents queued on the bridge, oldest first."""
    return [cast(Intent, value) for kind, value in queued(bridge) if kind == "intent"]


def model_server(app: ChatApp, panel: ModelPanel | None = None) -> ChatUI:
    """A ``ChatUI`` whose panel registry answers the real model panel --
    ``panel`` when the test needs its own -- over ``app``: the trio side of
    the panel server without the thread. The front stays "not ready", so every
    crossing onto the app thread queues the way a startup call does;
    ``call_from_thread`` refuses a same-thread call, and the pilot runs the
    app on this very loop."""
    ui = ChatUI()
    served: ModelPanel = panel or ModelPanel()
    registry = SimpleNamespace(panels=lambda: [(served,)])
    ui._ctx = cast(Context, SimpleNamespace(hook=registry))
    ui._app = app
    return ui


async def serve(bridge: Bridge, ui: ChatUI, app: ChatApp) -> None:
    """The panel server's step by hand: the oldest queued intent is handled
    against ``ui``'s registry and leaves the queue, as ``next_intent`` pops
    it, so what the panel sent through the host is what stays queued; then the
    crossings the handling queued are flushed onto the app, the way the mount
    hook flushes them."""
    intent = intents(bridge)[0]
    bridge._pending.remove(("intent", intent))
    await ui._handle(intent, cast(Context, ui._ctx), bridge, app)
    pending, ui._pending = ui._pending, []
    for method, args in pending:
        method(*args)


async def open_menu(pilot, app: ChatApp, bridge: Bridge, panel: ModelPanel | None = None) -> ChatUI:
    """The unified entry, the bare ``/model`` line, through the real server:
    the intent the front queues is handled, so the model panel's own view
    mounts over the configuration the test seeded."""
    ui = model_server(app, panel)
    await pilot.press(*"/model")
    await pilot.press("enter")
    await serve(bridge, ui, app)
    await pilot.pause()
    await pilot.pause()
    return ui


async def choose_row(pilot, app: ChatApp, value: str) -> None:
    """Walk the menu's highlight onto the row whose value is ``value`` and
    choose it."""
    for _ in range(option_values(app).index(value)):
        await pilot.press("down")
    await pilot.press("enter")


async def open_form(pilot, app: ChatApp, bridge: Bridge, value: str) -> ChatUI:
    """The add form over the real panel: ``value`` is the menu row asked for
    -- ``add:<provider>``, or ``add`` for a whole new provider -- chosen
    through the menu; the server hands the submission to the panel, whose
    form view mounts as the modal sheet."""
    ui = await open_menu(pilot, app, bridge)
    await choose_row(pilot, app, value)
    await serve(bridge, ui, app)
    await pilot.pause()
    assert isinstance(app.screen, PanelFormScreen)
    return ui


def form_error(app: ChatApp) -> str:
    """The form sheet's validation message; the sheet must be on screen."""
    assert isinstance(app.screen, PanelFormScreen)
    return str(app.screen.query_one("#form-error", Static).content)


def bar(question: str) -> PanelView:
    """A bar view shaped like the approval panel's: allow bound to ``y``,
    deny to ``n``, the tones the panel names."""
    return PanelView(
        kind="bar",
        title="approval",
        question=question,
        actions=(
            PanelAction("allow", "allow (y)", "approve", tone="success"),
            PanelAction("deny", "deny (n)", "refuse", tone="error"),
        ),
    )


def bar_button(app: ChatApp, value: str) -> Button:
    """The bar's button that submits ``value``; the bar must be up."""
    button = app.query_one("#approval-bar", BarSurface).button(value)
    assert button is not None, f"no button for {value!r} on the bar"
    return button


def transcript(app: ChatApp) -> VerticalScroll:
    """The scrollable transcript container."""
    return app.query_one("#log", VerticalScroll)


def blocks(app: ChatApp) -> list[Static]:
    """The transcript's blocks in mount order, without the banner or the
    transient thinking row."""
    return [
        child
        for child in transcript(app).children
        if isinstance(child, Static)
        and not child.has_class("banner")
        and not child.has_class("thinking-row")
    ]


def block_text(block: Static) -> str:
    """One block's rendered text: plain Text renders directly, Markdown and the
    tool rail's two-column grid through a Rich console."""
    content = block.content
    if isinstance(content, Text):
        return str(content)
    console = Console(width=120, record=True, file=io.StringIO(), color_system=None, force_terminal=False)
    console.print(content)
    return console.export_text()


def tool_blocks(app: ChatApp) -> list[ToolBlock]:
    """Only the tool blocks, in mount order."""
    return [block for block in blocks(app) if isinstance(block, ToolBlock)]


def status_text(app: ChatApp) -> str:
    """The context line's rendered text: the model label left, turn state right."""
    return block_text(app.query_one("#status", Static))


def menu_panel(app) -> OptionsPanel | None:
    """The floating model menu while it is mounted -- the options panel opened
    under the model panel's name; None when another panel stands or none."""
    panel = options_panel(app)
    return panel if panel is not None and panel.panel == MODEL else None


def menu_options(app) -> OptionList:
    """The menu's option list; the panel must be mounted."""
    panel = menu_panel(app)
    assert panel is not None
    return panel.query_one(OptionList)


def option_ids(app) -> list[str]:
    """The menu rows' ids, in list order: positions, never values."""
    options = menu_options(app)
    return [str(options.get_option_at_index(i).id) for i in range(options.option_count)]


def option_values(app) -> list[str]:
    """The menu rows' values, in list order, read from the widget's table --
    a ``provider/model`` or an add row's, the slash and all."""
    panel = menu_panel(app)
    assert panel is not None
    return list(panel._values)


def option_prompts(app) -> list[str]:
    """The menu rows' labels, in list order."""
    options = menu_options(app)
    return [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]


def command_panel(app) -> CommandPanel | None:
    """The slash completion panel while it is mounted; None when closed."""
    found = list(app.query(CommandPanel))
    return found[0] if found else None


def command_names(app) -> list[str]:
    """The completion rows' bare names, in list order."""
    panel = command_panel(app)
    assert panel is not None
    options = panel.query_one(OptionList)
    return [str(options.get_option_at_index(i).id) for i in range(options.option_count)]


#: The catalogue ``ChatUI.setup`` hands the app: the front's bare ``/model``
#: entry, the drive's built-ins, then plugin commands.
COMMANDS = [
    ("model", "switch the model, or pick one"),
    ("reload", "reload config and credentials"),
    ("sessions", "list, switch or start saved sessions"),
    ("compact", "fold old turns into a summary"),
    ("quit", "leave the session"),
    ("tools", "list the aggregated toolset"),
]


async def test_compose_mounts_the_transcript_and_prompt():
    """The screen is the two surfaces that matter: a scrollable transcript to
    render blocks into, an editor to type at."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        assert transcript(app) is not None
        assert app.query_one("#prompt-editor", TextArea) is not None


async def test_the_layout_is_the_conversation_a_framed_editor_and_a_status_bar():
    """Top to bottom: the conversation owns the head, then the attachment hint
    row (hidden until an image is attached), the approval bar (hidden until a
    call asks), the framed editor, then the status bar -- distinct zones, no
    rule furniture."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        children = list(app.screen.children)
        assert [child.id for child in children] == [
            "body",
            "attachment-hint",
            "approval-bar",
            "prompt-row",
            "status",
        ]
        body = children[0]
        assert isinstance(body, Horizontal)
        assert [child.id for child in body.children] == ["log", "changes-rail"]
        assert isinstance(body.children[0], VerticalScroll)
        assert isinstance(body.children[1], ChangeRail)
        assert not body.children[1].display, "the change rail waits for a change"
        assert isinstance(children[1], Static)
        assert isinstance(children[2], Vertical)
        assert not children[1].display, "the hint row stays hidden until an image is attached"
        assert not app.query("#hints") and not app.query("Footer")


async def test_the_completion_panel_floats_without_reflowing_the_transcript():
    """The slash completion is an overlay: opening it leaves the transcript's
    box untouched, and it sits above the prompt row."""
    app = ChatApp(
        Bridge(), commands=(("model", "switch the model"), ("reload", "reload config"))
    )
    async with app.run_test(size=(80, 24)) as pilot:
        log = app.query_one("#log")
        before = (log.region.y, log.region.height)
        editor = app.query_one("#prompt-editor", TextArea)
        editor.focus()
        await pilot.press("/")
        await pilot.pause()
        await pilot.pause()
        panel = command_panel(app)
        assert panel is not None
        assert (log.region.y, log.region.height) == before, "the transcript did not reflow"
        assert panel.region.bottom <= app.query_one("#prompt-row").region.y


async def test_the_menu_floats_without_reflowing_the_transcript(coco_home):
    """The model menu is an overlay too: the conversation behind it keeps its
    box instead of being squeezed by the panel."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test(size=(80, 24)) as pilot:
        log = app.query_one("#log")
        before = (log.region.y, log.region.height)
        await open_menu(pilot, app, bridge)
        panel = menu_panel(app)
        assert panel is not None
        assert (log.region.y, log.region.height) == before, "the transcript did not reflow"
        assert panel.region.bottom <= app.query_one("#prompt-row").region.y


async def test_the_menu_panel_renders_its_rows(coco_home):
    """The floating panel gives the option list a real box: the rows are laid
    out with height and render their labels (a collapsed list shows nothing).
    The menu is the model panel's own view, read from the configuration: with
    nothing configured, the add row is the one row."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test(size=(80, 24)) as pilot:
        await open_menu(pilot, app, bridge)
        options = menu_options(app)
        assert options.size.height == len(options.options) == 1
        assert "add provider" in options.render_line(0).text


async def test_the_completion_panel_renders_its_rows():
    """The completion list gets the same real box: its candidates are visible,
    not a zero-height overlay."""
    app = ChatApp(
        Bridge(), commands=(("model", "switch the model, or pick one"), ("reload", "reload config"))
    )
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one("#prompt-editor", TextArea).focus()
        await pilot.press("/")
        await pilot.pause()
        await pilot.pause()
        panel = command_panel(app)
        assert panel is not None
        options = panel.query_one(OptionList)
        assert options.size.height == 3, "two drive commands plus the front's export"
        assert "/export" in options.render_line(0).text


async def test_resizing_reanchors_the_menu_above_the_prompt(coco_home):
    """A terminal resize moves the prompt row: the open panel follows it
    instead of drifting over the editor."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test(size=(80, 24)) as pilot:
        await open_menu(pilot, app, bridge)
        panel = menu_panel(app)
        assert panel is not None
        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        await pilot.pause()
        assert panel.region.bottom <= app.query_one("#prompt-row").region.y


async def test_the_floating_panels_inset_two_columns_on_both_sides(coco_home):
    """The panels align with the row's content box: the documented two-column
    gutter on each side, no wider, no narrower."""
    bridge = Bridge()
    app = ChatApp(bridge, commands=(("model", "switch the model, or pick one"), ("reload", "reload config")))
    async with app.run_test(size=(80, 24)) as pilot:
        row = app.query_one("#prompt-row")
        await open_menu(pilot, app, bridge)
        panel = menu_panel(app)
        assert panel is not None
        assert (panel.region.x, panel.region.width) == (row.content_region.x, row.content_region.width)

        await pilot.press("escape")  # the panels never share the floor
        await pilot.pause()
        app.query_one("#prompt-editor", TextArea).focus()
        await pilot.press("/")
        await pilot.pause()
        await pilot.pause()
        completion = command_panel(app)
        assert completion is not None
        assert (completion.region.x, completion.region.width) == (row.content_region.x, row.content_region.width)


async def test_the_prompt_is_an_accent_glyph_and_a_borderless_editor():
    """The editor line is a two-column rail: the accent glyph then a TextArea
    with no border, focused for typing, soft-wrapping long lines."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt", Static)
        assert str(prompt.content) == f"{USER_GLYPH} "
        editor = app.query_one("#prompt-editor", TextArea)
        assert not editor.styles.border_top[0]
        assert editor.size.height == 1
        assert app.focused is editor


async def test_the_prompt_placeholder_belongs_to_an_empty_session():
    """The design's placeholder shows only until the transcript gets its first
    conversation block; the mount-time banner does not count."""
    app = ChatApp(Bridge())
    async with app.run_test():
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.placeholder
        app.show_user("hi")
        assert editor.placeholder == ""


async def test_a_submitted_line_crosses_the_bridge_and_clears_the_input():
    """Typing then enter hands the drive one raw line; the prompt empties."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        assert queued(bridge) == [("line", "hi")]
        assert app.query_one("#prompt-editor", TextArea).text == ""


async def test_shift_enter_breaks_the_line_and_the_editor_grows():
    """shift+enter is a newline in the editor: the text keeps the break and
    the editor row grows with the line count, up to its cap."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(60, 24)) as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"hi")
        await pilot.press("shift+enter")
        await pilot.pause()
        assert editor.text == "hi\n"
        assert editor.size.height == 2
        await pilot.press(*"there")
        await pilot.pause()
        assert editor.text == "hi\nthere"
        assert editor.size.height == 2
        for _ in range(9):
            await pilot.press("shift+enter")
        await pilot.pause()
        assert editor.size.height == 8, "the editor caps at its max-height"
        assert editor.text.count("\n") == 10


async def test_enter_submits_multiline_text_as_one_message():
    """enter sends the whole editor text -- newlines included -- as one bridge
    line; one user block echoes it and the editor empties."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"one")
        await pilot.press("shift+enter")
        await pilot.press(*"two")
        await pilot.press("enter")
        assert queued(bridge) == [("line", "one\ntwo")]
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.text == ""
        echoed = [block for block in blocks(app) if isinstance(block, UserBlock)]
        assert len(echoed) == 1
        assert block_text(echoed[0]) == f"{USER_GLYPH} one\ntwo"


async def test_a_configured_app_uses_the_overridden_submit_key():
    """`keymap.yaml`'s overrides reach the app: the configured key submits and
    the default enter no longer does."""
    from coco.agent import keymap

    bridge = Bridge()
    app = ChatApp.configured(keymap.bindings({"submit_prompt": ("f2",)}))(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "hi"
        await pilot.press("f2")
        assert queued(bridge) == [("line", "hi")]
        editor.text = "again"
        await pilot.press("enter")
        assert queued(bridge) == [("line", "hi")], "the default submit chord is gone"


async def test_ctrl_j_breaks_the_line_like_shift_enter():
    """ctrl+j is the LF key: it is the newline chord that survives tmux and
    every legacy terminal, landing in the editor like shift+enter."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"part")
        await pilot.press("ctrl+j")
        await pilot.press(*"two")
        await pilot.pause()
        assert editor.text == "part\ntwo"
        assert editor.size.height == 2


async def test_alt_enter_breaks_the_line_like_shift_enter():
    """alt+enter is the third chord: it needs no kitty protocol and stays
    distinct where ctrl+j folds into enter."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"part")
        await pilot.press("alt+enter")
        await pilot.press(*"two")
        await pilot.pause()
        assert editor.text == "part\ntwo"
        assert editor.size.height == 2
        await pilot.press("enter")
        assert queued(bridge) == [("line", "part\ntwo")]


async def test_a_trailing_backslash_escapes_the_enter():
    """A line ending in an odd run of backslashes folds the break instead of
    sending: one backslash is stripped and the enter becomes a newline; an
    even run still sends. The shell line-continuation rule."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"keep\\")
        await pilot.press("enter")
        await pilot.pause()
        assert editor.text == "keep\n", "the odd backslash folds the break"
        await pilot.press(*"more")
        await pilot.press("enter")
        assert queued(bridge) == [("line", "keep\nmore")]

        editor.text = "two\\\\"
        await pilot.press("enter")
        assert queued(bridge) == [("line", "keep\nmore"), ("line", "two\\\\")]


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


async def test_an_image_path_submits_the_raw_line_and_renders_the_image(tmp_path):
    """An ``@path`` line crosses the bridge unchanged -- the drive parses it
    authoritatively -- while the echo names the image under the question."""
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG_BYTES)
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        line = f"看看 @{shot}"
        editor.text = line
        await pilot.press("enter")
        assert queued(bridge) == [("line", line)]
        assert editor.text == ""
        echoed = blocks(app)[-1]
        assert isinstance(echoed, UserBlock)
        rendered = block_text(echoed)
        assert line in rendered, "the raw line keeps its path"
        assert "▸ shot.png · 12 B" in rendered
        assert not app.query_one("#attachment-hint", Static).display


async def test_an_unreadable_image_keeps_the_editor_and_sends_nothing(tmp_path):
    """A typo in an explicit ``@path`` is a notice; the line stays put so the
    user can fix it, and nothing reaches the drive."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        line = f"look @{tmp_path / 'gone.png'}"
        editor.text = line
        await pilot.press("enter")
        assert queued(bridge) == []
        assert editor.text == line
        notices = [block_text(block) for block in blocks(app) if isinstance(block, NoticeBlock)]
        assert any("no such file" in text for text in notices)


async def test_a_slash_command_never_parses_image_looking_tokens(tmp_path):
    """``/model a/b`` must not treat its arguments as attachments: a slash
    line goes to the drive verbatim, with no parse and no notice."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        line = f"/model look @{tmp_path / 'gone.png'}"
        editor.text = line
        await pilot.press("enter")
        assert queued(bridge) == [("line", line)]
        assert not any(isinstance(block, NoticeBlock) for block in blocks(app))
        assert editor.text == ""


async def test_alt_v_pastes_a_clipboard_image_as_a_path_token(monkeypatch):
    """The clipboard's bytes become a temp file; its path joins the line at
    the cursor and the hint row names it with a human size."""
    image = ImagePart(
        media_type="image/png",
        data=base64.b64encode(PNG_BYTES).decode("ascii"),
        name="clipboard.png",
    )
    monkeypatch.setattr(attachments, "clipboard_image", lambda *_timeout: image)
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "look "
        editor.move_cursor(editor.document.end)
        await pilot.press("alt+v")
        assert editor.text.startswith("look @"), "the token lands at the cursor"
        assert app.focused is editor, "the editor keeps the focus"
        _, images = attachments.parse(editor.text)
        assert len(images) == 1
        assert images[0].name.startswith("coco-paste-")
        hint = app.query_one("#attachment-hint", Static)
        assert hint.display
        rendered = block_text(hint)
        assert rendered.startswith("images: coco-paste-")
        assert "12 B" in rendered


async def test_a_failed_clipboard_read_is_a_notice_and_keeps_the_editor(monkeypatch):
    """No clipboard image: a notice, and the line the user was typing is
    left exactly as it was."""

    def no_image(_timeout=None) -> ImagePart:
        raise attachments.AttachmentError("no image on the clipboard")

    monkeypatch.setattr(attachments, "clipboard_image", no_image)
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "draft"
        await pilot.press("alt+v")
        assert editor.text == "draft"
        notices = [block_text(block) for block in blocks(app) if isinstance(block, NoticeBlock)]
        assert any("no image on the clipboard" in text for text in notices)
        assert not app.query_one("#attachment-hint", Static).display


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
        app.show_notice("notice")
        assert len(blocks(app)) == before + 4


async def test_ctrl_c_queues_a_cancel():
    """The cancel binding reaches the drive's watcher through the bridge and
    arms the double-press exit."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        assert ("cancel", None) in queued(bridge)
        assert "ctrl+c again to quit" in status_text(app)


async def test_ctrl_c_twice_within_the_window_exits():
    """The second press inside the window is the exit: the app leaves and the
    bridge closes."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        assert app.is_running
        await pilot.press("ctrl+c")
    assert bridge.closed()


async def test_a_ctrl_c_after_the_window_arms_again():
    """A press long after the first starts over: it cancels and arms again
    instead of exiting."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        app._exit_armed = 0.0
        await pilot.press("ctrl+c")
        assert app.is_running
        assert "ctrl+c again to quit" in status_text(app)
    assert not bridge.closed()


async def test_ctrl_d_edits_in_the_editor_and_never_exits():
    """ctrl+d belongs to the editor: it deletes the character under the
    cursor. Leaving is the second ctrl+c, so one ctrl+d cannot quit."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        editor.insert("ab")
        editor.move_cursor(editor.document.start)
        await pilot.press("ctrl+d")
        assert editor.text == "b"
        assert app.is_running
    assert not bridge.closed()


async def test_the_bar_answers_through_the_bridge():
    """A bar view raises the bar above the prompt; y queues the allow
    submission, n the deny one, and the buttons do the same on click. While
    the bar is up the editor cannot take focus, so a stray y lands on the
    bar, never in the draft; the answer puts the editor back on the floor
    and returns the thinking row to the transcript. The bar comes down the
    moment the answer is given, before the panel has resolved anything."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_panel("approval", bar('t {"x": 1}'))
        await pilot.pause()
        assert "waiting for approval" in status_text(app)
        assert app.query_one("#approval-bar").display
        assert app.query_one("#prompt-editor", TextArea).can_focus is False
        await pilot.press("y")
        assert intents(bridge) == [Intent("submit", "approval", "allow")]
        assert not app.query_one("#approval-bar").display, "down at the press, not at the resolution"
        await pilot.pause()
        assert not app.query_one("#approval-bar").display
        assert app.query_one("#prompt-editor", TextArea).can_focus is True
        assert app.query(".thinking-row")
        assert "thinking" not in status_text(app)
        app.show_panel("approval", bar('t {"x": 1}'))
        await pilot.pause()
        await pilot.press("n")
        assert intents(bridge)[-1] == Intent("submit", "approval", "deny")
        app.show_panel("approval", bar('t {"x": 1}'))
        await pilot.pause()
        await pilot.click(bar_button(app, "allow"))
        assert intents(bridge)[-1] == Intent("submit", "approval", "allow")
        app.show_panel("approval", bar('t {"x": 1}'))
        await pilot.pause()
        await pilot.click(bar_button(app, "deny"))
        assert intents(bridge) == [
            Intent("submit", "approval", "allow"),
            Intent("submit", "approval", "deny"),
            Intent("submit", "approval", "allow"),
            Intent("submit", "approval", "deny"),
        ]
        assert not any(kind == "answer" for kind, _ in queued(bridge)), "the panel answers, not the app"


async def test_the_bar_renders_its_question_and_buttons():
    """The question renders wrapped inside the bounded body; the first
    button holds the focus the bar raised, so the action keys have a place
    to land; each button wears its action's tone -- success, error -- and a
    tone-less action renders the default."""
    bridge = Bridge()
    app = ChatApp(bridge)
    question = "run_command  " + "x" * 200
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_panel("approval", bar(question))
        await pilot.pause()
        static = app.query_one("#approval-question", Static)
        assert str(static.content) == question
        assert static.size.height > 1, "the long question wraps"
        assert bar_button(app, "allow").has_focus
        assert bar_button(app, "allow").variant == "success"
        assert bar_button(app, "deny").variant == "error"
        await pilot.press("y")
        assert intents(bridge) == [Intent("submit", "approval", "allow")]
        app.show_panel(
            "plain",
            PanelView(kind="bar", title="plain", question="plain?", actions=(PanelAction("go", "go"),)),
        )
        await pilot.pause()
        assert bar_button(app, "go").variant == "default", "an empty tone renders the default"


async def test_a_long_bar_question_stays_bounded():
    """A long question is bounded above the prompt: the body scrolls instead
    of pushing the editor off screen."""
    app = ChatApp(Bridge())
    question = "edit_file\n" + "\n".join(f"+ line {number} " + "x" * 60 for number in range(20))
    async with app.run_test(size=(70, 12)) as pilot:
        await pilot.pause()
        app.show_panel("approval", bar(question))
        await pilot.pause()
        body = app.query_one("#approval-body", VerticalScroll)
        assert body.max_scroll_y > 0, "the overflowing preview is scrollable"
        assert app.query_one("#prompt-editor", TextArea).region.y > 0


async def test_a_second_bar_replaces_the_first_and_holds_the_floor():
    """A bar shown over a pending bar replaces it in place -- one question,
    one button per action -- and the floor stays off the editor until the
    bar closes: enter cannot submit, the menu and the picker do not open,
    and the bound keys answer whichever bar is current. ``close_panel`` is
    idempotent and leaves the editor focused."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_panel("approval", bar("run x?"))
        app.show_panel("approval", bar("run y?"))
        await pilot.pause()
        assert app._bar == ("approval", bar("run y?"))
        assert str(app.query_one("#approval-question", Static).content) == "run y?"
        buttons = app.query_one("#approval-bar", BarSurface).query(Button)
        assert [str(button.label) for button in buttons if button.display] == [
            "allow (y)",
            "deny (n)",
        ]
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.can_focus is False
        assert app.check_action("submit_prompt", ()) is False
        assert app.check_action("prompt_newline", ()) is False
        assert app.check_action("approve", ()) is True
        assert app.check_action("refuse", ()) is True
        app.toggle_menu()
        assert menu_panel(app) is None, "the menu does not open under a bar"
        app.show_panel("sessions", sessions_view("s1"))
        assert options_panel(app) is None, "nor does the picker"
        await pilot.press("n")
        assert intents(bridge) == [Intent("submit", "approval", "deny")]

        await pilot.pause()
        assert app._bar is None
        assert not app.query_one("#approval-bar").display
        assert editor.can_focus is True and editor.has_focus
        assert app.check_action("submit_prompt", ()) is True
        assert app.check_action("approve", ()) is False
        app.close_panel()  # nothing pending: nothing happens
        assert app._bar is None and editor.has_focus
        await pilot.press("y")
        assert "y" in editor.text, "with no bar, y is the editor's again"


async def test_a_bar_key_without_a_bound_action_submits_nothing():
    """The bound keys answer the bar's actions by their own key: a bar whose
    actions bind no ``approve`` ignores y, and the refusal binds to n."""
    bridge = Bridge()
    app = ChatApp(bridge)
    view = PanelView(kind="bar", title="confirm", question="rm -rf?", actions=(PanelAction("no", "no", "refuse"),))
    async with app.run_test() as pilot:
        app.show_panel("confirm", view)
        await pilot.pause()
        await pilot.press("y")
        assert intents(bridge) == []
        await pilot.press("n")
        assert intents(bridge) == [Intent("submit", "confirm", "no")]
        assert app._bar is None


async def test_a_kind_with_no_surface_is_reported_and_mounts_nothing():
    """Every kind the contract names has a surface; a kind it does not is
    reported and the front goes on with no panel up."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.show_panel("model", PanelView(kind=cast(Any, "other"), title="model"))
        notice = [block for block in blocks(app) if isinstance(block, NoticeBlock)][-1]
        assert "panel kind 'other' is not supported" in block_text(notice)
        assert app._bar is None and app._panel is None and app._form is None
        assert not app.query_one("#approval-bar").display
        assert app.query_one("#prompt-editor", TextArea).can_focus is True


async def test_the_options_panel_waits_while_a_bar_is_up():
    """A picker asked for while the gate's bar holds the floor is refused and
    reported, and nothing mounts; once the bar is answered the same view
    floats as usual."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_panel("approval", bar("run x?"))
        app.show_panel("sessions", sessions_view("s1"))
        await pilot.pause()
        assert options_panel(app) is None
        assert app._panel is None
        (notice,) = [block for block in blocks(app) if isinstance(block, NoticeBlock)]
        assert "answer the bar first" in block_text(notice)
        await pilot.press("y")
        await pilot.pause()
        app.show_panel("sessions", sessions_view("s1"))
        await pilot.pause()
        assert options_panel(app) is not None


async def test_the_form_waits_while_a_bar_is_up():
    """A form asked for while the gate's bar holds the floor is refused the
    same way: nothing is pushed, and the bar keeps the floor."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_panel("approval", bar("run x?"))
        app.show_panel("model", form_view("add model · glm"))
        await pilot.pause()
        assert app._form is None
        assert not isinstance(app.screen, ModalScreen)
        (notice,) = [block for block in blocks(app) if isinstance(block, NoticeBlock)]
        assert "answer the bar first" in block_text(notice)
        assert app._bar is not None
        await pilot.press("n")
        assert intents(bridge) == [Intent("submit", "approval", "deny")]


async def test_the_info_panel_floats_its_body_and_escape_closes():
    """An info view floats where the picker floats -- the sessions panel's
    no-store view, say -- with its title on the border and nothing to choose:
    the editor is off the floor while it stands, a second body refills it in
    place, and escape takes it down, submitting nothing."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test(size=(80, 24)) as pilot:
        app.show_panel("sessions", PanelView(kind="info", title="sessions", body="session persistence is off"))
        await pilot.pause()
        panel = floating_panel(app)
        assert isinstance(panel, InfoPanel)
        assert panel.border_title == "sessions"
        assert "session persistence is off" in block_text(panel.query_one(Static))
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.can_focus is False, "the editor is off the floor"
        assert panel.has_focus, "the panel holds the focus for its escape"
        assert app.check_action("submit_prompt", ()) is False

        app.show_panel("sessions", PanelView(kind="info", title="sessions", body="another line"))
        await pilot.pause()
        assert floating_panel(app) is panel, "the standing panel takes the new body"
        assert "another line" in block_text(panel.query_one(Static))
        await pilot.press("escape")
        await pilot.pause()
        assert floating_panel(app) is None
        assert editor.can_focus is True and editor.has_focus
        assert intents(bridge) == []


async def test_an_options_view_over_a_standing_info_panel_mounts_the_picker(coco_home):
    """The floating surface is one place: an options view arriving over an
    info panel takes it, the picker mounting in its stead."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_panel("sessions", PanelView(kind="info", title="sessions", body="persistence is off"))
        await pilot.pause()
        app.show_panel("sessions", sessions_view("s1"))
        await pilot.pause()
        assert isinstance(floating_panel(app), OptionsPanel)
        assert not app.query(InfoPanel)


async def test_open_panel_queues_an_open_intent():
    """The bare entry asks the panel server for a panel's first view; the
    opener's payload rides the intent when there is one."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        app.open_panel("model")
        app.open_panel("model", "glm/fast")
    assert intents(bridge) == [Intent("open", "model"), Intent("open", "model", "glm/fast")]



async def test_the_session_opens_empty_with_a_ready_ribbon():
    """The head of the screen belongs to the conversation, so a fresh session
    starts with no blocks at all; the ribbon sinks to the bottom at ready and
    says nothing is selected."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test():
        assert not transcript(app).children
        assert status_text(app).strip().startswith("no model selected")
        assert status_text(app).strip().endswith("ready")


async def test_streamed_output_does_not_pull_a_scrolled_up_reader():
    """The transcript follows the tail only for a reader already there;
    streaming output leaves a scrollback alone, and a sent prompt returns to
    the tail."""
    app = chat()
    async with app.run_test() as pilot:
        for index in range(80):
            app.show_notice(f"line {index}")
        await pilot.pause()
        log = app._transcript()
        assert log.is_vertical_scroll_end

        log.scroll_home(animate=False)
        await pilot.pause()
        assert not log.is_vertical_scroll_end

        app.show_notice("while reading")
        await pilot.pause()
        assert not log.is_vertical_scroll_end, "output must not yank the view"

        app.show_user("hello")
        await pilot.pause()
        assert log.is_vertical_scroll_end, "a sent prompt returns to the tail"


async def test_a_streaming_reply_follows_its_growth_at_the_tail():
    """A live block growing between paints keeps the tail in view. The reader
    who scrolls up is left alone, and scrolling back to the bottom re-engages
    the follow for the rest of the stream."""
    app = chat()
    async with app.run_test(size=(80, 24)) as pilot:
        for index in range(40):
            app.show_delta(f"paragraph {index}\n\n")
            app._paint_live()
            await pilot.pause()
        log = app._transcript()
        assert log.is_vertical_scroll_end, "streaming must not fall behind its growth"

        log.scroll_home(animate=False)
        await pilot.pause()
        for index in range(40, 60):
            app.show_delta(f"paragraph {index}\n\n")
            app._paint_live()
            await pilot.pause()
        assert not log.is_vertical_scroll_end, "a scrollback must stay where it was"

        log.scroll_end(animate=False)
        await pilot.pause()
        for index in range(60, 80):
            app.show_delta(f"paragraph {index}\n\n")
            app._paint_live()
            await pilot.pause()
        assert log.is_vertical_scroll_end, "returning to the tail resumes the follow"


async def test_the_ribbon_tracks_the_turn_state():
    """Turn events walk the right side: thinking leaves it empty (the
    transcript row owns that state), the running tool names itself, thinking
    empties it again, and ready closes the turn."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.turn_started()
        await pilot.pause()
        assert app._state_text() == ""
        assert "thinking" not in status_text(app)

        app.tool_started("x")
        assert "▸ running x" in status_text(app)

        app.tool_finished()
        await pilot.pause()
        assert app._state_text() == ""

        app.turn_finished()
        assert status_text(app).strip().endswith("ready")


async def test_the_ribbon_counts_seconds_since_the_turn_started():
    """The elapsed field is mm:ss from TURN_STARTED -- the thinking row shows
    it while the turn thinks, and tool states keep the same clock running."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.turn_started()
        await pilot.pause()
        assert "0:0" in block_text(app.query_one(".thinking-row", Static))

        app.tool_started("x")
        assert "▸ running x  0:0" in status_text(app)


async def test_the_ribbon_names_the_selection_or_its_absence():
    """The left half is the selected choice's label -- provider / name (wire
    id); None says so; a selection the catalogue does not know shows raw."""
    app = chat()
    async with app.run_test():
        assert status_text(app).strip().startswith("no model selected")

        app.show_model("glm/fast")
        assert status_text(app).strip().startswith("glm / fast (glm-4.5-flash)")

        app.show_model("glm/glm-5.3")
        assert status_text(app).strip().startswith("glm / glm-5.3 (glm-4.5)")

        app.show_model(None)
        assert status_text(app).strip().startswith("no model selected")

        app.show_model("mystery")
        label = status_text(app).strip()
        assert label.startswith("mystery")
        assert "(" not in label


async def test_a_selection_passed_at_construction_paints_the_ribbon():
    """The setup-time selection is the ribbon's first label, no show_model due."""
    app = chat(selection="glm/glm-5.3")
    async with app.run_test():
        assert status_text(app).strip().startswith("glm / glm-5.3 (glm-4.5)")


async def test_the_ribbon_badges_review_only_while_enabled():
    """The status row carries the guard token between the model and the turn
    state while review is in effect; off or absent paints nothing."""
    app = chat()
    async with app.run_test():
        assert "auto-review" not in status_text(app)

        app.set_review(True)
        row = status_text(app)
        assert "🛡 auto-review" in row
        assert row.index("auto-review") < row.index("ready")

        app.set_review(False)
        assert "auto-review" not in status_text(app)


async def test_render_drives_the_tui_sequence():
    """``ChatUI._render`` emits the exact sequence the TUI paints -- the ribbon
    state per event, the streamed text and each call's finish, the tool lines;
    TURN_FINISHED only stops the ribbon."""
    ui = ChatUI()
    app = RecordingFront()
    ui._app = cast(ChatApp, app)
    ui._ready.set()  # the test bypasses the mount; nothing may queue

    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_REASONING, detail={"text": "hmm"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "echo"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "echo: hi"}))
    await ui._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": '{"a": 1}'}))
    await ui._render(Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "t", "result": "ok"}))
    await ui._render(Event(kind=EventKind.REVIEW, detail={"call": "t1", "text": "(auto-review unavailable: boom)"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))

    assert app.log == [
        ("turn_started", ()),
        ("show_reasoning", ("hmm",)),
        ("show_delta", ("echo",)),
        ("finish_assistant", ("echo: hi",)),
        ("show_usage", ({"reply": "echo: hi"},)),
        ("show_tool", ({"tool": "t", "args": '{"a": 1}'}, None)),
        ("tool_started", ("t",)),
        ("show_tool", ({"tool": "t", "result": "ok"}, None)),
        ("tool_finished", ()),
        ("show_review", ("(auto-review unavailable: boom)",)),
        ("turn_finished", ()),
    ]


# --- contributed views --------------------------------------------------------


def view_front() -> tuple[ChatUI, RecordingFront]:
    """A ``ChatUI`` whose tool events cross to a recording front; the test
    installs whatever view caller it needs on ``_tool_view``."""
    ui = ChatUI()
    app = RecordingFront()
    ui._app = cast(ChatApp, app)
    ui._ready.set()  # the test bypasses the mount; nothing may queue
    return ui, app


async def test_a_view_rides_the_tool_event_across_the_thread_seam():
    """``_render`` resolves the view before the crossing: the caller sees the
    arguments the start carries -- a finish names none -- the result (None
    while running) and the duration out of the event, and the first non-None
    view lands beside its event."""
    ui, app = view_front()
    seen: list[dict[str, Any]] = []

    def relay(**call: Any) -> list[ToolView | None]:
        seen.append(call)
        return [None, ToolView(headline="pytest -q", meta="exit 0", duration=4.2)]

    ui._tool_view = relay
    await ui._render(
        Event(kind=EventKind.TOOL_STARTED, detail={"tool": "run_command", "args": '{"command": "pytest -q"}'})
    )
    await ui._render(
        Event(
            kind=EventKind.TOOL_FINISHED,
            detail={"call": "t1", "tool": "run_command", "result": "exit 0", "duration": "4.200"},
        )
    )

    assert [name for name, _ in app.log] == ["show_tool", "tool_started", "show_tool", "tool_finished"]
    view = ToolView(headline="pytest -q", meta="exit 0", duration=4.2)
    assert app.log[0] == ("show_tool", ({"tool": "run_command", "args": '{"command": "pytest -q"}'}, view))
    assert app.log[2] == (
        "show_tool",
        ({"call": "t1", "tool": "run_command", "result": "exit 0", "duration": "4.200"}, view),
    )
    assert seen[0] == {"tool": "run_command", "arguments": {"command": "pytest -q"}, "result": None, "duration": None}
    assert seen[1] == {
        "tool": "run_command",
        "arguments": {},
        "result": "exit 0",
        "duration": 4.2,
    }


async def test_a_declining_relay_leaves_the_generic_rail():
    """Every contributor declining -- or none being registered -- is no view:
    the event crosses with None and the rail reads the result itself. Clipped
    JSON reaches the caller as an empty mapping, and a duration that does not
    parse as absent."""
    ui, app = view_front()
    seen: list[dict[str, Any]] = []

    def declining(**call: Any) -> list[None]:
        seen.append(call)
        return [None, None]

    ui._tool_view = declining
    await ui._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "write_file", "args": '{"path": "a.txt', }))
    await ui._render(
        Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "write_file", "result": "ok", "duration": "soon"})
    )
    assert app.log[0] == ("show_tool", ({"tool": "write_file", "args": '{"path": "a.txt'}, None))
    assert app.log[2] == ("show_tool", ({"tool": "write_file", "result": "ok", "duration": "soon"}, None))
    assert seen[0]["arguments"] == {} and seen[0]["duration"] is None
    assert seen[1]["arguments"] == {} and seen[1]["duration"] is None

    bare, app = view_front()
    await bare._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "t", "args": "{}"}))
    assert app.log == [("show_tool", ({"tool": "t", "args": "{}"}, None)), ("tool_started", ("t",))]


async def test_a_broken_view_is_reported_once_and_the_rail_survives():
    """A contributor that raises fails open: the front reports the first
    failure -- once, by its ``tool: message`` signature -- the events still
    cross with no view, and every rail after the first renders generic
    silently."""

    def broken(**call: Any) -> list[ToolView | None]:
        raise RuntimeError("boom")

    ui, app = view_front()
    ui._tool_view = broken
    await ui._render(Event(kind=EventKind.TOOL_STARTED, detail={"tool": "read_file", "args": "{}"}))
    await ui._render(Event(kind=EventKind.TOOL_FINISHED, detail={"tool": "read_file", "result": "gamma"}))

    assert app.log == [
        ("show_notice", ("(tool view for read_file failed: boom)",)),
        ("show_tool", ({"tool": "read_file", "args": "{}"}, None)),
        ("tool_started", ("read_file",)),
        ("show_tool", ({"tool": "read_file", "result": "gamma"}, None)),
        ("tool_finished", ()),
    ]


def rail_styles(block: Static) -> list[tuple[str, str]]:
    """One block's render as ``(text, style)`` segments, styles intact -- the
    rail's metadata decides its colour there, where the plain-text rendering
    drops it."""
    console = Console(width=120, file=io.StringIO(), color_system=None, force_terminal=False)
    content = cast(Text | Table | Group, block.content)  # what a ToolBlock renders
    return [(segment.text, str(segment.style)) for segment in console.render(content, console.options)]


def style_of(block: Static, text: str) -> str:
    """The style of the segment carrying ``text``; empty when none does."""
    return next((style for part, style in rail_styles(block) if text in part), "")


async def test_a_view_shapes_the_rail_line_and_the_fold():
    """With a view the row is the view's: its headline replaces the
    first-argument summary, its meta and the duration join on the right, its
    body is what the fold holds and its detail the line the fold shows."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "ls"}'})
        app.show_tool(
            {"call": "t1", "tool": "run_command", "args": '{"command": "ls"}', "result": "exit 0\na\nb\n"},
            ToolView(headline="pytest -q", meta="exit 0", duration=4.2, body="stdout:\na\nb", detail="3 lines"),
        )
        (block,) = tool_blocks(app)
        assert block.state == "done"
        assert block.headline == "pytest -q"
        text = block_text(block)
        assert text.startswith("● run_command  pytest -q")
        assert "ls" not in text, "the view's headline replaces the argument summary"
        assert "exit 0 · 4.2s" in text
        assert "  │ 3 lines" in text, "the view's detail is the fold's summary line"
        assert "  │ a" not in text, "folded until asked"
        assert style_of(block, "exit 0 · 4.2s") == app._token("text-muted", "dim")

        block.toggle()
        folded = block_text(block)
        assert "  │ 3 lines" in folded, "the summary line stays above the code"
        assert "stdout:" in folded and "a" in folded, "the body unfolds as code"


async def test_a_settled_rail_keeps_its_running_headline():
    """``TOOL_FINISHED`` carries no ``args`` -- the loop names the call once,
    at start -- so the shipped views resolve from empty arguments at settle
    and sketch no headline; the running row's headline stands: the command
    line, the path."""
    views = ToolViews()
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        running = views.tool_view("run_command", {"command": "pytest -q"}, None, None)
        assert running is not None
        app.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "pytest -q"}'}, running)
        (block,) = tool_blocks(app)
        assert block.state == "running"
        assert block.headline == "pytest -q"
        settled = views.tool_view("run_command", {}, "exit 0\nout", 1.2)
        assert settled is not None
        app.show_tool(
            {"call": "t1", "tool": "run_command", "result": "exit 0\nout", "duration": "1.200"}, settled
        )
        assert block.state == "done"
        assert block.headline == "pytest -q", "the running headline survives the settle"
        text = block_text(block)
        assert text.startswith("● run_command  pytest -q")
        assert "exit 0 · 1.2s" in text

        start = views.tool_view("read_file", {"path": "a.txt"}, None, None)
        assert start is not None
        app.show_tool({"call": "t2", "tool": "read_file", "args": '{"path": "a.txt"}'}, start)
        read_block = tool_blocks(app)[1]
        assert read_block.state == "running" and read_block.headline == "a.txt"
        read_done = views.tool_view("read_file", {}, "hello\nworld", 0.4)
        assert read_done is not None
        app.show_tool(
            {"call": "t2", "tool": "read_file", "result": "hello\nworld", "duration": "0.400"}, read_done
        )
        assert read_block.state == "done"
        assert read_block.headline == "a.txt", "the path survives the settle"
        assert block_text(read_block).startswith("● read_file  a.txt")
        assert "  │ 2 lines" in block_text(read_block)


async def test_a_failed_view_marks_the_rail_and_colors_its_meta():
    """``failed`` is the view's call, whatever the result text opens with: the
    ✕ glyph and the error-styled meta follow it."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool(
            {"call": "t1", "tool": "run_command", "args": '{"command": "ls"}', "result": "exit 1\nnope"},
            ToolView(headline="ls", meta="exit 1", failed=True, duration=0.4),
        )
        (block,) = tool_blocks(app)
        assert block.state == "failed"
        assert block_text(block).startswith("✕ run_command  ls")
        assert "exit 1 · 0.4s" in block_text(block)
        assert style_of(block, "exit 1 · 0.4s").lower() == app._token("error", "red").lower()
        assert block.fold_text == "exit 1\nnope", "no body: the raw result folds"


async def test_a_view_headline_is_clipped_and_a_running_view_sketches_the_row():
    """The headline clips to the rail width; a running call's view carries the
    sketch and no duration yet."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool(
            {"call": "t1", "tool": "grep", "args": '{"pattern": "x"}'},
            ToolView(headline="p" * 80, meta="searching"),
        )
        (block,) = tool_blocks(app)
        assert block.state == "running"
        assert block.headline == "p" * 59 + "…"
        assert block_text(block).startswith("▸ grep  " + "p" * 59 + "…")
        assert "searching" in block_text(block)


async def test_a_view_with_a_one_line_body_leaves_the_result_to_the_export():
    """The view is display only: with a view mounted the export still carries
    the raw result under the rail head, never the view's body."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool(
            {"call": "t1", "tool": "run_command", "args": '{"command": "ls"}', "result": "exit 0\nraw-a\nraw-b"},
            ToolView(headline="ls", meta="exit 0", body="stdout:\nshown-a\nshown-b"),
        )
        (block,) = tool_blocks(app)
        assert "shown-a" in block.fold_text
        assert block.export_text() == "run_command  ls\n    exit 0\n    raw-a\n    raw-b"


async def test_a_views_one_line_body_lands_in_the_meta_slot():
    """A one-line body has no fold to live under, so the rail carries it as
    the metadata beside the view's status and duration -- a one-line
    ``read_file`` reads as its path with its content, dim, not the path
    alone; a failed view's line wears the error style with its status."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool(
            {"call": "t1", "tool": "read_file", "args": '{"path": "a.txt"}', "result": "hello"},
            ToolView(headline="a.txt", body="hello"),
        )
        (block,) = tool_blocks(app)
        assert block.state == "done" and not block.has_detail
        assert "  │ " not in block_text(block), "nothing to fold"
        assert block_text(block).rstrip().endswith("hello"), "the line sits at the right edge"
        assert style_of(block, "hello") == app._token("text-muted", "dim")

        app.show_tool(
            {"call": "t2", "tool": "grep", "args": '{"pattern": "x"}', "result": "src/a.py:1:x"},
            ToolView(headline="x", meta="1 hits", body="src/a.py:1:x", duration=0.3),
        )
        second = tool_blocks(app)[1]
        assert "1 hits · 0.3s · src/a.py:1:x" in block_text(second)
        assert style_of(second, "src/a.py:1:x") == app._token("text-muted", "dim")

        app.show_tool(
            {"call": "t3", "tool": "run", "args": "{}", "result": "exit 1\nnope"},
            ToolView(headline="ls", meta="exit 1", body="nope", failed=True),
        )
        failed = tool_blocks(app)[2]
        assert "exit 1 · nope" in block_text(failed)
        assert style_of(failed, "nope").lower() == app._token("error", "red").lower()


async def test_a_one_line_read_file_keeps_its_content_through_the_shipped_views():
    """End to end through the shipped views: a one-line file shows its
    content on the rail, while ``write_file``'s one-line result -- already
    summarized by its status -- adds nothing beside it."""
    views = ToolViews()
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        read = views.tool_view("read_file", {"path": "a.txt"}, "hello", 0.01)
        assert read is not None
        app.show_tool(
            {"call": "t1", "tool": "read_file", "args": '{"path": "a.txt"}', "result": "hello"}, read
        )
        line = tool_blocks(app)[0]
        assert block_text(line).startswith("● read_file  a.txt")
        assert block_text(line).rstrip().endswith("hello")

        written = views.tool_view("write_file", {"path": "n.txt"}, "created n.txt (3 lines, 13 bytes)", 0.01)
        assert written is not None
        app.show_tool(
            {
                "call": "t2",
                "tool": "write_file",
                "args": '{"path": "n.txt"}',
                "result": "created n.txt (3 lines, 13 bytes)",
            },
            written,
        )
        text = block_text(tool_blocks(app)[1])
        assert "created (3 lines, 13 bytes)" in text
        assert text.count("created") == 1, "the status summarizes the result; the line adds no echo"


async def test_an_edit_result_shows_its_digest_on_the_rail_and_folds_its_diff():
    """End to end through the shipped views: an edit result's head and digest
    footer are the status; the diff it carries folds under the row, and the
    row echoes none of it."""
    views = ToolViews()
    app = ChatApp(Bridge())
    result = (
        "edited f.txt (1 -> 1 lines)\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-alpha\n+b\n"
        "(sha256:9d6c7f3e2a1b4c5d, 1 lines, 2 bytes)"
    )
    async with app.run_test(size=(100, 30)):
        edited = views.tool_view(
            "edit_file", {"path": "f.txt", "old_string": "alpha", "new_string": "b"}, result, 0.01
        )
        assert edited is not None
        app.show_tool(
            {"call": "t1", "tool": "edit_file", "args": '{"path": "f.txt"}', "result": result},
            edited,
        )
        line = block_text(tool_blocks(app)[0])
        assert "edited (1 -> 1 lines) · sha256:9d6c7f3e2a1b4c5d" in line
        assert "alpha" not in line and "+++ b/f.txt" not in line, "the folded diff stays folded"


def test_the_duration_reads_as_seconds_then_minutes():
    """Nothing under 0.05s or while the call runs; tenths under a minute;
    ``m:ss`` beyond."""
    assert _duration(None) == ""
    assert _duration(0.04) == ""
    assert _duration(4.2) == "4.2s"
    assert _duration(59.9) == "59.9s"
    assert _duration(62) == "1:02"
    assert _duration(600.4) == "10:00"


def meta_text(view: ToolView | None, state: str, result: str) -> Text:
    """``_meta_text`` under the expectation that it produced a status."""
    text = _meta_text(view, state, result, "red")
    assert text is not None
    return text


def test_the_meta_text_joins_the_view_and_falls_back_to_the_result():
    """With a view the meta is its parts joined, error-styled when it failed;
    without one the result speaks: a failure's first line in error, a
    one-line result dim, a multi-line result only folds."""
    view = ToolView(headline="ls", meta="exit 0", duration=4.2)
    assert meta_text(view, "done", "ignored").plain == "exit 0 · 4.2s"
    assert meta_text(view, "done", "ignored").style == "dim"
    failed = ToolView(headline="ls", meta="exit 1", failed=True)
    assert meta_text(failed, "failed", "ignored").style == "red"
    assert _meta_text(ToolView(headline="ls"), "done", "ignored\nsecond", "red") is None
    assert meta_text(None, "failed", "(error: boom)\nmore").plain == "(error: boom)"
    assert meta_text(None, "done", "created n.txt (3 lines, 13 bytes)").style == "dim"
    assert _meta_text(None, "done", "exit 1\nstdout:", "red") is None, "the exit line is a view's job now"
    assert _meta_text(None, "running", "", "red") is None


def test_the_meta_text_carries_a_fold_of_one_line():
    """The fold's single line joins the view's parts: a body the view named
    always, the raw result only under a view that gave no status (write_file's
    status already summarizes its result line); a multi-line fold stays off
    the rail, as does a running row's sketch."""
    hits = ToolView(headline="x", meta="1 hits", body="src/a.py:1:x", duration=0.3)
    assert meta_text(hits, "done", "ignored").plain == "1 hits · 0.3s · src/a.py:1:x"
    assert meta_text(ToolView(headline="a.txt", body="hello"), "done", "raw").plain == "hello"
    assert meta_text(ToolView(headline="a.txt", body="  hello\n"), "done", "raw").plain == "hello"
    failed = ToolView(headline="ls", body="nope", failed=True)
    assert meta_text(failed, "failed", "raw").plain == "nope"
    assert meta_text(failed, "failed", "raw").style == "red"

    silent = ToolView(headline="t", duration=0.2)
    assert meta_text(silent, "done", "one line").plain == "0.2s · one line", "no status: the result speaks"
    stated = ToolView(headline="n.txt", meta="created (3 lines, 13 bytes)")
    raw = "created n.txt (3 lines, 13 bytes)"
    assert meta_text(stated, "done", raw).plain == "created (3 lines, 13 bytes)"

    assert meta_text(ToolView(headline="x", meta="1 hits", body="a\nb"), "done", "raw").plain == "1 hits"
    assert _meta_text(ToolView(headline="x", body="  "), "done", "raw", "red") is None
    assert _meta_text(ToolView(headline="x"), "done", "two\nlines", "red") is None
    sketch = ToolView(headline="x", meta="searching", body="sketch")
    assert meta_text(sketch, "running", "").plain == "searching", "a running row's body is no result yet"


async def test_a_streamed_reply_shows_in_one_live_block_before_the_finish():
    """Deltas accumulate into a single live block: every fragment only fills
    the pending buffer, the spinner tick is what paints it."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_delta("Hello ")
        app.show_delta("`world`")
        assert len(blocks(app)) == 1
        live = blocks(app)[0]
        assert isinstance(live, AgentBlock)
        assert "Hello" not in block_text(live), "a fragment waits for the tick"
        app._tick()
        assert "Hello world" in block_text(live)

        app.show_delta(" plain")
        assert "plain" not in block_text(live), "a plain fragment waits for the tick"
        app._tick()
        assert "Hello world plain" in block_text(live)


async def test_a_long_live_reply_paints_on_a_budget_instead_of_every_tick():
    """Past the paint limit a tick no longer re-renders the whole buffer: the
    pending text waits for the spacing, then lands, and the finish still
    delivers every streamed character. Unthrottled, a 100k-char reply spends
    the app thread re-parsing Markdown and starves input -- measured as an
    echo delay growing from 0.15s to 2.6s over one long reply."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_delta("a" * (_LIVE_PAINT_LIMIT + 2_000))
        app._tick()
        live = blocks(app)[0]
        assert isinstance(live, AgentBlock)
        painted = len(live.text)
        assert painted > _LIVE_PAINT_LIMIT

        app.show_delta("b" * 5_000)
        app._tick()
        assert len(live.text) == painted, "inside the spacing nothing repaints"

        app._last_live_paint -= 10.0  # let the spacing elapse
        app._tick()
        assert live.text.endswith("b" * 5_000)

        app.show_delta("c" * 5_000)
        app.finish_assistant("")
        final = blocks(app)[-1]
        assert isinstance(final, AgentBlock)
        assert final.text.endswith("c" * 5_000), "the finish paints everything pending"


async def test_a_long_thinking_block_paints_on_the_same_budget():
    """The thinking block lays out its whole text per paint, so a long stream
    is throttled like the reply; the fold flushes whatever the paint budget
    left pending, so no reasoning is ever lost."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("r" * (_LIVE_PAINT_LIMIT + 2_000))
        app._tick()
        block = blocks(app)[0]
        assert isinstance(block, ReasoningBlock)
        painted = len(block.result)
        assert painted > _LIVE_PAINT_LIMIT

        app.show_reasoning("s" * 5_000)
        app._tick()
        assert len(block.result) == painted, "inside the spacing nothing repaints"

        app.show_reasoning("t" * 1_000)
        app._collapse_reasoning()  # the fold flushes the unpainted tail
        assert block.result.endswith("s" * 5_000 + "t" * 1_000)


async def test_a_long_live_reply_paints_only_its_tail_window():
    """A streamed paint renders at most the trailing window: the cost of a
    paint stays flat however long the reply grows (measured 0.24s at 10k
    characters and 2.8s at 250k when the whole buffer rendered). The finish
    still renders every character once."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        head = "h" * 5_000
        app.show_delta(head + "m" * (_LIVE_PAINT_LIMIT + 2_000))
        app._tick()
        live = blocks(app)[0]
        assert isinstance(live, AgentBlock)
        rendered = live.content
        assert isinstance(rendered, Markdown)
        assert rendered.markup == _LIVE_TAIL_MARK + ("m" * (_LIVE_PAINT_LIMIT + 2_000))[-_LIVE_PAINT_LIMIT:]
        assert head not in rendered.markup, "the head waits for the finish"

        app.finish_assistant("")
        final = blocks(app)[-1]
        assert isinstance(final, AgentBlock)
        full = final.content
        assert isinstance(full, Markdown)
        assert full.markup == head + "m" * (_LIVE_PAINT_LIMIT + 2_000)


async def test_a_long_thinking_block_paints_its_tail_until_the_fold():
    """Expanded streaming shows the same tail window; the fold ends the
    stream, so expanding it again renders the whole text once."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("r" * (_LIVE_PAINT_LIMIT + 2_000))
        app._tick()
        block = blocks(app)[0]
        assert isinstance(block, ReasoningBlock)
        assert not block.expanded
        block.toggle()
        content = block.content
        assert isinstance(content, Group)
        live_text = content.renderables[1]
        assert isinstance(live_text, Text)
        assert live_text.plain == _LIVE_TAIL_MARK + "r" * _LIVE_PAINT_LIMIT

        app._collapse_reasoning()
        assert not block.expanded
        block.toggle()
        expanded = block.content
        assert isinstance(expanded, Group)
        whole = expanded.renderables[1]
        assert isinstance(whole, Text)
        assert whole.plain == "r" * (_LIVE_PAINT_LIMIT + 2_000)


async def test_the_reply_replaces_the_streamed_draft():
    """The streamed draft gives way to the authoritative reply; a reply that
    adds formatting renders as Markdown in the same block."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_delta("plain draft")
        app._tick()
        app.finish_assistant("**bold** reply")
        block = blocks(app)[-1]
        assert isinstance(block, AgentBlock)
        assert isinstance(block.content, Markdown)
        assert "bold reply" in block_text(block)
        assert "plain draft" not in block_text(block)
        assert len(blocks(app)) == 1


async def test_a_call_that_never_streamed_lands_its_reply_once():
    """No deltas: the finish appends one finished block; an empty reply (a
    failed or cancelled call) appends nothing."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.finish_assistant("echo: hi")
        app.turn_finished()
        assert [type(block) for block in blocks(app)] == [AgentBlock]
        assert "echo: hi" in block_text(blocks(app)[0])

        app.turn_started()
        app.finish_assistant("")
        app.turn_finished()
        assert len(blocks(app)) == 1


async def test_an_empty_finish_keeps_the_streamed_text_and_clears_the_state():
    """A failed or cancelled call finishes with an empty reply: the live block
    is finalized from what it streamed instead of erased, its state is cleared,
    and the next turn starts clean."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_delta("partial answer")
        app._tick()
        app.finish_assistant("")
        block = blocks(app)[-1]
        assert isinstance(block, AgentBlock)
        assert isinstance(block.content, Markdown), "finalized, not left live"
        assert "partial answer" in block_text(block)
        assert len(blocks(app)) == 1
        assert app._live is None
        assert app._pending == ""

        app.turn_started()
        assert len(blocks(app)) == 1, "no dangling block to finalize again"
        app.show_delta("# next")
        app.finish_assistant("next reply")
        assert len(blocks(app)) == 2
        assert "partial answer" in block_text(blocks(app)[0])
        assert "next reply" in block_text(blocks(app)[1])


async def test_a_cancelled_turns_live_block_is_finalized_by_the_next_turn():
    """A turn cancelled mid-stream never sends its finish; the next
    TURN_STARTED pins what the live block streamed and clears the state."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_delta("# half an answer")
        assert app._live is not None
        app.turn_started()
        assert app._live is None
        assert len(blocks(app)) == 1
        assert "half an answer" in block_text(blocks(app)[0])
        app.finish_assistant("")
        assert len(blocks(app)) == 1, "no live block: a late finish adds nothing"


async def test_streamed_reasoning_stays_folded_until_opened():
    """Reasoning streams into its own block folded: only the summary line
    shows until a click or ctrl+t opens it. Opened, it is a muted thinking
    header over literal dim text -- backticks stay text, never Markdown.
    Fragments only accumulate; the spinner tick repaints."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("let me check ")
        app.show_reasoning("`x`")
        block = blocks(app)[-1]
        assert isinstance(block, ReasoningBlock)
        assert not block.expanded
        assert "let me check" not in block_text(block), "a fragment waits for the tick"
        app._tick()
        rendered = block_text(block)
        assert "thinking · " in rendered
        assert "let me check `x`" not in rendered, "folded reasoning stays hidden"

        block.toggle()
        rendered = block_text(block)
        assert "thinking" in rendered
        assert "let me check `x`" in rendered


async def test_reasoning_text_renders_dim():
    """The default theme's ``text-muted`` is the CSS expression ``auto 60%``,
    which Rich refuses; ``_token`` must fall back to the Rich-native dim
    style instead of emitting an unstyled block."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.show_reasoning("let me check")
        app._tick()
        block = blocks(app)[-1]
        assert isinstance(block, ReasoningBlock)
        assert not block.expanded
        block.toggle()
        console = Console(force_terminal=True, color_system="truecolor", width=80)
        with console.capture() as capture:
            console.print(block.content)
        assert "\x1b[2m" in capture.get(), "reasoning text is not dim"


async def test_ctrl_t_opens_the_live_thinking_block():
    """ctrl+t targets the thinking block from its first fragment, so the
    operator can read it while the call is still streaming."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.turn_started()
        app.show_reasoning("a live thought")
        block = blocks(app)[-1]
        assert isinstance(block, ReasoningBlock)
        assert app._detail_target is block
        assert not block.expanded
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert block.expanded
        assert "a live thought" in block_text(block)


async def test_the_first_body_fragment_folds_the_reasoning_block():
    """The body starting ends the thinking display: one summary line replaces
    the text, which stays on the block for ctrl+t."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("some thinking")
        app.show_delta("answer")
        reasoning = blocks(app)[0]
        assert isinstance(reasoning, ReasoningBlock)
        assert not reasoning.expanded
        assert reasoning.result == "some thinking"
        rendered = block_text(reasoning)
        assert "thinking · 13 chars" in rendered
        assert "some thinking" not in rendered
        assert app._reasoning is None
        assert app._detail_target is reasoning
        assert reasoning.selected


async def test_the_fold_count_covers_an_unpainted_reasoning_tail():
    """Reasoning never repaints per event: painted or not, a fold counts every
    char the call streamed -- the collapse flushes the pending tail first."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("abc")
        app._tick()  # "abc" painted
        app.show_reasoning("defgh")  # pending only, never painted
        block = blocks(app)[-1]
        assert isinstance(block, ReasoningBlock)
        assert "defgh" not in block_text(block)
        app.finish_assistant("")  # the fold is the flush point
        assert block.result == "abcdefgh"
        assert "thinking · 8 chars" in block_text(block)


async def test_the_collapsed_reasoning_count_is_compact():
    """A four-digit stream folds to a one-decimal count: 1200 -> 1.2k."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.show_reasoning("x" * 1200)
        app.show_delta("body")
        assert "thinking · 1.2k chars" in block_text(blocks(app)[0])
    assert _char_count(999) == "999"
    assert _char_count(1200) == "1.2k"


async def test_ctrl_t_expands_and_folds_the_reasoning_block():
    """The folded thinking block is the fold target: ctrl+t unfolds the text
    and folds it back, and the ribbon hint follows the state."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_reasoning("deep thought")
        app.show_delta("answer")
        reasoning = blocks(app)[0]
        assert isinstance(reasoning, ReasoningBlock)
        assert not reasoning.expanded
        assert "ctrl+t expand" in status_text(app)

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert reasoning.expanded
        assert "deep thought" in block_text(reasoning)
        assert "ctrl+t collapse" in status_text(app)

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert not reasoning.expanded
        assert "deep thought" not in block_text(reasoning)
        assert "ctrl+t expand" in status_text(app)


async def test_a_reasoning_only_call_folds_its_block_on_finish():
    """A call that thinks but streams no body leaves one folded summary line;
    the finish is the fold point."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("just thinking")
        app.finish_assistant("")
        assert len(blocks(app)) == 1
        block = blocks(app)[0]
        assert isinstance(block, ReasoningBlock)
        assert not block.expanded
        assert "thinking · 13 chars" in block_text(block)
        assert app._reasoning is None
        assert app._detail_target is block
        assert block.selected


async def test_a_cancelled_turn_folds_its_dangling_reasoning_block():
    """A cancelled turn never sends its finish; the next TURN_STARTED folds
    what the thinking block streamed and clears the live state."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.turn_started()
        app.show_reasoning("half a thought")
        app.turn_started()
        assert app._reasoning is None
        block = blocks(app)[0]
        assert isinstance(block, ReasoningBlock)
        assert not block.expanded
        assert "half a thought" not in block_text(block)
        assert app._detail_target is block
        assert block.selected


async def test_history_walks_submitted_lines():
    """ctrl+p steps back through the ring (newest first), ctrl+n steps forward,
    and the bottom restores the draft the walk displaced."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"one")
        await pilot.press("enter")
        await pilot.press(*"two")
        await pilot.press("enter")
        await pilot.press("ctrl+p")
        assert editor.text == "two"
        await pilot.press("ctrl+p")
        assert editor.text == "one"
        await pilot.press("ctrl+n")
        assert editor.text == "two"
        await pilot.press("ctrl+n")
        assert editor.text == ""


async def test_adjacent_duplicate_submits_ring_once():
    """A submit equal to the newest entry is not stored again: two ctrl+p from
    the bottom step onto two, then one."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        editor = app.query_one("#prompt-editor", TextArea)
        await pilot.press(*"one")
        await pilot.press("enter")
        for _ in range(2):
            await pilot.press(*"two")
            await pilot.press("enter")
        await pilot.press("ctrl+p")
        assert editor.text == "two"
        await pilot.press("ctrl+p")
        assert editor.text == "one"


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
        app.show_notice("notice")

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
        assert "  │ 2 lines" in block_text(tool), "no view: the exit line folds with the output"
        tool.toggle()
        unfolded = block_text(tool)
        assert "$ pytest -q" in unfolded, "the code block names the command"
        assert "exit 1" in unfolded
        assert block_text(blocks(app)[3]) == "⚠ notice"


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
        assert first.headline == "one"
        assert second.call_id == "t2"
        assert second.state == "done"
        assert second.headline == "two"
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


async def test_a_one_line_result_lives_on_the_rail_and_does_not_fold():
    """A result already on the rail in full is not foldable: it lands as the
    rail's right-hand metadata, gets no ``n lines`` detail line, and never
    becomes ctrl+t's target -- the earlier foldable block stays the target."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool({"call": "t1", "tool": "write_file", "args": '{"path": "n.txt"}'})
        app.show_tool(
            {"call": "t1", "tool": "write_file", "result": "created n.txt (3 lines, 13 bytes)"}
        )
        written = tool_blocks(app)[0]
        assert written.state == "done"
        assert not written.has_detail
        assert "created n.txt (3 lines, 13 bytes)" in block_text(written)
        assert "  │ " not in block_text(written)
        # Nothing foldable has completed yet, so there is nothing to hint at.
        assert "ctrl+t" not in status_text(app)

        # A foldable result lands and takes the hint; the one-line result after
        # it is not a target, so the hint stays on the block that has a fold.
        app.show_tool({"call": "t2", "tool": "read_file", "result": "alpha\nbeta"})
        app.show_tool({"call": "t3", "tool": "write_file", "result": "created m.txt (1 lines, 4 bytes)"})
        assert app._detail_target is tool_blocks(app)[1]
        assert "ctrl+t expand" in status_text(app)


async def test_the_fold_count_is_the_lines_it_shows():
    """The count is ``splitlines``: a result ending in a newline has no
    trailing blank line, and the fold shows exactly what it counted."""
    app = ChatApp(Bridge())
    async with app.run_test():
        app.show_tool({"tool": "read", "result": "alpha\nbeta\n"})
        block = tool_blocks(app)[0]
        assert block.has_detail
        assert "2 lines" in block_text(block)
        assert "ctrl+t expand" in status_text(app)


async def test_ctrl_t_folds_the_latest_tool_result():
    """A completed result folds to one dim summary line; ctrl+t unfolds the
    stored text, folds it back, and follows the latest completion."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_tool({"call": "t1", "tool": "run", "args": '{"command": "pytest"}'})
        app.show_tool({"call": "t1", "tool": "run", "result": "exit 1\nline two\nline three"})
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
    """The rail's summary is the first key's value, clipped to the headline
    width; unparsable arguments fall back to their raw text; no arguments is
    empty."""
    assert _args_summary('{"x": 1, "y": 2}') == "1"
    assert _args_summary('{"long": "' + "a" * 30 + '"}') == "a" * 30, "a path or command fits whole"
    assert _args_summary('{"long": "' + "a" * 70 + '"}') == "a" * 59 + "…"
    assert _args_summary("not json") == "not json"
    assert _args_summary('{"command": "printf \'a\\nb\'"}') == "printf 'a b'"
    assert _args_summary("x" * 70) == "x" * 59 + "…"
    assert _args_summary("{}") == ""
    assert _args_summary("") == ""


def test_the_params_parser_reads_typed_values():
    """The form's params field reads integers, floats and booleans; everything
    else stays a string."""
    assert _parse_params("") == {}
    assert _parse_params("   ") == {}
    assert _parse_params("max_tokens=8192, temperature=0.2, stream=true, cache=false, tag=chat-1") == {
        "max_tokens": 8192,
        "temperature": 0.2,
        "stream": True,
        "cache": False,
        "tag": "chat-1",
    }


@pytest.mark.parametrize("text", ["max_tokens", "=8192", "a=1,,b=2", "a=1, ,b=2"])
def test_the_params_parser_rejects_malformed_entries(text):
    """A segment without a key or a value is a typo, not a parameter."""
    with pytest.raises(ValueError):
        _parse_params(text)


# --- the model menu and the add-model form ------------------------------------


async def test_typing_profile_opens_the_profile_picker():
    """The bare ``/profile`` line asks the panel server for the profile
    picker; the panel itself owns the list and the switch line."""
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        await pilot.press(*"/profile")
        await pilot.press("enter")
        await pilot.pause()
        assert queued(bridge) == [("intent", Intent("open", PROFILE, None))]


async def test_tab_opens_the_menu_and_escape_closes_it(coco_home):
    """The bare /model line docks the menu above the editor -- no screen covers the
    conversation -- and escape takes it down again; tab is not an entry."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.press("tab")
        await pilot.pause()
        assert menu_panel(app) is None
        assert app.focused is app.query_one("#prompt-editor", TextArea), "tab must not steal the prompt"
        await open_menu(pilot, app, bridge)
        assert menu_panel(app) is not None
        assert not isinstance(app.screen, ModalScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert menu_panel(app) is None
        assert app.query_one("#prompt-editor", TextArea).has_focus


async def test_a_modal_keeps_the_menu_from_opening_beneath_it():
    """The entry is guarded: with a form sheet (a modal) on screen, nothing asks
    for the panel beneath it."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_panel("model", form_view("add model · glm"))
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        app.toggle_menu()
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        assert intents(bridge) == []
        assert menu_panel(app) is None


async def test_the_menu_lists_every_choice_and_marks_the_current_one(coco_home):
    """Rows: every configured model as ``provider / name (id)`` with the active
    one -- the selection the front hands the panel -- marked, then one add-model
    row per provider, then add-provider; a row's id is only its position, the
    selection ids ride the widget's table."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge, selection="glm/fast")
    async with app.run_test() as pilot:
        await open_menu(pilot, app, bridge)
        assert option_values(app) == [
            "glm/glm-5.3",
            "glm/fast",
            "anthropic/big",
            ADD_GLM,
            "add:anthropic",
            ADD,
        ]
        assert option_ids(app) == [f"opt-{index}" for index in range(6)], "a value never rides an id"
        assert option_prompts(app) == [
            "glm / glm-5.3 (glm-4.5)",
            "glm / fast (glm-4.5-flash)  ← current",
            "anthropic / big (claude-opus-5-5)",
            "add model · glm",
            "add model · anthropic",
            "add provider…",
        ]
        assert sum("← current" in prompt for prompt in option_prompts(app)) == 1
        panel = menu_panel(app)
        assert panel is not None and panel.border_title == MODEL


async def test_the_menu_hides_echo_typed_providers(coco_home):
    """Echo is a development adapter: a hand-written provider using it stays
    callable through /model but is never offered by the menu."""
    config = {
        "provider": {
            "dev": {"type": "echo", "model": {"e": {"id": "echo"}}},
            "glm": CATALOGUE["provider"]["glm"],
        }
    }
    seed_config(coco_home, config)
    bridge = Bridge()
    app = ChatApp(bridge, labels=labels_of(config))
    async with app.run_test() as pilot:
        await open_menu(pilot, app, bridge)
        assert option_values(app) == ["glm/glm-5.3", "glm/fast", ADD_GLM, ADD]
        assert all("dev" not in prompt for prompt in option_prompts(app))


async def test_a_model_row_sends_the_drive_the_new_selection(coco_home):
    """Choosing a model closes the menu at the choice and queues the panel's
    submission; through the server the panel sends ``/model provider/model``
    -- the drive's own line, which reloads, remembers and repaints."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge, selection="glm/glm-5.3")
    async with app.run_test() as pilot:
        ui = await open_menu(pilot, app, bridge)
        await pilot.press("down")  # from glm/glm-5.3 onto glm/fast
        await pilot.press("enter")
        assert menu_panel(app) is None, "down at the choice, not at the resolution"
        assert intents(bridge) == [Intent("submit", MODEL, "glm/fast")]
        assert app.query_one("#prompt-editor", TextArea).has_focus
        await serve(bridge, ui, app)
        assert queued(bridge) == [("line", "/model glm/fast")]


async def test_the_menu_opens_on_first_run_and_offers_a_provider(coco_home):
    """A normal mount lands on the prompt; with nothing selected the front
    asks for the model panel instead, with a notice saying why -- the intent
    carries no selection to mark -- and escape still leaves a working prompt
    behind."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert menu_panel(app) is None
        assert intents(bridge) == []

    first_bridge = Bridge()
    first = ChatApp(first_bridge, open_panel=MODEL)
    async with first.run_test() as pilot:
        await pilot.pause()
        assert intents(first_bridge) == [Intent("open", MODEL)]
        assert any("no model selected" in block_text(block) for block in blocks(first))
        await serve(first_bridge, model_server(first), first)
        await pilot.pause()
        assert menu_panel(first) is not None
        assert option_values(first) == [ADD]
        await pilot.press("escape")
        await pilot.pause()
        assert menu_panel(first) is None
        assert first.query_one("#prompt-editor", TextArea).has_focus


async def test_a_known_selection_skips_the_startup_model_menu():
    """A run-owned selection is known when the front mounts, so the model menu
    stays shut and no notice claims nothing is selected."""
    bridge = Bridge()
    app = ChatApp(
        bridge,
        labels={"glm/fast": "glm / fast"},
        selection="glm/fast",
        open_panel=MODEL,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert intents(bridge) == []
        assert not any("no model selected" in block_text(block) for block in blocks(app))
        assert status_text(app).strip().startswith("glm / fast")


async def test_a_selection_arriving_while_the_startup_menu_is_up_closes_it():
    """The menu opens when the front mounts with nothing selected; the drive's
    selection then closes it instead of leaving the stale choice surface over
    the prompt."""
    bridge = Bridge()
    app = ChatApp(bridge, open_panel=MODEL)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert intents(bridge) == [Intent("open", MODEL)]
        await serve(bridge, model_server(app), app)
        await pilot.pause()
        assert menu_panel(app) is not None

        app.show_model("glm/fast")
        await pilot.pause()
        assert menu_panel(app) is None


async def test_the_add_rows_push_the_form_for_that_provider_or_a_new_one(coco_home):
    """An ``add model`` row opens the form for its provider -- the model fields
    alone, titled with the provider; the last row opens the form that adds a
    provider first, its type placeholder naming the discovered adapters. The
    sheet is a modal: the editor is off the floor, the first field holds the
    focus, and asking for a form has sent nothing yet."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        await open_form(pilot, app, bridge, ADD_GLM)
        form = app.screen
        assert isinstance(form, PanelFormScreen)
        assert form.query_one("#panel-form", Container).border_title == "add model · glm"
        assert [widget.id for widget in form.query(Input)] == ["field-name", "field-model", "field-params"]
        assert app.query_one("#prompt-editor", TextArea).can_focus is False
        assert app.screen.query_one("#field-name", Input).has_focus
        assert app.check_action("submit_prompt", ()) is False
        assert app.check_action("open_detail", ()) is False
        assert queued(bridge) == []

    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        await open_form(pilot, app, bridge, ADD)
        form = app.screen
        assert isinstance(form, PanelFormScreen)
        assert form.query_one("#panel-form", Container).border_title == "add provider"
        assert [widget.id for widget in form.query(Input)] == [
            "field-provider",
            "field-type",
            "field-url",
            "field-secret",
            "field-name",
            "field-model",
            "field-params",
        ]
        assert form.query_one("#field-type", Input).placeholder == "anthropic, openai"


async def test_the_existing_provider_form_writes_one_model_and_selects_it(coco_home):
    """A filled form lands a nested ``provider.<name>.model.<name>`` entry, preserves
    the provider's connection and every other model, writes no credential, and
    sends the drive the new selection. The sheet waits for the panel -- the
    submission is the mapping of its fields -- and the panel's report closes
    it as a notice; the drive's answer to the line repaints the ribbon from
    the refreshed catalogue."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press(*"probe")
        await pilot.press("enter")  # model name -> id
        await pilot.press(*"glm-4.6")
        await pilot.press("enter")  # id -> params
        await pilot.press(*"max_tokens=4096, temperature=0.2")
        await pilot.press("enter")  # params: save
        assert isinstance(app.screen, PanelFormScreen), "the sheet waits for the panel"
        assert intents(bridge) == [
            Intent("submit", MODEL, {"name": "probe", "model": "glm-4.6", "params": "max_tokens=4096, temperature=0.2"})
        ]
        await serve(bridge, ui, app)
        await pilot.pause()
        assert not isinstance(app.screen, PanelFormScreen), "saved: the sheet is gone"
        assert any("selected glm/probe" in block_text(block) for block in blocks(app))
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.can_focus is True and editor.has_focus
        assert queued(bridge) == [("line", "/model glm/probe")]
        # What the drive does with the line: refresh the labels, then select.
        app.set_model_labels(_labels())
        app.show_model("glm/probe")
        assert status_text(app).strip().startswith("glm / probe (glm-4.6)")

    raw = read_yaml(config_file())
    glm = raw["provider"]["glm"]
    assert glm["type"] == "openai"
    assert glm["url"] == "https://gw.example.com/v1"
    assert glm["secret"] == "glm_api_key"
    assert set(glm["model"]) == {"glm-5.3", "fast", "probe"}
    assert glm["model"]["probe"] == {
        "id": "glm-4.6",
        "params": {"max_tokens": 4096, "temperature": 0.2},
    }
    assert not credentials_file().exists()


async def test_the_new_provider_form_writes_the_connection_and_first_model(coco_home):
    """The provider form writes type, url, the secret's name and one nested
    model; no credential value is ever written, and the new selection is sent."""
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD)
        await pilot.press(*"deepseek")
        await pilot.press("enter")  # provider -> type
        await pilot.press(*"openai")
        await pilot.press("enter")  # type -> url
        await pilot.press(*"https://api.deepseek.com/v1")
        await pilot.press("enter")  # url -> secret
        await pilot.press(*"deepseek_api_key")
        await pilot.press("enter")  # secret -> model name
        await pilot.press(*"chat")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"deepseek-chat")
        await pilot.press("enter")  # id -> params
        await pilot.press(*"max_tokens=8192")
        await pilot.press("enter")  # params: save
        await serve(bridge, ui, app)
        await pilot.pause()
        assert any("selected deepseek/chat" in block_text(block) for block in blocks(app))

    raw = read_yaml(config_file())
    assert raw["provider"]["deepseek"] == {
        "type": "openai",
        "url": "https://api.deepseek.com/v1",
        "secret": "deepseek_api_key",
        "model": {"chat": {"id": "deepseek-chat", "params": {"max_tokens": 8192}}},
    }
    assert not credentials_file().exists()
    assert queued(bridge) == [("line", "/model deepseek/chat")]


async def test_the_new_provider_form_allows_an_empty_url_and_secret(coco_home):
    """Both connection fields are optional: an adapter default endpoint and a
    keyless local service are valid configurations."""
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD)
        await pilot.press(*"local")
        await pilot.press("enter")  # provider -> type
        await pilot.press(*"openai")
        await pilot.press("enter")  # type -> url
        await pilot.press("enter")  # empty url -> secret
        await pilot.press("enter")  # empty secret -> name
        await pilot.press(*"m")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"wire")
        await pilot.press("enter")  # id -> params
        await pilot.press("enter")  # params: save
        await serve(bridge, ui, app)
        await pilot.pause()

    raw = read_yaml(config_file())
    assert raw["provider"]["local"] == {"type": "openai", "model": {"m": {"id": "wire"}}}
    assert queued(bridge) == [("line", "/model local/m")]


async def test_the_form_validates_before_writing_anything(coco_home):
    """An empty model id keeps the form up with the reason shown -- what the
    user typed stays, and the walk restarts at the first field; the config is
    untouched and nothing is sent."""
    seed_config(coco_home)
    before = (coco_home / "config.yaml").read_text()
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press(*"probe")
        await pilot.press("enter")  # name -> empty id
        await pilot.press("enter")  # empty id -> params
        await pilot.press("enter")  # params: save, no id
        await serve(bridge, ui, app)
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen), "rejected: the sheet stays"
        assert "model id" in form_error(app)
        assert app.screen.query_one("#form-error", Static).display
        assert app.screen.query_one("#field-name", Input).value == "probe"
        assert app.screen.query_one("#field-name", Input).has_focus

    assert (coco_home / "config.yaml").read_text() == before
    assert queued(bridge) == []


async def test_the_form_rejects_a_model_that_already_exists(coco_home):
    """A duplicate model name keeps the form up and writes nothing."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press(*"glm-5.3")
        await pilot.press("enter")
        await pilot.press(*"other")
        await pilot.press("enter")
        await pilot.press("enter")
        await serve(bridge, ui, app)
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        assert "already exists" in form_error(app)

    raw = read_yaml(config_file())
    assert raw["provider"]["glm"]["model"]["glm-5.3"] == {
        "id": "glm-4.5",
        "params": {"max_tokens": 8192},
    }
    assert queued(bridge) == []


async def test_the_form_rejects_a_params_id_override(coco_home):
    """``id`` is the model's wire id field; a params entry may not shadow it."""
    seed_config(coco_home)
    before = (coco_home / "config.yaml").read_text()
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press(*"probe")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"glm-4.6")
        await pilot.press("enter")  # id -> params
        await pilot.press(*"id=evil")
        await pilot.press("enter")
        await serve(bridge, ui, app)
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        assert "model id field" in form_error(app)

    assert (coco_home / "config.yaml").read_text() == before


async def test_the_form_writes_a_project_layer_provider_into_that_layer(coco_home, tmp_path, monkeypatch):
    """A provider defined in .coco/config.yaml wins the merge; the form must
    add the model there, not to a shadowed user table."""
    monkeypatch.chdir(tmp_path)
    project = tmp_path / ".coco" / "config.yaml"
    write_yaml(
        project,
        {"provider": {"glm": {"type": "openai", "model": {"glm-5.3": {"id": "glm-4.5"}}}}},
    )
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press(*"probe")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"glm-4.6")
        await pilot.press("enter")  # id -> params
        await pilot.press("enter")  # params empty: save
        await serve(bridge, ui, app)
        await pilot.pause()
        assert any("selected glm/probe" in block_text(block) for block in blocks(app))

    assert read_yaml(project)["provider"]["glm"]["model"]["probe"] == {"id": "glm-4.6"}
    assert not (coco_home / "config.yaml").exists()
    assert queued(bridge) == [("line", "/model glm/probe")]


async def test_the_new_provider_form_rejects_an_existing_provider(coco_home):
    """A provider name already in the catalogue keeps the form up."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD)
        await pilot.press(*"glm")
        await pilot.press("enter")  # provider -> type
        await pilot.press(*"openai")
        await pilot.press("enter")  # type -> url
        await pilot.press("enter")  # empty url -> secret
        await pilot.press("enter")  # empty secret -> name
        await pilot.press(*"chat")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"x")
        await pilot.press("enter")  # id -> params
        await pilot.press("enter")  # save
        await serve(bridge, ui, app)
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        assert "already exists" in form_error(app)


async def test_the_new_provider_form_rejects_an_unknown_type(coco_home):
    """The type is an adapter name the plugins actually provide."""
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD)
        await pilot.press(*"acme")
        await pilot.press("enter")
        await pilot.press(*"mystery")
        await pilot.press("enter")  # type -> url
        await pilot.press("enter")  # empty url -> secret
        await pilot.press("enter")  # empty secret -> name
        await pilot.press(*"chat")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"x")
        await pilot.press("enter")  # id -> params
        await pilot.press("enter")  # save
        await serve(bridge, ui, app)
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        error = form_error(app)
        assert "unknown adapter" in error
        assert "openai" in error, "the message lists the known types"


async def test_the_form_keeps_unrelated_sections_and_other_models(coco_home):
    """The save rewrites the whole user config, so what it does not know about
    survives: an unrelated section, another model, the provider's connection."""
    write_yaml(
        coco_home / "config.yaml",
        {
            "unrelated": {"x": 1},
            "provider": {
                "glm": {
                    "type": "openai",
                    "url": "https://gw.example.com/v1",
                    "model": {"glm-5.3": {"id": "glm-4.5"}},
                }
            },
        },
    )
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press(*"probe")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"glm-4.6")
        await pilot.press("enter")  # id -> params
        await pilot.press("enter")  # params empty: save
        await serve(bridge, ui, app)
        await pilot.pause()

    raw = read_yaml(config_file())
    assert set(raw) == {"unrelated", "provider"}
    assert raw["unrelated"]["x"] == 1
    assert raw["provider"]["glm"]["model"]["glm-5.3"] == {"id": "glm-4.5"}
    assert raw["provider"]["glm"]["model"]["probe"] == {"id": "glm-4.6"}


async def test_a_broken_config_keeps_the_form_up(coco_home):
    """The save is one file write; a file error must surface in the form, not
    kill the front -- a dead TUI thread leaves the trio side waiting on the
    bridge forever. The broken catalogue reads as no rows, so the add row is
    the menu, and the new-provider form the one that opens."""
    (coco_home / "config.yaml").write_text("provider: [unclosed\n")
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        ui = await open_form(pilot, app, bridge, ADD)
        await pilot.press(*"local")
        await pilot.press("enter")  # provider -> type
        await pilot.press(*"openai")
        await pilot.press("enter")  # type -> url
        await pilot.press("enter")  # empty url -> secret
        await pilot.press("enter")  # empty secret -> name
        await pilot.press(*"m")
        await pilot.press("enter")  # name -> id
        await pilot.press(*"wire")
        await pilot.press("enter")  # id -> params
        await pilot.press("enter")  # params: save
        await serve(bridge, ui, app)
        await pilot.pause()
        assert isinstance(app.screen, PanelFormScreen)
        assert "cannot save" in form_error(app)
    assert not bridge.closed()
    assert queued(bridge) == []


async def test_escape_leaves_the_form_and_a_bar_takes_its_place(coco_home):
    """escape closes the sheet saving nothing and puts the editor back on the
    floor; a bar arriving while the sheet stands takes the floor -- the sheet
    gives way, so the gate's question is seen and answered."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        await open_form(pilot, app, bridge, ADD_GLM)
        await pilot.press("escape")
        await pilot.pause()
        assert app._form is None and not isinstance(app.screen, ModalScreen)
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.can_focus is True and editor.has_focus
        assert queued(bridge) == []

        await open_form(pilot, app, bridge, ADD_GLM)
        app.show_panel("approval", bar("run x?"))
        await pilot.pause()
        assert app._form is None and not isinstance(app.screen, ModalScreen)
        assert app.query_one("#approval-bar").display
        await pilot.press("y")
        assert intents(bridge)[-1] == Intent("submit", "approval", "allow")
        await pilot.pause()
        assert editor.can_focus is True and editor.has_focus


async def test_refresh_keeps_the_old_labels_when_the_config_breaks(coco_home):
    """A catalogue that no longer parses after a refresh is reported and hands
    the app nothing: the ribbon keeps the labels it had."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge, selection="glm/fast")
    async with app.run_test():
        before = dict(app._labels)
        (coco_home / "config.yaml").write_text("provider:\n  glm:\n    type: openai\n    oops: true\n")
        front = RecordingFront()
        ui = ChatUI()
        ui._app = cast(ChatApp, front)
        ui._ready.set()
        ui.refresh_models()
        assert [name for name, _ in front.log] == ["show_notice"]
        assert "cannot reload models" in str(front.log[0][1][0])
        assert app._labels == before
        assert "glm-4.5-flash" in status_text(app)


async def test_refresh_updates_the_menu_and_the_ribbon(coco_home):
    """A refresh after an external edit hands the app the catalogue's new
    labels -- the status band's wire id follows -- and the menu, reading the
    catalogue when it opens, lists the new row."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge, selection="glm/fast")
    updated = {
        "provider": {
            **CATALOGUE["provider"],
            "glm": {
                **CATALOGUE["provider"]["glm"],
                "model": {
                    **CATALOGUE["provider"]["glm"]["model"],
                    "fast": {"id": "glm-4.5-flash-v2"},
                },
            },
        }
    }
    write_yaml(coco_home / "config.yaml", updated)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert "glm-4.5-flash" in status_text(app)
        front = RecordingFront()
        ui = ChatUI()
        ui._app = cast(ChatApp, front)
        ui._ready.set()
        ui.refresh_models()
        assert front.log == [("set_model_labels", (labels_of(updated),))]
        app.set_model_labels(labels_of(updated))
        assert "glm-4.5-flash-v2" in status_text(app)
        await open_menu(pilot, app, bridge)
        assert option_prompts(app)[1] == "glm / fast (glm-4.5-flash-v2)  ← current"


async def test_a_broken_catalogue_keeps_the_front_alive(coco_home):
    """Setup's catalogue read is not fatal: the front starts with no labels and
    says why instead of leaving the drive without a UI; the model panel still
    opens, on the add row, the way out of the broken configuration."""
    (coco_home / "config.yaml").write_text("provider:\n  glm:\n    type: openai\n    oops: true\n")
    bridge = Bridge()
    front = ChatUI._front()
    assert front.labels == {}
    assert front.selection is None
    assert front.open_panel == MODEL
    assert front.error is not None
    app = ChatApp(
        bridge,
        labels=front.labels,
        selection=front.selection,
        open_panel=front.open_panel,
        notice=front.error,
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert any("unknown keys" in block_text(block) for block in blocks(app))
        assert app.query_one("#prompt-editor", TextArea) is not None
        assert intents(bridge) == [Intent("open", MODEL)]
        await serve(bridge, model_server(app), app)
        await pilot.pause()
        assert option_values(app) == [ADD]


async def test_a_denied_call_shows_as_a_failed_rail_block():
    """A refusal is a finished-with-result event like any other: the rail
    shows the attempted call and the reason it never ran."""
    app = ChatApp(Bridge())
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
    narrow = ChatApp(Bridge())
    async with narrow.run_test(size=(50, 20)) as pilot:
        narrow.show_tool({"call": "t1", "tool": "run_command", "args": '{"command": "x"}'})
        narrow.show_tool({"call": "t1", "tool": "run_command", "result": "exit 0"})
        await pilot.pause()
        text = block_text(tool_blocks(narrow)[0])
        assert "run_command" in text and "exit 0" not in text
        assert "ready" not in block_text(narrow.query_one("#status", Static))

    wide = ChatApp(Bridge())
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


async def test_a_bare_model_line_opens_the_panel_and_tab_toggles_it(coco_home):
    """``/model`` is the unified entry next to tab: the bare line never reaches
    the drive -- it asks the panel server, carrying the selection so the
    panel can mark the current row -- and the panel docks above the editor;
    the toggle closes what it opened."""
    seed_config(coco_home)
    bridge = Bridge()
    app = chat(bridge, selection="glm/fast")
    async with app.run_test() as pilot:
        await pilot.press(*"/model")
        await pilot.press("enter")
        await pilot.pause()
        assert menu_panel(app) is None, "the view is the server's to mount"
        assert intents(bridge) == [Intent("open", MODEL, "glm/fast")]
        assert queued(bridge) == [("intent", Intent("open", MODEL, "glm/fast"))], "the menu line is the front's own"
        await serve(bridge, model_server(app), app)
        await pilot.pause()
        assert menu_panel(app) is not None
        assert "← current" in option_prompts(app)[1]
        app.toggle_menu()
        await pilot.pause()
        assert menu_panel(app) is None
        assert app.query_one("#prompt-editor", TextArea).has_focus


# --- setup and line mode ------------------------------------------------------


class _SetupContext:
    """The minimal ``Context`` surface ``ChatUI.setup`` uses in line mode: the
    relay carries no hooks, so the captured view caller is None."""

    def __init__(self) -> None:
        self.subscriptions: list[dict[str, Any]] = []
        self.hook = SimpleNamespace()
        self.specs: list[type] = []

    def provide(self, *args: object) -> None:
        pass

    def subscribe(self, handler: Callable[..., object], **options: Any) -> None:
        self.subscriptions.append({"handler": handler, **options})

    def register_hookspecs(self, spec: type) -> None:
        self.specs.append(spec)


async def test_setup_subscribes_to_every_streamed_event_kind(coco_home, monkeypatch):
    """The render subscription names every kind the front renders. The render
    tests call ``_render`` directly, so only setup's tuple proves an event like
    ASSISTANT_REASONING actually reaches the front."""
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: False))
    ctx = _SetupContext()
    ui = ChatUI()
    await ui.setup(cast(Any, ctx))
    (subscription,) = ctx.subscriptions
    assert subscription["name"] == "render"
    assert tuple(subscription["kinds"]) == (
        EventKind.TURN_STARTED,
        EventKind.ASSISTANT_REASONING,
        EventKind.ASSISTANT_DELTA,
        EventKind.ASSISTANT_FINISHED,
        EventKind.TOOL_STARTED,
        EventKind.TOOL_FINISHED,
        EventKind.REVIEW,
        EventKind.TURN_FINISHED,
    )
    assert subscription["capacity"] == 1024
    # Both display extension points are the front's to declare, with or
    # without a contributor; a relay that carries no implementations is no
    # view, and no panel registry answers.
    assert ctx.specs == [UiSpec, PanelSpec]
    assert ui._tool_view is None
    assert ui._ctx is ctx


def test_the_remembered_selection_opens_the_session_on_it(coco_home):
    """state.yaml's validated selection reaches the front; the menu stays shut."""
    seed_config(coco_home)
    write_yaml(coco_home / "state.yaml", {"chat": {"model": "glm/fast"}})
    front = ChatUI._front()
    assert front.selection == "glm/fast"
    assert front.open_panel is None
    assert front.error is None
    assert front.labels["glm/fast"] == "glm / fast (glm-4.5-flash)"


def test_a_stale_selection_is_dropped_and_opens_the_menu(coco_home):
    """A state file naming a model the catalogue no longer has is no selection;
    the front opens on the model panel and carries the notice so the report
    does not race the app loop."""
    seed_config(coco_home)
    write_yaml(coco_home / "state.yaml", {"chat": {"model": "glm/gone"}})
    front = ChatUI._front()
    assert front.selection is None
    assert front.open_panel == MODEL
    assert front.error is None
    assert front.notice is not None
    assert "last model 'glm/gone' is not configured; run /model <provider>/<model>" in front.notice


def test_line_mode_reports_a_stale_selection(coco_home, capsys):
    """Line mode prints the same stale-selection notice before the drive runs."""
    seed_config(coco_home)
    write_yaml(coco_home / "state.yaml", {"chat": {"model": "glm/gone"}})
    ChatUI._line_notice(ChatUI._front())
    err = capsys.readouterr().err
    assert "last model 'glm/gone' is not configured; run /model <provider>/<model>" in err


def test_line_mode_names_the_selection_command(coco_home, capsys):
    """Line mode has no menu: it says how to select a model instead."""
    seed_config(coco_home)
    ChatUI._line_notice(ChatUI._front())
    err = capsys.readouterr().err
    assert "no model selected" in err
    assert "/model <provider>/<model>" in err
    assert "echo" not in err


def test_line_mode_reports_a_broken_catalogue(coco_home, capsys):
    """A catalogue that does not parse is reported, not swallowed."""
    (coco_home / "config.yaml").write_text("provider:\n  glm:\n    type: openai\n    oops: true\n")
    ChatUI._line_notice(ChatUI._front())
    err = capsys.readouterr().err
    assert "catalogue" in err
    assert "oops" in err


def test_line_mode_echoes_the_selection(capsys):
    """``Console.set_model`` in line mode is one plain line on stderr --
    stdout carries replies only; clearing is included."""
    ui = ChatUI()
    ui.set_model("glm/fast")
    assert capsys.readouterr().err.strip() == "model -> glm/fast"
    ui.set_model(None)
    assert capsys.readouterr().err.strip() == "(no model selected)"


def test_line_mode_ignores_the_review_badge(capsys):
    """Line mode has no status row: the guard state prints nothing."""
    ui = ChatUI()
    ui.set_review(True)
    ui.set_review(False)
    assert capsys.readouterr().out == ""


async def test_line_mode_streams_deltas_and_closes_the_line_once(capsys):
    """Line mode echoes each body delta without a newline, so the
    authoritative reply is never repeated; the finish closes the line once, the
    turn end prints nothing, and reasoning stays off stdout."""
    ui = ChatUI()
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_REASONING, detail={"text": "thinking hard"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "echo: "}))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "hi"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "echo: hi"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "echo: hi"}))
    assert capsys.readouterr().out == "echo: hi\n"


async def test_line_mode_prints_a_reply_that_never_streamed(capsys):
    """A call with no deltas prints its reply at the finish; an empty reply
    (failure or cancel) prints nothing."""
    ui = ChatUI()
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": "done"}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": "done"}))
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}))
    await ui._render(Event(kind=EventKind.TURN_FINISHED, detail={"reply": ""}))
    assert capsys.readouterr().out == "done\n"


async def test_line_mode_closes_a_streamed_line_when_the_call_fails(capsys):
    """A failed call's finish carries an empty reply; the line still ends
    once, keeping what was already printed."""
    ui = ChatUI()
    await ui._render(Event(kind=EventKind.TURN_STARTED))
    await ui._render(Event(kind=EventKind.ASSISTANT_DELTA, detail={"text": "partial"}))
    await ui._render(Event(kind=EventKind.ASSISTANT_FINISHED, detail={"reply": ""}))
    assert capsys.readouterr().out == "partial\n"


# --- slash completion ---------------------------------------------------------


class _PluginHook:
    """A plugin command source that tries to shadow the built-in reload."""

    def commands(self):
        return [
            [
                SimpleNamespace(name="reload", summary="shadowed"),
                SimpleNamespace(name="tools", summary="list the aggregated toolset"),
            ]
        ]


def test_the_completion_catalogue_keeps_builtins_ahead_of_plugin_commands():
    """The built-in reload is listed once, with the front's summary; a plugin
    command of the same name never shadows it, and new plugin names join."""
    ctx = cast(Any, SimpleNamespace(hook=_PluginHook()))
    assert ChatUI._commands(ctx) == [
        ("model", "switch the model, or pick one"),
        ("profile", "switch the active profile (restarts the session)"),
        ("changes", "review the files changed this turn"),
        ("reload", "reload config and credentials"),
        ("new", "start a fresh session"),
        ("sessions", "list, switch or start saved sessions"),
        ("compact", "fold old turns into a summary"),
        ("quit", "leave the session"),
        ("tools", "list the aggregated toolset"),
    ]


async def test_a_slash_shows_every_command_and_the_word_narrows_it():
    """A bare slash word opens the candidate list; typing on filters by prefix,
    and a word no command starts with closes it."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        assert command_panel(app) is not None
        assert command_names(app) == [
            "export",
            "model",
            "reload",
            "sessions",
            "compact",
            "quit",
            "tools",
        ]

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
        assert app.query_one("#prompt-editor", TextArea).text == "/tools "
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
        assert app.query_one("#prompt-editor", TextArea).text == "/model "
        assert command_panel(app) is None
        assert queued(bridge) == []
        assert app.focused is app.query_one("#prompt-editor", TextArea)


async def test_down_and_up_move_the_completion_highlight():
    """The app's arrow bindings walk the candidates while the panel is up; the
    menu's own list keeps its bindings when the panel is down."""
    app = ChatApp(Bridge(), commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        panel = command_panel(app)
        assert panel is not None
        assert panel.selected() == "export"
        await pilot.press("down")
        assert panel.selected() == "model"
        await pilot.press("up")
        assert panel.selected() == "export"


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
        assert app.query_one("#prompt-editor", TextArea).text == "/to"


async def test_the_menu_and_the_completion_never_coexist(coco_home):
    """Opening the menu takes the completion panel down; a subsequent accept
    path cannot run against a hidden list."""
    bridge = Bridge()
    app = ChatApp(bridge, commands=COMMANDS)
    async with app.run_test() as pilot:
        await pilot.press("/")
        await pilot.pause()
        assert command_panel(app) is not None
        app.toggle_menu()
        await pilot.pause()
        assert command_panel(app) is None
        await serve(bridge, model_server(app), app)
        await pilot.pause()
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
        assert app.query_one("#prompt-editor", TextArea).text == "/tools "
        await pilot.press("enter")  # submit
        assert queued(bridge) == [("line", "/tools ")]


async def test_the_layout_aligns_chrome_with_the_editors_inner_column():
    """The kimi-style gutter: transcript and status sit two columns in, the
    same column the editor's text starts at inside its border; the editor box
    itself spans the full width."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_user("hi")
        await pilot.pause()
        block = blocks(app)[0]
        assert block.region.x == 2
        assert app.query_one("#status", Static).content_region.x == 2
        assert app.query_one("#prompt-row", Horizontal).region.x == 0


async def test_the_status_fold_hint_appears_only_with_a_result_to_fold():
    """A second status line carries ctrl+t only while a completed result can
    be folded or unfolded; a one-line result is already on the rail, so it
    offers no hint at all."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        assert "ctrl+t" not in status_text(app)
        app.show_tool({"call": "t1", "tool": "read_file", "args": '{"path": "x"}'})
        app.show_tool({"call": "t1", "tool": "read_file", "result": "one line only"})
        await pilot.pause()
        assert "ctrl+t" not in status_text(app)
        app.show_tool({"call": "t2", "tool": "read_file", "result": "line\nanother"})
        await pilot.pause()
        assert "ctrl+t expand" in status_text(app)
        app.action_toggle_detail()
        await pilot.pause()
        assert "ctrl+t collapse" in status_text(app)


# --- session history and the options panel --------------------------------------


def info(session_id: str, title: str, updated: str, turns: int) -> SessionInfo:
    """One session listing's data."""
    return SessionInfo(id=session_id, title=title, updated=updated, turns=turns)


def sessions_view(*ids: str) -> PanelView:
    """An options view shaped like the sessions panel's: ``(new session)``
    first, then one row per session id -- the id is the row's value, never
    its text."""
    return PanelView(
        kind="options",
        title="sessions",
        options=(
            PanelOption("(new session)", "new"),
            *(PanelOption(f"row {session_id}", session_id) for session_id in ids),
        ),
    )


def form_view(title: str, error: str = "") -> PanelView:
    """A form view shaped like the model panel's add-model form: the model
    name, wire id and params, under ``title``."""
    return PanelView(
        kind="form",
        title=title,
        fields=(PanelField("name", "model name"), PanelField("model", "model id"), PanelField("params", "params")),
        error=error,
    )


def options_panel(app) -> OptionsPanel | None:
    """The floating options panel while it is mounted; None when closed or an
    info panel stands in its place."""
    found = list(app.query(OptionsPanel))
    return found[0] if found else None


def floating_panel(app) -> OptionsPanel | InfoPanel | None:
    """The floating panel while one stands -- a picker or an info panel, the
    one surface -- and None with none."""
    return app._panel


def panel_rows(app) -> list[str]:
    """The options panel's row labels, in list order; the panel must be mounted."""
    panel = options_panel(app)
    assert panel is not None
    options = panel.query_one(OptionList)
    return [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]


def panel_row_ids(app) -> list[str]:
    """The options panel's row ids: positions, so no value rides an id."""
    panel = options_panel(app)
    assert panel is not None
    options = panel.query_one(OptionList)
    return [str(options.get_option_at_index(i).id) for i in range(options.option_count)]


async def test_load_history_replays_the_stored_blocks_in_order():
    """A loaded session replays through the live render entry points: the
    question, a tool result keyed to its call id, and the replies land as the
    same blocks a live turn paints, in stored order -- the stale transcript is
    gone."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_user("stale")
        app.show_assistant("stale reply")
        assert len(blocks(app)) == 2

        app.load_history(
            [
                Message.human("hello"),
                Message.agent("", tool_calls=(ToolCall(id="t1", name="read_thing", arguments="{}"),)),
                Message.tool("t1", "the content"),
                Message.agent("done"),
            ]
        )
        await pilot.pause()  # the stale blocks' removal flushes with the frame
        assert [type(block) for block in blocks(app)] == [
            UserBlock,
            ToolBlock,
            AgentBlock,
        ], "a tool-call-only assistant turn leaves no blank bubble"
        tool = tool_blocks(app)[0]
        assert tool.call_id == "t1"
        assert tool.state == "done"
        assert tool.tool == "", "the stored transcript has no tool name"
        assert tool.result == "the content", "the result rides the block for ctrl+t"
        assert "done" in block_text(blocks(app)[-1])


async def test_load_history_replays_a_stored_user_image():
    """A stored user turn replays its text and names each image, the same
    second line the live echo renders."""
    image = ImagePart(
        media_type="image/png",
        data=base64.b64encode(PNG_BYTES).decode("ascii"),
        name="shot.png",
    )
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.load_history([Message.human("look", images=(image,))])
        await pilot.pause()
        assert [type(block) for block in blocks(app)] == [UserBlock]
        rendered = block_text(blocks(app)[0])
        assert "look" in rendered
        assert "▸ shot.png · 12 B" in rendered


async def test_load_history_replays_a_stored_thinking_block():
    """A stored assistant message's reasoning replays as a folded thinking
    block above its reply -- the same widget, fold line and ctrl+t surface the
    live path folds to."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.load_history(
            [
                Message.human("hello"),
                replace(Message.agent("done"), reasoning="some thinking"),
            ]
        )
        await pilot.pause()  # the stale blocks' removal flushes with the frame
        assert [type(block) for block in blocks(app)] == [UserBlock, ReasoningBlock, AgentBlock]
        reasoning = blocks(app)[1]
        assert isinstance(reasoning, ReasoningBlock)
        assert not reasoning.expanded, "replayed thinking lands folded"
        assert reasoning.result == "some thinking"
        rendered = block_text(reasoning)
        assert "thinking · 13 chars" in rendered
        assert "some thinking" not in rendered

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert reasoning.expanded, "ctrl+t unfolds the replayed thinking"
        assert "some thinking" in block_text(reasoning)


async def test_load_history_clears_and_keeps_the_placeholder_rules():
    """An empty history clears the transcript and leaves the placeholder (it
    belongs to an empty session); a non-empty one retires it, like a live
    turn does."""
    app = ChatApp(Bridge())
    async with app.run_test():
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.placeholder
        app.load_history([])
        assert not transcript(app).children
        assert editor.placeholder, "an empty session keeps its placeholder"

        app.load_history([Message.human("hello")])
        assert len(blocks(app)) == 1
        assert editor.placeholder == "", "a non-empty history retires it"


async def test_the_options_panel_docks_rows_and_submits_the_choice():
    """An options view floats its rows above the editor, the view's title on
    the border, the list holding the focus and the editor off the floor.
    Choosing a row takes the panel down at once and queues the panel's
    submission with the row's value -- read from the widget's table, since a
    row's id is only its position. Through the panel server the submission
    becomes the sessions panel's ``/sessions <id>``, the line the drive's
    ``receive`` hands over."""
    bridge = Bridge()
    app = ChatApp(bridge)
    view = PanelView(
        kind="options",
        title="sessions",
        options=(
            PanelOption("(new session)", "new"),
            PanelOption("11-08 15:30  hello there (2 turns)", "20261108-150001"),
            PanelOption("11-07 09:00  earlier question (1 turn)", "20261107-090005"),
        ),
    )
    async with app.run_test() as pilot:
        app.show_panel("sessions", view)
        await pilot.pause()
        panel = options_panel(app)
        assert panel is not None
        assert panel.border_title == "sessions"
        assert panel_rows(app) == [
            "(new session)",
            "11-08 15:30  hello there (2 turns)",
            "11-07 09:00  earlier question (1 turn)",
        ]
        assert panel_row_ids(app) == ["opt-0", "opt-1", "opt-2"]
        assert panel.query_one(OptionList).has_focus, "the list takes the focus"
        editor = app.query_one("#prompt-editor", TextArea)
        assert editor.can_focus is False, "the editor is off the floor"
        assert app.check_action("submit_prompt", ()) is False
        assert app.check_action("detail_up", ()) is False

        await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        assert intents(bridge) == [Intent("submit", "sessions", "20261108-150001")]
        assert queued(bridge) == [("intent", Intent("submit", "sessions", "20261108-150001"))]
        assert options_panel(app) is None, "down at the choice, not at the resolution"
        assert editor.can_focus is True and editor.has_focus
        assert app.check_action("submit_prompt", ()) is True

        ui = ChatUI()
        ui._ctx = cast(Context, SimpleNamespace(hook=SimpleNamespace(panels=lambda: [(SessionsPanel(),)])))
        await ui._handle(intents(bridge)[0], ui._ctx, bridge, app)
        assert await bridge.receive() == "/sessions 20261108-150001", "the panel sends the switch line"


async def test_the_options_panels_first_row_submits_and_escape_closes():
    """The first row is highlighted by default and submits its value -- the
    sessions panel's ``/sessions new``; escape takes the panel down without
    submitting anything and puts the editor back on the floor. A second view
    refills the standing panel's rows in place, before or after its mount."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        app.show_panel("sessions", sessions_view("s1"))
        app.show_panel("sessions", sessions_view("s2"))
        await pilot.pause()
        assert panel_rows(app) == ["(new session)", "row s2"], "the view at mount is the latest"
        await pilot.press("enter")
        await pilot.pause()
        assert intents(bridge) == [Intent("submit", "sessions", "new")]
        assert options_panel(app) is None

        app.show_panel("sessions", sessions_view("s1"))
        await pilot.pause()
        panel = options_panel(app)
        assert panel is not None
        app.show_panel("sessions", sessions_view("s2", "s3"))
        await pilot.pause()
        assert options_panel(app) is panel, "the standing panel takes the new rows"
        assert panel_rows(app) == ["(new session)", "row s2", "row s3"]
        assert panel.query_one(OptionList).has_focus
        await pilot.press("escape")
        await pilot.pause()
        assert options_panel(app) is None
        assert app.query_one("#prompt-editor", TextArea).has_focus
        assert intents(bridge) == [Intent("submit", "sessions", "new")], "escape submitted nothing"


async def test_an_options_row_marks_the_current_selection_and_shows_its_hint():
    """A row reads its label, then ``← current`` while it is the active
    selection, then its hint; an empty title leaves the border untitled."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_panel(
            "model",
            PanelView(
                kind="options",
                title="",
                options=(
                    PanelOption("glm-5.3", "glm/glm-5.3", current=True),
                    PanelOption("add provider", "add", "type + secret"),
                ),
            ),
        )
        await pilot.pause()
        panel = options_panel(app)
        assert panel is not None
        assert panel_rows(app) == ["glm-5.3  ← current", "add provider  type + secret"]
        assert panel.border_title == ""
        assert panel_row_ids(app) == ["opt-0", "opt-1"], "a slash in a value never reaches an id"


async def test_the_menu_and_the_options_panel_never_coexist(coco_home):
    """The panels never share the floor: a picker over the open menu takes
    it -- the same floating surface, re-pointed at the sessions -- the menu
    over the picker takes it back, and the list that stands holds the focus
    either way."""
    bridge = Bridge()
    app = ChatApp(bridge)
    async with app.run_test() as pilot:
        await open_menu(pilot, app, bridge)
        assert menu_panel(app) is not None
        app.show_panel("sessions", sessions_view("s1"))
        await pilot.pause()
        assert menu_panel(app) is None
        panel = options_panel(app)
        assert panel is not None and panel.query_one(OptionList).has_focus
        assert panel_rows(app) == ["(new session)", "row s1"], "the standing list took the rows"
        app.toggle_menu()
        await pilot.pause()
        assert intents(bridge)[-1] == Intent("open", MODEL)
        await serve(bridge, model_server(app), app)
        await pilot.pause()
        assert menu_panel(app) is not None
        assert menu_options(app).has_focus
        assert app.query_one("#prompt-editor", TextArea).can_focus is False


async def test_a_startup_panel_takes_the_floor_from_the_first_surface_menu(coco_home):
    """A valueless ``--resume`` opens the sessions panel while the app is still
    mounting -- the view queues until the app is ready -- and the model panel,
    the session's first surface when nothing is selected, gives way to it:
    the picker stands, its list holds the focus, and no model panel is even
    asked for."""
    bridge = Bridge()
    view = sessions_view("s1")
    app = ChatApp(bridge, open_panel=MODEL, on_ready=lambda: app.show_panel("sessions", view))
    async with app.run_test() as pilot:
        await pilot.pause()
        assert menu_panel(app) is None, "the picker replaces the first-surface menu"
        assert intents(bridge) == [], "and the front never asked for the menu"
        panel = options_panel(app)
        assert panel is not None and panel.query_one(OptionList).has_focus
        assert "no model selected" in status_text(app), "the ribbon still says why the menu opened"


def test_line_mode_has_no_panel_surface(capsys):
    """Line mode has no panel surface: ``open_panel`` answers False and
    prints nothing, so the drive lists the sessions itself -- the numbered
    rows are its report, on stderr, with the ids the ``/sessions <id>``
    switch needs to name."""
    assert LineUI().open_panel("sessions") is False
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_session_list_names_an_empty_store():
    """An empty store reads ``no saved sessions``, not an empty report."""
    assert session_list(()) == "no saved sessions"
    assert "1. s1" in session_list((info("s1", "t", "2026-11-08 15:30:12", 1),))


async def test_export_writes_the_visible_transcript_to_the_named_file(tmp_path):
    """/export never crosses the bridge: the front answers it with the blocks
    the screen holds. A tool's folded detail exports in full -- the fold
    bounds the screen, not a copy."""
    bridge = Bridge()
    app = ChatApp(bridge)
    target = tmp_path / "out.md"
    async with app.run_test() as pilot:
        app.show_user("why?")
        app.show_delta("the answer")
        app._tick()
        app.finish_assistant("the answer")
        app.show_tool(
            {"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo"}
        )
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = f"/export {target}"
        await pilot.press("enter")
        await pilot.pause()

    text = target.read_text(encoding="utf-8")
    assert f"{USER_GLYPH} why?" in text
    assert "the answer" in text
    assert "read_file  a.txt" in text
    assert "    one\n    two" in text, "the whole result lands, not the fold line"
    assert queued(bridge) == [], "a front command never reaches the drive"


async def test_export_defaults_to_a_timestamped_file_in_the_working_directory(
    tmp_path, monkeypatch
):
    """A bare /export picks a timestamped name in the working directory, so a
    second export never overwrites the first."""
    monkeypatch.chdir(tmp_path)
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_user("hello")
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = "/export"
        await pilot.press("enter")
        await pilot.pause()

    found = list(tmp_path.glob("coco-transcript-*.md"))
    assert len(found) == 1
    assert "hello" in found[0].read_text(encoding="utf-8")


async def test_export_reports_a_write_failure_as_a_notice(tmp_path):
    """A directory named by mistake leaves the transcript on screen and says
    why the write failed."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_user("hello")
        editor = app.query_one("#prompt-editor", TextArea)
        editor.text = f"/export {tmp_path}"
        await pilot.press("enter")
        await pilot.pause()
        notices = [block for block in blocks(app) if isinstance(block, NoticeBlock)]
    assert notices
    assert "export failed" in block_text(notices[-1])


def test_the_completion_catalogue_offers_export():
    """The front's own command is offered beside the drive's catalogue."""
    app = ChatApp(Bridge(), commands=(("tools", "list the toolset"),))

    assert ("export", "write the transcript to a Markdown file") in app.commands
    assert ("tools", "list the toolset") in app.commands


async def test_alt_arrows_move_the_fold_selection_and_ctrl_t_toggles_it():
    """alt+up/alt+down walk the completed foldables -- tool results and folded
    thinking -- so an earlier call's output can be read without losing the
    newest; the ribbon names the target and ctrl+t toggles exactly it."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_tool({"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo"})
        app.show_tool({"tool": "run_command", "args": '{"command": "ls"}', "result": "exit 0\nmore"})
        app.show_reasoning("deep")
        app._collapse_reasoning()
        reasoning = blocks(app)[2]
        assert isinstance(reasoning, ReasoningBlock)

        assert app._detail_target is reasoning
        assert "thinking" in status_text(app)
        assert reasoning.selected

        await pilot.press("alt+up")
        await pilot.pause()
        assert app._detail_target is tool_blocks(app)[1]
        assert "run_command" in status_text(app)
        assert tool_blocks(app)[1].selected
        assert not reasoning.selected

        await pilot.press("ctrl+t")
        await pilot.pause()
        assert tool_blocks(app)[1].expanded
        assert "collapse" in status_text(app)

        await pilot.press("alt+down")
        await pilot.pause()
        assert app._detail_target is reasoning


async def test_alt_arrows_clamp_at_both_ends_of_the_foldables():
    """The walk stops at the oldest and at the newest instead of wrapping."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_tool({"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo"})
        app.show_tool({"tool": "run_command", "args": '{"command": "ls"}', "result": "exit 0\nmore"})
        oldest = tool_blocks(app)[0]

        await pilot.press("alt+up")
        await pilot.press("alt+up")
        await pilot.pause()
        assert app._detail_target is oldest

        await pilot.press("alt+down")
        await pilot.press("alt+down")
        await pilot.pause()
        assert app._detail_target is tool_blocks(app)[1]


async def test_loading_a_session_resets_the_fold_selection():
    """A replayed transcript starts with no foldables and no selection: the
    hint retires with the transcript it pointed into."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.show_tool({"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo"})
        await pilot.pause()
        app.load_history([Message.human("hello")])
        await pilot.pause()
        assert app._details == []
        assert app._detail_target is None
        assert "ctrl+t" not in status_text(app)


async def test_a_configured_keymap_moves_the_fold_selection():
    """keymap.yaml's overrides reach the fold walk: the configured chord moves
    the selection and the default alt+up is gone."""
    from coco.agent import keymap

    app = ChatApp.configured(keymap.bindings({"detail_up": ("f4",)}))(Bridge())
    async with app.run_test() as pilot:
        app.show_tool({"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo"})
        app.show_tool({"tool": "run_command", "args": '{"command": "ls"}', "result": "exit 0\nmore"})
        await pilot.press("f4")
        await pilot.pause()
        assert app._detail_target is tool_blocks(app)[0]

        await pilot.press("alt+up")
        await pilot.pause()
        assert app._detail_target is tool_blocks(app)[0], "the default chord is gone"


async def test_the_thinking_row_tracks_the_turn_states():
    """The thinking row is mounted at the transcript tail while the turn
    thinks, removed while a tool runs or an approval waits, remounted when
    the turn returns to thinking, and gone once the turn ends. An appended
    block leaves the row last."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.turn_started()
        await pilot.pause()
        row = app.query_one(".thinking-row", Static)
        assert transcript(app).children[-1] is row
        assert "thinking" in block_text(row)

        app.show_notice("note")
        await pilot.pause()
        assert transcript(app).children[-1] is row, "an appended block leaves the row last"

        app.tool_started("x")
        await pilot.pause()
        assert not app.query(".thinking-row")

        app.tool_finished()
        await pilot.pause()
        assert transcript(app).children[-1] is app.query_one(".thinking-row", Static)

        app.approval_waiting()
        await pilot.pause()
        assert not app.query(".thinking-row")

        app.approval_answered()
        await pilot.pause()
        assert transcript(app).children[-1] is app.query_one(".thinking-row", Static)

        app.turn_finished()
        await pilot.pause()
        assert not app.query(".thinking-row")


async def test_the_state_segment_is_empty_while_thinking():
    """Thinking names nothing on the bar: its row lives in the transcript."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        app.turn_started()
        await pilot.pause()
        assert app._state_text() == ""

        app.tool_started("x")
        assert app._state_text().startswith("▸ running x")

        app.tool_finished()
        await pilot.pause()
        assert app._state_text() == ""


async def test_a_finish_with_counts_feeds_the_ctx_segment():
    """One committed call's counts are recorded and the newest input count
    rides the ctx segment; an empty or malformed finish records nothing."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_usage({"input_tokens": "45200", "output_tokens": "1200"})
        app.show_usage({})
        app.show_usage({"input_tokens": "nope", "output_tokens": "1200"})
        await pilot.pause()
        assert app._usage_log == [(45200, 1200)]
        assert "ctx 45.2k" in status_text(app)


async def test_the_status_layout_reads_each_side_from_the_constructor():
    """The constructor's sides choose the segments and their order: a ctx
    left side and a model right side render where they were asked to."""
    app = chat(status=(("ctx",), ("model",)))
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_model("glm/fast")
        app.show_usage({"input_tokens": "45200", "output_tokens": "1200"})
        await pilot.pause()
        row = status_text(app)
        assert "ctx 45.2k" in row
        assert "glm / fast (glm-4.5-flash)" in row
        assert row.index("ctx 45.2k") < row.index("glm / fast")


async def test_ctrl_o_opens_the_selected_folds_whole_text():
    """The viewer takes the selected foldable's full result under a title
    naming it and its size; escape closes it."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_tool({"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo\nthree"})
        await pilot.pause()
        await pilot.press("ctrl+o")
        await pilot.pause()
        viewer = app.screen
        assert isinstance(viewer, ViewerScreen)
        assert viewer._title == "read_file · 13 chars"
        assert "one\ntwo\nthree" in block_text(viewer.query_one("#viewer-text", Static))

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ViewerScreen)


async def test_ctrl_o_falls_back_to_the_live_replys_whole_buffer():
    """With no foldable selected, ctrl+o shows the streaming reply's complete
    buffer, including the head the live tail window hides."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_delta("head\n" + "x" * (_LIVE_PAINT_LIMIT + 10))
        app._paint_live()
        await pilot.press("ctrl+o")
        await pilot.pause()
        viewer = app.screen
        assert isinstance(viewer, ViewerScreen)
        assert viewer._title.startswith("reply · ")
        assert "head" in block_text(viewer.query_one("#viewer-text", Static))

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ViewerScreen)


async def test_ctrl_u_opens_the_token_ledger():
    """Every recorded call lists its input and output counts under the
    session totals; the title counts the calls."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_usage({"input_tokens": "100", "output_tokens": "5"})
        app.show_usage({"input_tokens": "200", "output_tokens": "6"})
        await pilot.press("ctrl+u")
        await pilot.pause()
        viewer = app.screen
        assert isinstance(viewer, ViewerScreen)
        assert viewer._title == "usage · 2 calls"
        body = block_text(viewer.query_one("#viewer-text", Static))
        assert "total  in 300  out 11" in body

        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, ViewerScreen)


async def test_ctrl_u_with_no_record_opens_nothing():
    """An empty ledger has nothing to show: the key does nothing."""
    app = ChatApp(Bridge())
    async with app.run_test() as pilot:
        await pilot.press("ctrl+u")
        await pilot.pause()
        assert not isinstance(app.screen, ViewerScreen)


async def test_the_viewer_keys_yield_while_the_menu_holds_the_floor(coco_home):
    """The menu owns the floor: neither viewer chord fires beneath it."""
    bridge = Bridge()
    app = chat(bridge)
    async with app.run_test() as pilot:
        await open_menu(pilot, app, bridge)
        assert menu_panel(app) is not None
        assert app.check_action("open_detail", ()) is False
        assert app.check_action("open_usage", ()) is False


async def test_a_configured_keymap_moves_the_viewer_keys():
    """keymap.yaml's overrides reach both viewers: the configured chords open
    them and the default ctrl+o and ctrl+u no longer do."""
    from coco.agent import keymap

    app = ChatApp.configured(keymap.bindings({"open_detail": ("f6",), "open_usage": ("f7",)}))(
        Bridge()
    )
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_tool({"tool": "read_file", "args": '{"path": "a.txt"}', "result": "one\ntwo"})
        app.show_usage({"input_tokens": "100", "output_tokens": "5"})
        await pilot.press("f6")
        await pilot.pause()
        assert isinstance(app.screen, ViewerScreen)
        await pilot.press("escape")
        await pilot.pause()

        await pilot.press("f7")
        await pilot.pause()
        assert isinstance(app.screen, ViewerScreen)
        assert app.screen._title == "usage · 1 call"


def test_the_status_layout_defaults_to_identity_and_turn_state():
    """A missing document leaves the shipped layout: model and review left,
    ctx and state right."""
    assert statusbar.parse(None) == (*statusbar.DEFAULTS, ())


def test_a_non_mapping_status_file_is_reported_and_ignored():
    """The file must be a table of sides to segment lists."""
    left, right, problems = statusbar.parse(["model"])

    assert (left, right) == statusbar.DEFAULTS
    assert problems and "table" in problems[0]


def test_an_unknown_status_segment_is_reported_and_dropped():
    """An unknown name costs its entry, not the side's known entries."""
    left, right, problems = statusbar.parse({"left": ["ctx", "nope"]})

    assert left == ("ctx",)
    assert right == statusbar.DEFAULTS[1]
    assert any("nope" in problem for problem in problems)


def test_an_empty_status_side_stays_empty():
    """An explicitly empty side paints nothing rather than falling back."""
    assert statusbar.parse({"left": []}) == ((), statusbar.DEFAULTS[1], ())


def test_a_status_file_is_read_from_the_config_home(coco_home):
    """Both sides come from status.yaml beside state.yaml."""
    write_yaml(status_file(), {"left": ["ctx"], "right": ["review", "state"]})

    assert statusbar.read() == (("ctx",), ("review", "state"), ())


def test_an_absent_status_file_is_the_defaults(coco_home):
    """No file is the shipped layout, not a problem."""
    left, right, problems = statusbar.read()

    assert (left, right) == statusbar.DEFAULTS
    assert problems == ()


def test_a_malformed_status_file_is_a_problem_and_the_defaults(coco_home):
    """An unreadable file is one problem and the defaults."""
    status_file().write_text("not: [valid", encoding="utf-8")

    left, right, problems = statusbar.read()

    assert (left, right) == statusbar.DEFAULTS
    assert problems and "cannot read" in problems[0]


async def test_the_thinking_row_retires_once_the_body_streams():
    """The row announces thinking, not output: the first non-empty body
    fragment removes it, and the next call's thinking brings it back."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.turn_started()
        await pilot.pause()
        assert app.query(".thinking-row")
        app.show_delta("")
        await pilot.pause()
        assert app.query(".thinking-row")  # an empty fragment is not output yet
        app.show_delta("hello")
        await pilot.pause()
        assert not app.query(".thinking-row")
        app.tool_finished()  # the next call begins: thinking again
        await pilot.pause()
        assert app.query(".thinking-row")


def test_a_folded_thinking_block_stamps_its_duration():
    """The fold line keeps how long the thinking ran."""
    block = ReasoningBlock()
    block.extend("abcdefghij")
    block.collapse()
    assert "· 0:00" in block_text(block)


async def test_the_tok_segment_and_thinking_row_read_the_session_total():
    """The bar's tok segment and the thinking row both read the session's
    running token total."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_usage({"input_tokens": "45200", "output_tokens": "1200"})
        app.show_usage({"input_tokens": "900", "output_tokens": "100"})
        await pilot.pause()
        assert "tok 47.4k" in status_text(app)
        app.turn_started()
        await pilot.pause()
        assert "47.4k tok" in block_text(app.query_one(".thinking-row", Static))


async def test_a_write_notifies_and_keeps_the_change_history_for_the_turn():
    """A finished write raises one notice and joins the turn's change history;
    the same path written twice leaves two entries, in time order."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.show_tool(
            {
                "call": "t1",
                "tool": "write_file",
                "args": '{"path": "a.py"}',
                "result": "created a.py (2 lines, 10 bytes)\n+one\n+two",
            }
        )
        app.show_tool(
            {
                "call": "t2",
                "tool": "edit_file",
                "args": '{"path": "a.py"}',
                "result": "edited a.py (1 replaced; 2 -> 3 lines)\n--- a/a.py\n+++ b/a.py\n-one\n+three",
            }
        )
        assert [(change.path, change.verb, change.added, change.removed) for change in app._changes] == [
            ("a.py", "created", 2, 0),
            ("a.py", "edited", 1, 1),
        ], "the rail is a history: a second edit is a second entry"
        notices = [block_text(block) for block in blocks(app) if isinstance(block, NoticeBlock)]
        assert any("✎ created a.py (+2 -0)" in notice for notice in notices)
        assert any("✎ edited a.py (+1 -1)" in notice for notice in notices)

        app.turn_started()
        assert app._changes == [], "a new turn starts with no changes"


async def test_ctrl_g_toggles_the_right_hand_change_rail():
    """The rail appears beside the transcript when a file changes, shows the
    patch unfolded and highlighted, and ctrl+g hides and restores it."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(140, 30)) as pilot:
        app.show_tool(
            {
                "call": "t1",
                "tool": "write_file",
                "args": '{"path": "a.py"}',
                "result": "created a.py (2 lines, 10 bytes)\n+one\n+two",
            }
        )
        await pilot.pause()
        rail = app.query_one(ChangeRail)
        assert rail.display, "a change opens the rail"
        card = rail.query_one(ChangeCard)
        assert "a.py" in block_text(card) and "+one" in block_text(card)

        await pilot.press("ctrl+g")
        await pilot.pause()
        assert not rail.display
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert rail.display


async def test_a_changes_open_with_no_changes_is_a_notice():
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)):
        app.action_open_changes()
        assert not app.query_one(ChangeRail).display
        assert "no files changed this turn" in block_text(blocks(app)[-1])


def test_a_file_change_parses_the_patch_counts():
    change = _file_change(
        {
            "tool": "edit_file",
            "args": '{"path": "b.py"}',
            "result": "edited b.py (1 -> 2 lines)\n--- a/b.py\n+++ b/b.py\n-old\n+new\n+extra",
        }
    )
    assert change is not None
    assert (change.path, change.verb, change.added, change.removed) == ("b.py", "edited", 2, 1)
    assert _file_change({"tool": "write_file", "args": "{}", "result": "created x (1 lines)"}) is None
    created = _file_change(
        {"tool": "write_file", "args": '{"path": "x.py"}', "result": "created x.py (3 lines, 20 bytes)"}
    )
    assert created is not None
    assert (created.verb, created.diff, created.added, created.removed) == ("created", "", 3, 0)


async def test_clicking_a_thinking_row_opens_it():
    """The mouse twin of ctrl+t: thinking lands folded and a click opens the
    reasoning text, a second click folds it again."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_reasoning("a private thought")
        app._tick()
        (block,) = blocks(app)
        assert isinstance(block, ReasoningBlock)
        assert not block.expanded
        assert "a private thought" not in block_text(block)
        await pilot.pause()
        await pilot.click(ReasoningBlock)
        await pilot.pause()
        assert block.expanded
        assert "a private thought" in block_text(block)
        await pilot.click(ReasoningBlock)
        await pilot.pause()
        assert not block.expanded
        assert "a private thought" not in block_text(block)


async def test_clicking_a_tool_rail_unfolds_and_folds_it():
    """The mouse twin of ctrl+t: a click on a multi-line result unfolds the
    body as code, a second click folds it; a one-line rail stays put."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(100, 30)) as pilot:
        app.show_tool(
            {"call": "t1", "tool": "run_command", "args": '{"command": "ls"}', "result": "exit 0\na\nb"}
        )
        (block,) = tool_blocks(app)
        assert not block.expanded
        await pilot.pause()
        await pilot.click(ToolBlock)
        await pilot.pause()
        assert block.expanded
        await pilot.click(ToolBlock)
        await pilot.pause()
        assert not block.expanded

        app.show_tool(
            {"call": "t2", "tool": "read_file", "args": '{"path": "x"}', "result": "one line"}
        )
        single = tool_blocks(app)[1]
        await pilot.pause()
        await pilot.click(offset=(single.region.x + 2, single.region.y))
        await pilot.pause()
        assert not single.expanded


async def test_clicking_a_change_notice_reveals_the_rail():
    """The notice is the shortcut: clicking it shows the rail (even after it
    was hidden), with the patch already unfolded."""
    app = ChatApp(Bridge())
    async with app.run_test(size=(140, 30)) as pilot:
        app.show_tool(
            {
                "call": "t1",
                "tool": "edit_file",
                "args": '{"path": "a.py"}',
                "result": "edited a.py (1 -> 2 lines)\n--- a/a.py\n+++ b/a.py\n-old\n+new",
            }
        )
        await pilot.pause()
        rail = app.query_one(ChangeRail)
        rail.display = False
        await pilot.click(ChangeNotice)
        await pilot.pause()
        assert rail.display
        assert "+new" in block_text(rail.query_one(ChangeCard))
