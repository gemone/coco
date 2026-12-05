"""The UI plugin: a textual chat front on a tty, line mode everywhere else.

``Gate`` and ``Console`` are the whole front contract (``coco.agent.capabilities``
documents both), so the drive never learns which frontend it got. On a tty the
front is a textual app on its own thread; a ``Bridge`` carries lines, cancels
and approvals across the thread boundary. Off a tty this file is the line-mode
implementation: stdin lines, typer.echo rendering, no prompts.
"""

import asyncio
import contextlib
import io
import json
import math
import os
import signal
import sys
import threading
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol

import anyio
import typer
from coco.agent import attachments, keymap, state, statusbar
from coco.agent.bridge import Bridge, Intent
from coco.agent.capabilities import Console, Gate
from coco.agent.catalogue import CatalogueError, ModelChoice, ProviderInfo, choices, providers
from coco.agent.panels import APPROVAL, _turn_count
from coco.agent.provider import ECHO_IMPL
from coco.api import Panel, PanelOption, PanelSpec, PanelView, PromptHistory, SessionInfo, ToolView, UiSpec
from coco.api.context import Context
from coco.api.errors import CocoError, DiscoveryError
from coco.api.models import Event, EventKind, ImagePart, Message
from coco.api.plugin import Plugin
from coco.api.provider import Model
from coco.core.config import load
from coco.core.discovery import plugins
from coco.core.paths import config_file, project_config_file
from coco.core.yaml import read_yaml, write_yaml
from rich.console import Console as RichConsole
from rich.console import Group
from rich.errors import StyleSyntaxError
from rich.markdown import Markdown
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static, TextArea
from textual.widgets.option_list import Option


class ViewerScreen(ModalScreen[None]):
    """A scrollable overlay holding one block's full text.

    The transcript bounds a live reply to a tail window and folds tool results,
    so the viewer is where the whole text is readable. The title names the
    source and its size; the body scrolls with the arrows, and escape closes.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close", "close"),
        Binding("up", "scroll(-1)", "scroll up", show=False),
        Binding("down", "scroll(1)", "scroll down", show=False),
    ]

    def __init__(self, title: str, body: str) -> None:
        super().__init__()
        self._title = title
        self._body = body

    def compose(self) -> ComposeResult:
        with Container(id="viewer") as box:
            box.border_title = self._title
            with VerticalScroll(id="viewer-body"):
                yield Static(Text(self._body), id="viewer-text")

    def on_mount(self) -> None:
        """Bound the body to the rows a screen leaves around the modal, so the
        title stays visible and the body scrolls beneath it."""
        body = self.query_one("#viewer-body", VerticalScroll)
        body.styles.max_height = max(3, self.app.size.height - 10)

    def action_scroll(self, direction: int) -> None:
        """Move the body by a few rows when the text overflows."""
        self.query_one("#viewer-body", VerticalScroll).scroll_relative(
            y=direction * 3, animate=False
        )

    def action_close(self) -> None:
        self.dismiss(None)


#: The tool rail's headline width, ellipsis included: the path, command line
#: or pattern a contributed view titles a row with, and the first-argument
#: summary when no view does.
_HEADLINE = 60

#: The ribbon's spinner frames, one per 0.12s tick while a turn runs.
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

#: A live reply renders at most its trailing ``_LIVE_PAINT_LIMIT`` characters
#: while streaming; the finish renders the whole buffer once. Rendering the
#: whole buffer made a paint cost grow with the reply -- measured 0.24s at 10k
#: characters and 2.8s at 250k -- and the app thread also feeds keystrokes and
#: every ``call_from_thread`` from the loop, so a long stream starved input
#: (echo measured 2.6s near 100k). The tail keeps each paint near 0.1s however
#: long the reply grows. Above the limit a paint still waits
#: ``_LIVE_PAINT_SECONDS``, so the bounded paint stays a small share of the
#: thread. The finish always renders everything, so nothing streamed is left
#: unpainted.
_LIVE_PAINT_LIMIT = 12_000
_LIVE_PAINT_SECONDS = 0.5
_LIVE_PAINT_RATE = 150_000

#: Prefixed to a live block's windowed tail so a reader scrolled up can see the
#: text is cut, not the whole reply. Retired by the finish's full render.
_LIVE_TAIL_MARK = "…\n\n"

#: How long the clipboard probe may run off the app thread before the action
#: gives up. The tool itself has its own timeout inside ``attachments``; this
#: bounds the whole hop.
_PASTE_TIMEOUT = 6.0

#: How long the second ctrl+c may follow the first for the app to exit. The
#: first press cancels the turn and arms the exit; a later press starts over.
_EXIT_WINDOW = 2.0

#: Commands the front answers itself, offered alongside the drive's catalogue
#: in completion. ``export`` never crosses the bridge: it writes what the
#: screen shows, which only the front holds.
_FRONT_COMMANDS = (("export", "write the transcript to a Markdown file"),)

#: The front contract: the automatic tty probe, the TUI-only entry, and the
#: print entry.
FrontMode = Literal["auto", "tui", "line"]

#: The refusal ``coco agent`` prints without a terminal. The CLI's pre-check
#: and the plugin's tty gate share it so both paths say the same thing.
NEEDS_TERMINAL = "coco agent needs a terminal; use `coco chat` for line mode"


def _paint_due(last: float, size: int, now: float) -> bool:
    """Whether a live block of ``size`` characters may repaint now.

    Both the reply and the thinking block render their whole content, and both
    share the app thread with input; past the limit the same budget applies.
    """
    if size <= _LIVE_PAINT_LIMIT:
        return True
    return now - last >= max(_LIVE_PAINT_SECONDS, size / _LIVE_PAINT_RATE)


def _clip(text: str, width: int = _HEADLINE) -> str:
    """Clip text to ``width`` characters, marking the cut with an ellipsis."""
    return text if len(text) <= width else text[: width - 1] + "…"


def _live_tail(text: str) -> str:
    """The text a live block paints: the whole buffer, or its marked tail.

    Bounded at ``_LIVE_PAINT_LIMIT`` so a paint's cost does not grow with the
    reply; the finish renders the whole text once.
    """
    if len(text) <= _LIVE_PAINT_LIMIT:
        return text
    return _LIVE_TAIL_MARK + text[-_LIVE_PAINT_LIMIT:]


def _char_count(count: int) -> str:
    """A compact character count: plain below 1000, one decimal above."""
    return f"{count / 1000:.1f}k" if count >= 1000 else str(count)


def session_list(infos: Sequence[SessionInfo]) -> str:
    """The line-mode session list: one numbered row per saved session, with
    the ids the ``/sessions <id>`` switch needs to name."""
    if not infos:
        return "no saved sessions"
    return "\n".join(
        f"{n}. {info.id}  {info.title} ({_turn_count(info.turns)})" for n, info in enumerate(infos, 1)
    )


def _args_summary(arguments: str) -> str:
    """The rail's argument summary: the first value of the first key, clipped;
    the raw arguments when they do not parse; empty when there are none."""
    if not arguments:
        return ""
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return _clip(arguments)
    if not isinstance(parsed, dict):
        return _clip(arguments)
    if not parsed:
        return ""
    return _clip(str(next(iter(parsed.values()))))


def _view_arguments(args: str) -> dict[str, Any]:
    """The call's arguments as the view hook receives them: the parsed
    mapping, empty when the clipped JSON does not parse or is not an object."""
    try:
        parsed = json.loads(args)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _tool_state(result: str) -> str:
    """The rail state a finished call lands in: failed on a tool error."""
    return (
        "failed"
        if result.startswith(("(error:", "(unknown tool:", "(invalid arguments:", "(denied"))
        else "done"
    )


def _duration(seconds: float | None) -> str:
    """A call's wall time for the rail: nothing while it runs or under 0.05s,
    ``4.2s`` under a minute, ``m:ss`` beyond."""
    if seconds is None or seconds < 0.05:
        return ""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}:{rest:02d}"


def _meta_text(view: ToolView | None, state: str, result: str, error: str) -> Text | None:
    """The right-aligned rail metadata.

    A view decides: its ``meta`` and the duration the host formats join on
    `` · ``, error-styled when the call failed and dim otherwise. The fold's
    one line joins them when nothing unfolds it -- a one-line ``body`` is
    content the rail would otherwise drop (a one-line ``read_file`` showed
    only its path), and a raw one-line result stands in the same way when the
    view gave no status of its own; under a view that did give one the raw
    line is already summarized there. Without a view the rail reads the
    result itself: a single-line result has no detail line to live under, so
    the rail carries it (``created n.txt (3 lines, 13 bytes)``) and a
    failure's first line is its reason; a longer result folds beneath instead.
    """
    if view is not None:
        parts = [part for part in (view.meta, _duration(view.duration)) if part]
        fold = view.body if view.body is not None else result
        lines = fold.splitlines()
        line = lines[0].strip() if state != "running" and len(lines) == 1 else ""
        if line and (view.body is not None or not view.meta):
            parts.append(line)
        return Text(" · ".join(parts), style=error if view.failed else "dim") if parts else None
    lines = result.splitlines()
    first = lines[0] if lines else ""
    if state == "failed" and first:
        return Text(first, style=error)
    if state == "done" and len(lines) == 1 and first:
        return Text(first, style="dim")
    return None


def _two_column(left: Text, right: Text) -> Table:
    """One line with the right side against the transcript's trailing edge."""
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1)
    grid.add_column(justify="right")
    grid.add_row(left, right)
    return grid


#: Below this many columns the right-aligned metadata is dropped: the rail
#: keeps its glyph and text, the exit codes and reasons give way to width.
_NARROW = 60


def _is_narrow(width: int) -> bool:
    """Narrow, unless the widget has not been laid out yet (width 0)."""
    return 0 < width < _NARROW


def _trailing_backslashes(text: str) -> int:
    """The run of backslashes closing ``text``; ``0`` when it does not."""
    return len(text) - len(text.rstrip("\\"))


def _tool_line(
    tool: str,
    headline: str,
    state: str,
    meta: Text | None,
    *,
    accent: str,
    ok: str,
    error: str,
    narrow: bool = False,
) -> Text | Table:
    """One tool rail line; with meta it is a two-column grid so the meta sits
    against the right edge of the transcript."""
    glyph, style = {
        "running": ("▸", accent),
        "done": ("●", ok),
        "failed": ("✕", error),
    }[state]
    line = Text()
    line.append(f"{glyph} ", style=style)
    line.append(tool, style="bold")
    if headline:
        line.append(f"  {headline}")
    if meta is None or narrow:
        return line
    return _two_column(line, meta)


def _provider_entry(raw: Any, provider: str) -> Any:
    """The provider table one configuration layer holds, or None."""
    if not isinstance(raw, dict):
        return None
    section = raw.get("provider")
    if not isinstance(section, dict):
        return None
    return section.get(provider)


def _parse_params(text: str) -> dict[str, Any]:
    """Parse the form's ``key=value,...`` field into request parameters.

    Values read as integers, floats and booleans; everything else stays a
    string. Empty entries and entries without a key are rejected: they are
    typos, not parameters.
    """
    params: dict[str, Any] = {}
    if not text.strip():
        return params
    for segment in text.split(","):
        segment = segment.strip()
        if not segment:
            raise ValueError("params: empty entry")
        key, separator, value = segment.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"params: expected key=value, got {segment!r}")
        if key == "id":
            raise ValueError("params: 'id' is set by the model id field")
        params[key] = _parse_value(value.strip())
    return params


def _parse_value(value: str) -> Any:
    """One parameter value: boolean, integer or float when it reads as one."""
    if value in ("true", "false"):
        return value == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else value


#: The user rail glyph (U+276F), built from its code point because the lint
#: reads the literal as ambiguous.
_USER_GLYPH = chr(0x276F)

#: The attached-image glyph (U+25B8), likewise built from its code point.
_IMAGE_GLYPH = chr(0x25B8)


def _image_size(image: ImagePart) -> int:
    """The image's raw byte count, derived from its base64 payload."""
    padding = len(image.data) - len(image.data.rstrip("="))
    return len(image.data) * 3 // 4 - padding


def _human_size(size: int) -> str:
    """A short size label: ``342 KB``, ``12 B``, ``1.4 MB``."""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{round(size / 1024)} KB"
    return f"{size / (1024 * 1024):.1f} MB"


class UserBlock(Static):
    """A user turn: the accent glyph and the plain text, never markup.

    Attached images add a dim line per image under the question -- the
    terminal renders no pixels, so it names each image and its size instead.
    """

    def __init__(
        self,
        text: str,
        *,
        accent: str,
        images: Sequence[ImagePart] = (),
        muted: str = "dim",
    ) -> None:
        rendered = Text()
        rendered.append(f"{_USER_GLYPH} ", style=accent)
        rendered.append(text)
        for image in images:
            label = image.name or "image"
            rendered.append(
                f"\n  {_IMAGE_GLYPH} {label} · {_human_size(_image_size(image))}",
                style=muted,
            )
        super().__init__(rendered)


class AgentBlock(Static):
    """An agent reply: rendered Markdown, indented, no glyph.

    A block built with text is a finished reply and renders once. A block
    built empty is the live reply: :meth:`extend` accumulates painted
    fragments and :meth:`repaint` re-renders the buffer as Markdown, and
    :meth:`finalize` pins the authoritative reply as the block's last render.
    """

    def __init__(self, text: str = "") -> None:
        self._buffer = text
        super().__init__(Markdown(text) if text else Text())

    @property
    def text(self) -> str:
        """The text the block currently renders."""
        return self._buffer

    def extend(self, chunk: str) -> None:
        """Append one painted fragment to the buffer, without repainting."""
        self._buffer += chunk

    def repaint(self) -> None:
        """Re-render the buffer as Markdown, bounded to the tail while live.

        A streamed paint renders at most ``_LIVE_PAINT_LIMIT`` trailing
        characters so a long reply does not make every tick cost more; the
        finish renders the whole text once.
        """
        self.update(Markdown(_live_tail(self._buffer)))

    def finalize(self, text: str) -> None:
        """Replace the streamed buffer with the authoritative reply."""
        self._buffer = text
        self.update(Markdown(text) if text else Text())


class ReasoningBlock(Static):
    """Streamed model reasoning: dim plain text, never Markdown.

    While the call streams the block shows expanded -- a muted ``thinking``
    header over the text. :meth:`collapse` folds it to one summary line,
    ``thinking · {count} chars``; ``result``, ``expanded`` and :meth:`toggle` are the
    same ctrl+t surface a completed tool block offers.
    """

    def __init__(self, *, accent: str = "cyan", muted: str = "dim") -> None:
        self.result = ""
        #: Whether the reasoning text is shown; folded once the body starts.
        self.expanded = True
        #: Always foldable: even empty, the header and its char count are two
        #: states, so the fold hint keeps pointing at a block that has one.
        self.has_detail = True
        #: Whether alt+up/alt+down currently points here; the fold line
        #: carries the accent while it does.
        self.selected = False
        #: While the call streams, paints are bounded to the tail; folding ends
        #: the stream, so a later expand renders the whole text once.
        self._streaming = True
        #: When the thinking phase opened (first fragment) and how long it
        #: ran; the fold line stamps the duration once the block folds.
        self._started = time.monotonic()
        self._seconds: float | None = None
        self._accent = accent
        self._muted = muted
        super().__init__(self._content())

    def extend(self, chunk: str) -> None:
        """Accumulate one reasoning fragment without repainting."""
        self.result += chunk

    def collapse(self) -> None:
        """Fold to the one-line summary; an already folded block stays folded."""
        self._streaming = False
        if self._seconds is None:
            self._seconds = time.monotonic() - self._started
        if self.expanded:
            self.expanded = False
            self.repaint()

    def toggle(self) -> None:
        """Expand or fold the reasoning text."""
        self.expanded = not self.expanded
        self.repaint()

    @property
    def label(self) -> str:
        """The name the ribbon hint uses: thinking blocks are not tool calls."""
        return "thinking"

    def _content(self) -> Group:
        """The header and text while expanded, the summary line when folded.

        An expanded streaming block shows the tail window; the whole text lands
        when the fold ends the stream and the reader expands it again.
        """
        if self.expanded:
            text = _live_tail(self.result) if self._streaming else self.result
            return Group(
                Text("thinking", style=self._muted),
                Text(text, style=self._muted),
            )
        line = f"thinking · {_char_count(len(self.result))} chars"
        if self._seconds is not None:
            seconds = int(self._seconds)
            line += f" · {seconds // 60}:{seconds % 60:02d}"
        return Group(
            Text(
                line,
                style=self._accent if self.selected else self._muted,
            )
        )

    def repaint(self) -> None:
        """Re-render the block from its accumulated text."""
        self.update(self._content())


class NoticeBlock(Static):
    """One notice line: the warning glyph and the plain text, never markup."""

    def __init__(self, text: str, *, warn: str) -> None:
        super().__init__(Text(f"⚠ {text}", style=warn))


class ToolBlock(Static):
    """One tool call; the same widget walks running -> done/failed in place.

    A contributed :class:`ToolView` shapes the row when there is one -- its
    headline, its status and failure, and the body the fold holds -- and the
    result text alone shapes it otherwise. A completed call whose folded text
    runs to more than one line grows one dim detail line under the rail
    (``n lines``); ``expanded`` unfolds the stored text beneath it. A one-line
    result -- ``wrote notes.txt (3 lines, 12 bytes)``, ``exit 0``, a view's
    one-line body -- has nothing to unfold, so it stays on the rail as the
    metadata and offers no fold. The loop
    already bounds results, so the whole text lives on the block and the fold
    adds no state of its own. The view is display only: the stored result
    stays the raw text, and the export carries that.
    """

    def __init__(
        self,
        tool: str,
        arguments: str = "",
        *,
        call: str | None = None,
        result: str | None = None,
        view: ToolView | None = None,
        accent: str = "cyan",
        ok: str = "green",
        error: str = "red",
        muted: str = "dim",
    ) -> None:
        self.tool = tool
        self.call_id = call
        self.arguments = arguments
        #: The contributed view the rail renders; None is the generic rail.
        self.view = view
        #: Whether the stored result is unfolded under the rail.
        self.expanded = False
        #: Whether alt+up/alt+down currently points here; the fold summary
        #: line carries the accent while it does.
        self.selected = False
        self._accent = accent
        self._ok = ok
        self._error = error
        self._muted = muted
        self._settle(result, view)
        super().__init__(self._content())

    def _settle(self, result: str | None, view: ToolView | None) -> None:
        """Derive the rail from a result and its view: running while no
        result has landed, then failed -- the view says so or, without one,
        the result text opens with a tool error -- else done. The headline is
        the view's, or the arguments' summary when no view contributes one."""
        self.result = result or ""
        self.view = view
        if result is None:
            self.state = "running"
        elif view is not None:
            self.state = "failed" if view.failed else "done"
        else:
            self.state = _tool_state(result)
        self.headline = _clip(view.headline) if view is not None else _args_summary(self.arguments)

    def on_resize(self, _event: object) -> None:
        """The rail's metadata depends on the width; repaint when it changes."""
        self._paint()

    def _narrow(self) -> bool:
        """Narrow terminal, tolerating the pre-init render (``_content`` runs
        before ``Static.__init__`` has attached the widget; the size property
        refuses to answer until then)."""
        try:
            return _is_narrow(self.size.width)
        except AttributeError, RuntimeError:
            return False

    def update_running(self) -> None:
        """Back to the running rail for a fresh attempt, with no view yet."""
        self._settle(None, None)
        self.expanded = False
        self._paint()

    def update_finished(self, result: str, view: ToolView | None = None) -> None:
        """The result settles the rail: failed when the view says so or the
        result is a tool error, done otherwise."""
        self._settle(result, view)
        self._paint()

    def toggle(self) -> None:
        """Fold or unfold the stored result; idle states have nothing to fold."""
        if not self.has_detail:
            return
        self.expanded = not self.expanded
        self._paint()

    def repaint(self) -> None:
        """Re-render the block; the selection marker rides the same paint."""
        self._paint()

    @property
    def label(self) -> str:
        """The rail's tool name, as the ribbon hint names it."""
        return self.tool

    def export_text(self) -> str:
        """The block as plain text for the transcript export: the rail line,
        then the whole result.

        The fold bounds the screen, not a copy: the export is where the full
        output is worth having, so it is not limited to the detail line. The
        body is the raw result even when a view shapes the fold -- the view is
        display only.
        """
        head = f"{self.tool}  {self.headline}".rstrip()
        if not self.result:
            return head
        body = "\n".join(f"    {line}" for line in self.result.splitlines())
        return f"{head}\n{body}"

    @property
    def fold_text(self) -> str:
        """The text the fold holds: the view's body, or the raw result when
        the view leaves the body to the host."""
        if self.view is not None and self.view.body is not None:
            return self.view.body
        return self.result

    @property
    def has_detail(self) -> bool:
        """Whether there is a fold at all: only a settled call whose folded
        text runs to more than one line. A one-line result is already on the
        rail in full, so folding it would show nothing new. Derived rather than stored:
        ``state`` and the fold text are written from several places, and this is
        the one reading of them the fold hint depends on."""
        return self.state != "running" and len(self.fold_text.splitlines()) > 1

    def _content(self) -> Text | Table | Group:
        """The rail line, plus the fold summary and the folded text when
        unfolded."""
        main = _tool_line(
            self.tool,
            self.headline,
            self.state,
            _meta_text(self.view, self.state, self.result, self._error),
            accent=self._accent,
            ok=self._ok,
            error=self._error,
            narrow=self._narrow(),
        )
        if not self.has_detail:
            return main
        #: ``splitlines``, not ``split("\\n")``: a result ending in a newline
        #: has no trailing blank line, and the count says what the fold shows.
        lines = self.fold_text.splitlines()
        #: The view's own summary, else the count of what the fold shows.
        summary = self.view.detail if self.view is not None else ""
        count = f"{len(lines)} lines"
        #: The block's own CSS indent is two columns; two more spaces put the
        #: detail rail at the design's four-column indent.
        details = [
            Text(f"  │ {summary or count}", style=self._accent if self.selected else self._muted)
        ]
        if self.expanded:
            details.extend(Text(f"  │ {line}", style=self._muted) for line in lines)
        return Group(main, *details)

    def _paint(self) -> None:
        self.update(self._content())


def _export_block(block: Static, width: int) -> str:
    """One transcript block as plain text for the export.

    An agent reply exports its Markdown source -- the exact text the block
    renders, without paying a full re-render for a long one. Everything else
    exports through a plain Rich console, which is what the screen shows: a
    folded thinking block lands folded, a notice keeps its glyph.
    """
    if isinstance(block, AgentBlock):
        return block.text
    if isinstance(block, ToolBlock):
        return block.export_text()
    content = block.content
    if isinstance(content, Text):
        return content.plain
    console = RichConsole(
        width=width,
        record=True,
        file=io.StringIO(),
        color_system=None,
        force_terminal=False,
    )
    console.print(content)
    return console.export_text().rstrip("\n")


class _Foldable(Protocol):
    """The ctrl+t surface a completed block offers: the text it folds, whether
    it is unfolded, whether it has anything to unfold at all, and the toggle
    between the two. ``ToolBlock`` and ``ReasoningBlock`` match it
    structurally; no union has to widen when the next foldable block lands.

    ``has_detail`` is what the fold hint asks: a one-line result is on screen
    in full, so pointing ctrl+t at it would promise text that is already there.
    ``selected`` marks the one alt+up/alt+down points at; ``label`` names it
    in the ribbon hint.
    """

    result: str
    expanded: bool
    selected: bool

    @property
    def label(self) -> str: ...

    @property
    def has_detail(self) -> bool: ...

    def toggle(self) -> None: ...
    def repaint(self) -> None: ...


def _size_panel(panel: Container, rows: int, cap: int) -> None:
    """Give a floating panel an explicit height: its border plus the rows.

    The panel is an overlay inside the prompt row, where an ``auto`` height
    cannot measure the option list (the row's layout has no space to hand
    down): the list would collapse to zero rows. The height is the list's
    content height, capped, plus the one-cell border on each side.
    """
    panel.styles.height = min(rows, cap) + 2


class MenuPanel(Container):
    """The unified menu: a floating panel above the editor, toggled by a bare
    ``/model`` line -- it overlays the transcript without reflowing it.

    Rows: every configured model, the active one marked as such (a selection
    reuses the drive's ``/model <provider>/<model>`` line over the bridge),
    then one add-model row per configured provider and a final row that adds a
    whole new provider. A provider with no models is exactly what its add row
    is for, so no provider is ever offered as an unreachable switch.
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "close", "close")]

    def __init__(self, chat: ChatApp) -> None:
        # The app is passed in, not taken from ``self.app``: that property is
        # typed ``App``, and the screens need the concrete front.
        super().__init__()
        self._chat = chat
        # The height must be explicit before the first layout: as an overlay
        # in the prompt row, an auto height cannot measure the list.
        selectable = [choice for choice in chat.choices if choice.type != ECHO_IMPL]
        configurable = [provider for provider in chat.providers if provider.type != ECHO_IMPL]
        _size_panel(self, len(selectable) + len(configurable) + 1, 12)

    def compose(self) -> ComposeResult:
        app = self._chat
        # Echo is a development adapter: a hand-written provider using it stays
        # callable through /model, but it is never offered by the menu.
        selectable = [choice for choice in app.choices if choice.type != ECHO_IMPL]
        configurable = [provider for provider in app.providers if provider.type != ECHO_IMPL]
        options: list[Option] = [
            Option(
                choice.label + ("  ← current" if choice.selection == app.selection else ""),
                id=f"model:{choice.selection}",
            )
            for choice in selectable
        ]
        options.extend(
            Option(f"add model · {provider.name}", id=f"add:{provider.name}") for provider in configurable
        )
        options.append(Option("add provider…", id="add"))
        yield OptionList(*options, id="menu", markup=False)

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def action_close(self) -> None:
        """escape: leave the menu, changing nothing."""
        self._chat.close_menu()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dispatch one row: send the /model line or push the form; the menu
        closes unless the form takes over the floor."""
        option_id = event.option.id or ""
        self._chat.close_menu()
        if option_id == "add":
            self._chat.push_screen(AddModelScreen(self._chat))
        elif option_id.startswith("add:"):
            self._chat.push_screen(AddModelScreen(self._chat, option_id.removeprefix("add:")))
        elif option_id.startswith("model:"):
            self._chat.switch_model(option_id.removeprefix("model:"))


class OptionsPanel(Container):
    """The floating surface an ``options`` panel view mounts: the view's rows
    in a list above the editor, titled with the view's title.

    The surface knows no panel semantics: a row is the option's label, then
    ``← current`` while the option is the active selection, then its hint;
    choosing one reports the option's value to the app as that panel's
    submission, and escape closes choosing nothing. A row's id is its
    position -- textual ids take no ``:`` and a value need not read as an
    identifier -- and the values sit in a table on the widget, read by the row
    chosen. A new view refills the list in place rather than remounting:
    textual prunes a removed widget a turn later, so a rebuild under an id
    still in use clashes.
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "close", "close")]

    def __init__(self, chat: ChatApp, name: str, view: PanelView) -> None:
        # The app is passed in, not taken from ``self.app``: that property is
        # typed ``App``, and the screens need the concrete front.
        super().__init__()
        self._chat = chat
        self._list: OptionList | None = None
        self.show(name, view)

    def show(self, name: str, view: PanelView) -> None:
        """Point the surface at one panel's view: the rows become the view's
        options, the title its title, and the height the row count, capped --
        explicit before the first layout, since as an overlay in the prompt
        row an auto height cannot measure the list. Before the mount the rows
        wait for ``compose``; afterwards the list is refilled where it stands
        and the highlight returns to the first row."""
        self.panel = name
        self.border_title = view.title
        self._values = [option.value for option in view.options]
        self._rows = [
            Option(
                option.label
                + ("  ← current" if option.current else "")
                + (f"  {option.hint}" if option.hint else ""),
                id=f"opt-{index}",
            )
            for index, option in enumerate(view.options)
        ]
        _size_panel(self, len(view.options), 12)
        options = self._list
        if options is None:
            return
        options.clear_options()
        options.add_options(self._rows)
        options.highlighted = 0
        self.refresh(layout=True)

    def compose(self) -> ComposeResult:
        options = OptionList(*self._rows, id="menu", markup=False)
        self._list = options
        yield options

    def on_mount(self) -> None:
        """The list takes the focus: the editor is off the floor while the
        panel is up, so the keys land on the rows. A panel pruned before its
        compose mounted no list, and has nothing to focus."""
        if self._list is not None:
            self._list.focus()

    def action_close(self) -> None:
        """escape: leave the panel, choosing nothing."""
        self._chat.close_panel()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """A chosen row is the panel's submission: stopped here -- the app's
        own handlers never see it -- and reported with the value the row
        stands for; the panel closes either way."""
        event.stop()
        self._chat.submit_panel(self.panel, self._values[event.option_index])


class CommandPanel(Container):
    """The slash completion: a floating candidate list above the editor.

    The editor keeps focus while the panel is up -- the panel mirrors what is
    being typed, it is never typed into. Rows read ``/name  summary``; the
    highlighted row's bare name is what an accept inserts.
    """

    def __init__(self, commands: Sequence[tuple[str, str]]) -> None:
        super().__init__()
        self.commands: list[tuple[str, str]] = list(commands)
        _size_panel(self, len(self.commands), 6)

    def compose(self) -> ComposeResult:
        yield OptionList(*self._options(), id="menu", markup=False)

    def _options(self) -> list[Option]:
        return [Option(f"/{name}  {summary}", id=name) for name, summary in self.commands]

    def on_mount(self) -> None:
        """Start on the first row; a fresh filter does the same."""
        self.query_one(OptionList).highlighted = 0

    def set_commands(self, commands: Sequence[tuple[str, str]]) -> None:
        """Replace the candidates and highlight the first; focus does not move."""
        self.commands = list(commands)
        options = self.query_one(OptionList)
        options.clear_options()
        options.add_options(self._options())
        options.highlighted = 0
        _size_panel(self, len(self.commands), 6)
        self.refresh(layout=True)

    def selected(self) -> str | None:
        """The highlighted command's bare name."""
        options = self.query_one(OptionList)
        index = options.highlighted
        return None if index is None else options.get_option_at_index(index).id


class AddModelScreen(ModalScreen[None]):
    """The add-model form: one model under an existing provider, or a whole new
    provider with its first model.

    The provider mode comes from the menu row that pushed the form; ``None``
    asks for the provider's connection fields too. Saving writes config.yaml
    only -- the form never sees a credential, ``secret`` is the name of one --
    then reloads the front's catalogue and asks the drive for the new
    ``provider/model`` selection. The write happens here, on the TUI thread:
    one small file rewrite, deliberately tiny I/O with no loops; handing it to
    the trio side would need a new bridge kind for one write.
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "cancel")]

    def __init__(
        self,
        chat: ChatApp,
        provider: str | None = None,
        *,
        model: str = "",
        name: str = "",
    ) -> None:
        super().__init__()
        self._chat = chat
        self._provider = provider
        self._model_id = model
        self._name = name

    def compose(self) -> ComposeResult:
        new_provider = self._provider is None
        with Container(id="add-model") as box:
            box.border_title = "add provider" if new_provider else f"add model · {self._provider}"
            if new_provider:
                types = ", ".join(self._chat.types) or "(no adapters discovered)"
                yield Static("provider")
                yield Input(id="provider", placeholder="glm")
                yield Static("type")
                yield Input(id="type", placeholder=types)
                yield Static("base url (optional)")
                yield Input(id="url", placeholder="(adapter default)")
                yield Static("secret name (optional)")
                yield Input(id="secret", placeholder="glm_api_key")
            yield Static("model name")
            yield Input(id="name", value=self._name, placeholder="glm-5.3")
            yield Static("model id")
            yield Input(id="model-id", value=self._model_id, placeholder="glm-4.5")
            yield Static("params (optional, key=value,...)")
            yield Input(id="params", placeholder="max_tokens=8192, temperature=0.7")
            yield Static("", id="error")

    def on_mount(self) -> None:
        self.query_one(f"#{self._fields()[0]}", Input).focus()

    def _fields(self) -> tuple[str, ...]:
        """The input ids in compose order; enter walks them and the last saves."""
        if self._provider is None:
            return ("provider", "type", "url", "secret", "name", "model-id", "params")
        return ("name", "model-id", "params")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter walks the fields in order; the last one submits the form.
        Stopped here so the app's own submitted-line handler never treats a
        form field as a chat line."""
        event.stop()
        fields = self._fields()
        field_id = event.input.id or ""
        index = fields.index(field_id) if field_id in fields else len(fields) - 1
        if index + 1 >= len(fields):
            self._save()
        else:
            self.query_one(f"#{fields[index + 1]}", Input).focus()

    def action_cancel(self) -> None:
        """escape: leave the form, saving nothing."""
        self.dismiss(None)

    def _save(self) -> None:
        """Validate, write config.yaml, then select the new model; the form
        stays up over any problem.

        The config is re-read whole and re-written whole, so sections the form
        knows nothing about survive.
        """
        provider = self._provider
        type_name = ""
        url = ""
        secret = ""
        if provider is None:
            provider = self.query_one("#provider", Input).value.strip()
            type_name = self.query_one("#type", Input).value.strip()
            url = self.query_one("#url", Input).value.strip()
            secret = self.query_one("#secret", Input).value.strip()
        name = self.query_one("#name", Input).value.strip()
        model_id = self.query_one("#model-id", Input).value.strip()
        raw_params = self.query_one("#params", Input).value.strip()
        error = self._reject(provider, type_name, name, model_id)
        params: dict[str, Any] = {}
        if error is None:
            try:
                params = _parse_params(raw_params)
            except ValueError as exc:
                error = str(exc)
        if error is not None:
            self.query_one("#error", Static).update(error)
            return
        try:
            selection = self._persist(
                provider,
                name,
                model_id,
                type_name=type_name,
                url=url,
                secret=secret,
                params=params,
            )
        except Exception as exc:  # a broken or unwritable file must not kill the front
            self.query_one("#error", Static).update(f"cannot save: {exc}")
            return
        self._chat.refresh_catalogue()
        self._chat.switch_model(selection)
        self._chat.show_notice(f"selected {selection}")
        self.dismiss()

    def _reject(self, provider: str, type_name: str, name: str, model_id: str) -> str | None:
        """The first problem with the form's fields, or None when it can save."""
        if self._provider is None:
            if not provider:
                return "provider: required"
            if "/" in provider:
                return "provider: must not contain '/'"
            if any(info.name == provider for info in self._chat.providers):
                return f"provider {provider!r} already exists"
            if not type_name:
                return "type: required"
            if type_name not in self._chat.types:
                known = ", ".join(self._chat.types) or "none"
                return f"type: unknown adapter {type_name!r}; available: {known}"
        if not name:
            return "model name: required"
        if "/" in name:
            return "model name: must not contain '/'"
        if any(choice.provider == provider and choice.name == name for choice in self._chat.choices):
            return f"{provider}/{name} already exists"
        if not model_id:
            return "model id: required"
        return None

    def _persist(
        self,
        provider: str,
        name: str,
        model_id: str,
        *,
        type_name: str,
        url: str,
        secret: str,
        params: dict[str, Any],
    ) -> str:
        """One merged rewrite of the configuration layer that owns the provider.

        The layers merge one level deep, so the project layer's provider table
        replaces the user layer's whole table. A model added to the shadowed
        user table would never be read; the form therefore writes wherever the
        provider already lives, and puts a new provider in the user file. The
        form writes no credential: ``secret`` is only a credential's name.
        """
        project_path = project_config_file()
        project_raw = read_yaml(project_path, what="project configuration")
        user_path = config_file()
        user_raw = read_yaml(user_path, what="configuration")
        if _provider_entry(project_raw, provider) is not None:
            path, raw = project_path, project_raw
        else:
            path, raw = user_path, user_raw
        section = raw.setdefault("provider", {})
        if not isinstance(section, dict):
            raise ValueError("provider: not a table")
        if self._provider is None:
            if (
                _provider_entry(project_raw, provider) is not None
                or _provider_entry(user_raw, provider) is not None
            ):
                raise ValueError(f"provider {provider!r} already exists")
            section[provider] = {
                "type": type_name,
                **({"url": url} if url else {}),
                **({"secret": secret} if secret else {}),
            }
        provider_table = section.get(provider)
        if not isinstance(provider_table, dict):
            raise ValueError(f"provider {provider!r} is no longer configured")
        models = provider_table.setdefault("model", {})
        if not isinstance(models, dict):
            raise ValueError(f"provider.{provider}.model: not a table")
        if name in models:
            raise ValueError(f"{provider}/{name} already exists")
        entry: dict[str, Any] = {"id": model_id}
        if params:
            entry["params"] = params
        models[name] = entry
        write_yaml(path, raw)
        return f"{provider}/{name}"


class BarSurface(Horizontal):
    """The docked bar a ``bar`` panel view mounts: the question on the left,
    one button per action on the right; hidden until a panel shows it.

    The surface knows no panel semantics: it renders the view it is handed
    and reports a pressed button to the app as that panel's submission,
    reading the value from its own table -- a button's id is its position,
    since textual ids take no ``:`` and a value need not read as an
    identifier. The buttons are pooled and updated in place, never rebuilt:
    textual prunes a removed widget a turn later, so mounting under a removed
    id clashes. The id stays ``#approval-bar`` from the hard-coded approval
    row this surface replaces, and the styling with it.
    """

    def __init__(self) -> None:
        super().__init__(id="approval-bar")
        #: The panel whose view the bar shows while it is up; None while hidden.
        self.panel: str | None = None
        #: Each pooled button with the value it submits under the view shown.
        self._actions: list[tuple[Button, str]] = []

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="approval-body"):
            yield Static("", id="approval-question")

    def show(self, name: str, view: PanelView) -> None:
        """Fill the question, point the buttons at the view's actions and
        take the floor: the first button takes the focus, so the keys have a
        place to land and a stray y never reaches the draft."""
        self.panel = name
        self.query_one("#approval-question", Static).update(Text(view.question))
        actions = list(view.actions)
        while len(self._actions) < len(actions):
            button = Button("", id=f"bar-{len(self._actions)}")
            self._actions.append((button, ""))
            self.mount(button)
        for index, (button, _) in enumerate(self._actions):
            if index < len(actions):
                button.label = actions[index].label
                button.variant = "success" if index == 0 else "error"
                button.display = True
                self._actions[index] = (button, actions[index].value)
            else:
                button.display = False
        self.display = True
        if actions:
            self._actions[0][0].focus()

    def hide(self) -> None:
        """Take the bar down; the buttons stay pooled for the next view."""
        self.display = False
        self.panel = None

    def button(self, value: str) -> Button | None:
        """The button that submits ``value`` under the view shown, if any."""
        return next((button for button, held in self._actions if held == value and button.display), None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """A press is the panel's submission; stopped here, it never reaches
        the app's own handlers."""
        event.stop()
        if self.panel is None:
            return
        value = next((held for button, held in self._actions if button is event.button), None)
        app = self.app
        if value is not None and isinstance(app, ChatApp):
            app.submit_panel(self.panel, value)


class ChatApp(App[None]):
    """The chat front: transcript, context line, prompt, the panel surfaces.

    Runs on its own thread under textual's event loop. The trio side never
    touches widgets directly -- every entry point below is either called by
    the app's own loop (key handlers) or crossed onto it via
    ``call_from_thread``. Rendering is deliberately markup-free: model output
    is data, not markup to interpret.

    The surfaces are the host's, not any panel's: a contributed view is what
    they render (:meth:`show_panel`), a press or a bound key is a submission
    back through the bridge (:meth:`submit_panel`), and the front's panel
    server on the trio side resolves which panel that is.
    """

    #: The terminal window title; the app draws no header bar of its own.
    TITLE = "coco agent"

    CSS = """
    Static#status { height: auto; width: 1fr; color: $text-muted; padding: 0 2; }
    #attachment-hint { height: 1; width: 1fr; padding: 0 2; }
    #prompt-row { height: auto; width: 1fr; margin-top: 1; border: round $panel; padding: 0 1; }
    MenuPanel { overlay: screen; offset-y: -100%; offset-x: 0; width: 100%; height: auto; margin: -1 0 0 0; border: round $panel; padding: 0 1; }
    MenuPanel #menu { border: none; width: 1fr; height: 1fr; margin: 0; padding: 0; background: transparent; }
    MenuPanel #menu:focus { border: none; }
    OptionsPanel { overlay: screen; offset-y: -100%; offset-x: 0; width: 100%; height: auto; margin: -1 0 0 0; border: round $panel; padding: 0 1; }
    OptionsPanel #menu { border: none; width: 1fr; height: 1fr; margin: 0; padding: 0; background: transparent; }
    OptionsPanel #menu:focus { border: none; }
    CommandPanel { overlay: screen; offset-y: -100%; offset-x: 0; width: 100%; height: auto; margin: -1 0 0 0; border: round $panel; padding: 0 1; }
    CommandPanel #menu { border: none; width: 1fr; height: 1fr; margin: 0; padding: 0; background: transparent; }
    #prompt-row:focus-within { border: round $primary; }
    #log { height: 1fr; padding: 0 2; }
    #log Static { width: 1fr; }
    UserBlock { margin-top: 1; }
    AgentBlock { margin-top: 1; padding-left: 2; }
    ReasoningBlock { margin-top: 1; padding-left: 2; }
    .thinking-row { margin-top: 1; padding-left: 2; }
    ToolBlock { margin-top: 1; padding-left: 2; }
    NoticeBlock { margin-top: 1; padding-left: 2; }
    #prompt { width: 2; height: 1; color: $accent; }
    #prompt-editor { border: none; height: auto; max-height: 8; padding: 0; width: 1fr; background: transparent; }
    Input { border: round $panel; }
    Input:focus { border: round $primary; }
    #approval-bar { display: none; height: auto; margin-top: 1; border: round $warning; background: $panel; padding: 0 1; align: left middle; }
    #approval-body { width: 1fr; height: auto; max-height: 6; }
    #approval-question { width: 1fr; }
    #approval-bar Button { margin-left: 1; }
    ViewerScreen { align: center bottom; }
    #viewer { width: 90; max-width: 100%; height: auto; border: round $primary; background: $panel; padding: 1 2; margin-bottom: 2; }
    #viewer-body { height: auto; }
    #viewer-text { width: 1fr; }
    #menu { border: round $primary; background: $panel; padding: 0 1; margin: 1 4; width: auto; max-width: 76; }
    #add-model { border: round $primary; background: $panel; padding: 1 2; width: 46; }
    """

    #: The default chords. ``keymap.yaml`` replaces them per action; the
    #: table, the override schema and the rationale for each chord live in
    #: ``coco.agent.keymap``.
    BINDINGS: ClassVar[list[BindingType]] = keymap.default_bindings()

    @classmethod
    def configured(cls, bindings: Sequence[BindingType]) -> type[ChatApp]:
        """A subclass carrying the given binding list.

        Textual merges bindings per class and caches the map at class
        creation. The subclass passes ``inherit_bindings=False`` so its list
        replaces the default one -- a remapped chord must remove its old key,
        not leave both active -- and the default class stays untouched for
        every other app in the process. ``types.new_class`` is how a class
        keyword reaches ``__init_subclass__``.
        """
        return types.new_class(
            cls.__name__,
            (cls,),
            {"inherit_bindings": False},
            lambda namespace: namespace.update({"BINDINGS": list(bindings)}),
        )

    def __init__(
        self,
        bridge: Bridge,
        *,
        choices: Sequence[ModelChoice] = (),
        providers: Sequence[ProviderInfo] = (),
        types: Sequence[str] = (),
        selection: str | None = None,
        open_menu: bool = False,
        commands: Sequence[tuple[str, str]] = (),
        notice: str | None = None,
        history_of: Callable[[], Sequence[str]] | None = None,
        on_history: Callable[[str], None] | None = None,
        status: Sequence[Sequence[str]] = (),
        on_ready: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._bridge = bridge
        #: Every selectable model, in configuration order.
        self.choices: tuple[ModelChoice, ...] = tuple(choices)
        #: Every configured provider; each gets an add-model row.
        self.providers: tuple[ProviderInfo, ...] = tuple(providers)
        #: The adapter names a new provider may use.
        self.types: tuple[str, ...] = tuple(types)
        #: No model selected: the menu is the session's first surface, so a
        #: session never runs with an implied model.
        self._open_menu = open_menu
        #: A setup-time problem to report once the front is mounted.
        self._notice = notice
        #: The completion catalogue: (bare name, one-line summary) pairs. The
        #: front's own commands ride alongside the drive's; only the front
        #: answers them.
        self.commands: Sequence[tuple[str, str]] = (*_FRONT_COMMANDS, *commands)
        #: Submitted lines, oldest first; ``history_of`` reads the active
        #: session's ring and ``on_history`` persists one submitted line. The
        #: plugin tracks the active session itself. A front built with neither
        #: keeps the ring for its own process only.
        self._history_of = history_of
        self._on_history = on_history
        self._history: list[str] = []
        self._cursor = 0  # index into the ring; len() is the bottom (newest+1)
        self._draft = ""
        #: The drive's active selection; None means nothing is selected.
        self._selection: str | None = selection
        #: Whether tool-call review is in effect; the status row badges it.
        self._review = False
        #: The ribbon's turn state: ready, thinking, running or waiting.
        self._state = "ready"
        #: The pending bar while one is up -- the panel's name and its view
        #: -- and None with no bar; its buttons and bound keys answer it,
        #: and while it is up the editor holds no floor.
        self._bar: tuple[str, PanelView] | None = None
        self._tool = ""
        self._turn_started: float | None = None
        #: When the first ctrl+c armed the exit; cleared by the second press,
        #: by the window expiring, or by a submit.
        self._exit_armed: float | None = None
        self._frame = 0
        #: ctrl+t's target: the last completed tool result or folded thinking.
        #: Every foldable in mount order, oldest first, and the one
        #: alt+up/alt+down points at. ``ctrl+t`` toggles the selected one.
        self._details: list[_Foldable] = []
        self._detail_index = -1
        #: The floating menu while it is open; None when closed.
        self._menu: MenuPanel | None = None
        #: The floating options panel while one is up -- the panel's rows --
        #: and None with none; while it is up the editor holds no floor.
        self._panel: OptionsPanel | None = None
        #: The slash completion panel while it is up; None when closed.
        self._command_panel: CommandPanel | None = None
        #: Called on the app thread once mounted; ChatUI holds its early
        #: front calls here until then.
        self._on_ready = on_ready
        #: The live reply block while model text streams; None between calls.
        self._live: AgentBlock | None = None
        self._last_live_paint = 0.0
        self._last_reasoning_paint = 0.0
        #: Reply text streamed but not yet painted; empty when nothing is pending.
        self._pending = ""
        #: The live reasoning block while thinking streams; None between calls.
        self._reasoning: ReasoningBlock | None = None
        #: Reasoning streamed but not yet painted; empty when nothing is pending.
        self._reasoning_pending = ""
        #: One (input, output) token pair per committed call, oldest first; the
        #: bar's ``ctx`` segment reads the newest and ctrl+u lists them all.
        self._usage_log: list[tuple[int, int]] = []
        #: The in-place thinking row while the turn sits in its thinking state;
        #: None otherwise. Re-mounted at the tail whenever a block appends.
        self._thinking: Static | None = None
        #: The bar's segment layout, each side in display order; ``status.yaml``
        #: supplies it through the constructor.
        self._status_left = tuple(status[0]) if status else statusbar.DEFAULTS[0]
        self._status_right = tuple(status[1]) if status else statusbar.DEFAULTS[1]

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        # The row is hidden until the line names a parseable image.
        yield Static("", id="attachment-hint")
        # Hidden until a panel asks; the bar sits above the prompt row, and a
        # bar view fills it: its buttons answer with a click, its actions'
        # keys with a keypress.
        yield BarSurface()
        with Horizontal(id="prompt-row"):
            yield Static(f"{_USER_GLYPH} ", id="prompt")
            yield TextArea(placeholder="message", id="prompt-editor")
        yield Static("ready", id="status")

    def on_mount(self) -> None:
        self.set_interval(0.12, self._tick)
        self.query_one("#attachment-hint", Static).display = False
        self._paint_ribbon()
        if self._notice:
            self.show_notice(self._notice)
        # What queued while the app was starting lands before the menu: a
        # valueless --resume asks for the sessions panel, and a menu mounted
        # first would be pruned before its own compose, its list never built.
        if self._on_ready is not None:
            self._on_ready()
        if self._open_menu and self._bar is None and self._panel is None:
            self.show_notice("no model selected — choose one from the menu")
            self.toggle_menu()
        self.query_one("#prompt-editor", TextArea).focus()

    @property
    def selection(self) -> str | None:
        """The active ``provider/model`` selection, or None."""
        return self._selection

    def switch_model(self, selection: str) -> None:
        """Select one model: the drive's ``/model provider/model`` line."""
        self._bridge.send(f"/model {selection}")

    def refresh_catalogue(self) -> None:
        """Re-read the provider configuration after the form wrote it; a broken
        catalogue keeps the old data and says why."""
        try:
            config = load()
            found_choices = choices(config.plugin_config)
            found_providers = providers(config.plugin_config)
        except (CatalogueError, CocoError) as exc:
            self.show_notice(f"cannot reload models: {exc}")
            return
        self.choices = found_choices
        self.providers = found_providers
        self._paint_ribbon()

    def action_swallow_tab(self) -> None:
        """Keep tab from moving focus: it accepts the highlighted command while
        the completion panel is up, and does nothing otherwise."""
        self._accept_command()

    def toggle_menu(self) -> None:
        """Open or close the floating menu above the editor -- the unified entry
        is a bare ``/model`` line. A modal (the add form) or a pending panel
        bar owns the floor while it is up, so the entry does nothing then."""
        if isinstance(self.screen, ModalScreen) or self._bar is not None:
            return
        if self._menu is not None:
            self.close_menu()
            return
        self.close_panel()  # the panels never share the floor
        self.close_commands()
        panel = MenuPanel(self)
        self._menu = panel
        self._float_above_prompt(panel)

    def close_menu(self) -> None:
        """Take the menu down and put the cursor back in the editor."""
        panel, self._menu = self._menu, None
        if panel is not None:
            panel.remove()
        self.query_one("#prompt-editor", TextArea).focus()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Slash completion: a bare ``/word`` opens the candidate list and
        narrows it as the word grows; anything else closes it."""
        if event.text_area.id == "prompt-editor":
            self._complete(event.text_area.text)

    def _complete(self, value: str) -> None:
        """Recompute the candidates for the prompt's current value."""
        if not value.startswith("/") or " " in value:
            self.close_commands()
            return
        prefix = value[1:]
        candidates = [(name, summary) for name, summary in self.commands if name.startswith(prefix)]
        if not candidates or self._menu is not None or self._panel is not None:
            self.close_commands()
            return
        panel = self._command_panel
        if panel is None:
            panel = CommandPanel(candidates)
            self._command_panel = panel
            self._float_above_prompt(panel)
        else:
            panel.set_commands(candidates)

    def _float_above_prompt(self, panel: Container) -> None:
        """Mount a panel as the prompt row's first child, floating above it.

        The panel is ``overlay: screen``, so it is excluded from the flow and
        from clipping, and ``offset-y: -100%`` lifts it by its own height: the
        transcript keeps its box, and the panel tracks the row across editor
        growth and terminal resizes without any repositioning code.
        """
        row = self.query_one("#prompt-row")
        row.mount(panel, before=self.query_one("#prompt"))

    def close_commands(self) -> None:
        """Take the completion panel down; the editor keeps the focus."""
        panel, self._command_panel = self._command_panel, None
        if panel is not None:
            panel.remove()

    def _accept_command(self) -> bool:
        """Insert the highlighted command as ``/name `` and put the panel away.
        Returns whether anything was accepted; submission stays with the next
        enter, so accepting never reaches the bridge."""
        panel = self._command_panel
        name = None if panel is None else panel.selected()
        if name is None:
            return False
        self._fill_editor(f"/{name} ")
        self.close_commands()
        return True

    def action_command_down(self) -> None:
        """down: walk the completion highlight down."""
        panel = self._command_panel
        if panel is not None:
            panel.query_one(OptionList).action_cursor_down()

    def action_command_up(self) -> None:
        """up: walk the completion highlight up."""
        panel = self._command_panel
        if panel is not None:
            panel.query_one(OptionList).action_cursor_up()

    def action_close_commands(self) -> None:
        """escape: take the completion panel down, changing nothing."""
        self.close_commands()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """The completion keys exist only while the panel is up; with it down
        the key travels on to the focused widget (the menu's own list, or the
        editor's own handling). The prompt actions need the editor to own the
        floor: while a modal (the add form), a pending panel bar, or the
        menu's or the picker's list holds it, enter and shift+enter stay
        theirs. The approval keys exist only while a bar is up to answer."""
        if action in ("approve", "refuse"):
            return self._bar is not None
        if action in ("command_down", "command_up", "close_commands"):
            return self._command_panel is not None
        if action in ("detail_up", "detail_down", "open_detail", "open_usage"):
            return (
                not isinstance(self.screen, ModalScreen)
                and self._menu is None
                and self._panel is None
            )
        if action in ("submit_prompt", "prompt_newline", "paste_image"):
            return (
                not isinstance(self.screen, ModalScreen)
                and self._bar is None
                and self._menu is None
                and self._panel is None
            )
        return True

    def action_submit_prompt(self) -> None:
        """enter: the raw editor text crosses the bridge as one line; the
        drive owns what it means -- except a bare ``/model``, which opens the
        front's own panel, and an accept of the highlighted completion, which
        only fills the editor.

        A non-command line is parsed here once, before the send, so a bad
        attachment reports while the editor still holds the text and the echo
        can name the images. The parse runs on the app thread; the attachment
        caps (8 images, 20 MiB) bound the read, and the drive parses again
        as the authoritative pass.
        """
        editor = self.query_one("#prompt-editor", TextArea)
        text = editor.text
        # A submit is a new intent: it disarms a pending double-ctrl+c exit.
        self._exit_armed = None
        # A line ending in an odd run of backslashes escapes the enter: the
        # last one folds the break instead of sending (``\\`` still sends
        # two literal backslashes), the shell line-continuation rule.
        if _trailing_backslashes(text) % 2:
            editor.text = text[:-1]
            editor.move_cursor(editor.document.end)
            editor.insert("\n")
            return
        if text.strip() == "/model":
            editor.clear()
            self._remember(text)
            self.close_commands()
            self._clear_attachment_hint()
            self.toggle_menu()
            return
        command = text.strip()
        if command == "/export" or command.startswith("/export "):
            editor.clear()
            self._remember(text)
            self.close_commands()
            self._clear_attachment_hint()
            self.export_transcript(command[len("/export") :].strip())
            return
        if self._accept_command():
            return
        if text.startswith("/"):
            # A slash command is never parsed for attachments: ``/model a/b``
            # names no image, whatever follows the command.
            self._bridge.send(text)
        else:
            try:
                _, images = attachments.parse(text)
            except attachments.AttachmentError as exc:
                # The line stays in the editor: the user can fix the path and
                # submit again instead of retyping it.
                self.show_notice(f"({exc})")
                return
            # The editor clears on submit, so the transcript would lose the
            # question; echoing it here is the front's own rendering. The
            # bridge still carries the raw line -- the drive parses it
            # authoritatively.
            if text:
                self.show_user(text, images=images)
            self._bridge.send(text)
        self._remember(text)
        editor.clear()
        self._clear_attachment_hint()

    async def action_paste_image(self) -> None:
        """alt+v: attach the clipboard's image to the line as ``@path``.

        The clipboard carries bytes while the input line carries paths, so
        the image lands in a temp file first and its path is inserted at the
        cursor. Both the probe and the write run off the app thread: a
        clipboard tool that hangs must not freeze the UI. A failure is a
        notice and leaves the editor exactly as it was.
        """
        try:
            image = await asyncio.wait_for(
                asyncio.to_thread(attachments.clipboard_image, _PASTE_TIMEOUT),
                timeout=_PASTE_TIMEOUT,
            )
            path = await asyncio.to_thread(attachments.materialize, image)
        except (attachments.AttachmentError, TimeoutError) as exc:
            self.show_notice(f"({exc})")
            return
        editor = self.query_one("#prompt-editor", TextArea)
        editor.insert(f"@{path} ", maintain_selection_offset=False)
        editor.focus()
        self._refresh_attachment_hint(editor.text)

    def action_prompt_newline(self) -> None:
        """shift+enter: put a newline in the editor, whose height follows the
        line count up to its cap."""
        self.query_one("#prompt-editor", TextArea).insert("\n")

    def _fill_editor(self, text: str) -> None:
        """Replace the editor's text and park the cursor at the end, where
        typing continues."""
        editor = self.query_one("#prompt-editor", TextArea)
        editor.text = text
        editor.move_cursor(editor.document.end)

    def _refresh_attachment_hint(self, text: str) -> None:
        """Show the images the editor's line names, or hide the row when none
        parse. Parsing reads the image files, so it runs on paste and submit
        rather than on every keystroke."""
        try:
            _, images = attachments.parse(text)
        except attachments.AttachmentError:
            images = ()
        hint = self.query_one("#attachment-hint", Static)
        if not images:
            self._clear_attachment_hint()
            return
        summary = ", ".join(
            f"{image.name or 'image'} · {_human_size(_image_size(image))}" for image in images
        )
        hint.update(Text(f"images: {summary}", style=self._token("text-muted", "dim")))
        hint.display = True

    def _clear_attachment_hint(self) -> None:
        """Empty the attachment row and hide it."""
        hint = self.query_one("#attachment-hint", Static)
        hint.update("")
        hint.display = False

    def _ring(self) -> list[str]:
        """The current ring, re-read through the adapter so a session switch
        that happened plugin-side is picked up here; a changed ring resets
        the walk to the bottom."""
        if self._history_of is None:
            return self._history
        fresh = list(self._history_of())
        cursor = len(fresh) if fresh != self._history else min(self._cursor, len(fresh))
        self._history = fresh
        self._cursor = cursor
        return self._history

    def _remember(self, line: str) -> None:
        """Ring the submitted lines: adjacent dupes collapse, the cursor resets.

        Persistence rides the history adapter when there is one -- the plugin
        keys on the session itself -- and is best-effort: a write that cannot
        land never loses the line the user just submitted.
        """
        ring = self._ring()
        if line and (not ring or line != ring[-1]):
            ring.append(line)
            if self._on_history is not None:
                with contextlib.suppress(Exception):
                    self._on_history(line)
        self._cursor = len(ring)
        self._draft = ""

    def action_history_prev(self) -> None:
        """Step back through submitted lines; the bottom entry is saved as draft."""
        if self.focused is not self.query_one("#prompt-editor", TextArea):
            return
        editor = self.query_one("#prompt-editor", TextArea)
        ring = self._ring()
        if self._cursor == len(ring):
            self._draft = editor.text
        if self._cursor > 0:
            self._cursor -= 1
            self._fill_editor(ring[self._cursor])

    def action_history_next(self) -> None:
        """Step forward; past the newest entry the saved draft comes back."""
        if self.focused is not self.query_one("#prompt-editor", TextArea):
            return
        ring = self._ring()
        if self._cursor < len(ring):
            self._cursor += 1
            self._fill_editor(
                ring[self._cursor] if self._cursor < len(ring) else self._draft
            )

    def action_cancel_turn(self) -> None:
        """ctrl+c: cancel the turn; a second press within the window exits.

        The first press always cancels -- a running turn stops, an idle app
        just arms the exit -- and the status line says so. A press after the
        window starts over, so the exit never fires on muscle memory alone.
        """
        now = time.monotonic()
        if self._exit_armed is not None and now - self._exit_armed <= _EXIT_WINDOW:
            self._exit_armed = None
            self._bridge.close()
            self.exit()
            return
        self._exit_armed = now
        self._bridge.cancel()
        self._paint_ribbon()

    async def action_quit(self) -> None:
        """The ``quit`` action: close the bridge, then leave. It ships unbound;
        the keyboard exit is the second ctrl+c."""
        self._bridge.close()
        self.exit()

    def show_panel(self, name: str, view: PanelView) -> None:
        """Mount one panel's view; the host knows no panel semantics.

        A ``bar`` takes the floor: the floating panels close, the docked
        surface fills with the view and shows, the editor can take no focus
        and submit nothing, and the first button holds the focus so the
        action keys land on the bar. The ribbon reads waiting while the bar
        is the gate's own panel. An ``options`` view floats the picker above
        the editor -- the menu and the completion close first, since the
        panels never share the floor -- with the editor off the floor and the
        rows holding the focus; a second view refills the standing picker in
        place. A picker asked for while a bar is up is refused and reported:
        the gate's question owns the floor until it is answered. The other
        kinds have no surface yet: the front reports that and mounts nothing.
        """
        if view.kind == "options":
            self._show_options(name, view)
            return
        if view.kind != "bar":
            self.show_notice(f"panel kind {view.kind!r} is not supported yet")
            return
        self.close_menu()
        panel, self._panel = self._panel, None
        if panel is not None:
            panel.remove()
        self.close_commands()  # the floating panels never share a floor with a bar
        self._bar = (name, view)
        self.query_one("#approval-bar", BarSurface).show(name, view)
        self._floor(False)
        if name == APPROVAL:
            self.approval_waiting()

    def _show_options(self, name: str, view: PanelView) -> None:
        """Float an ``options`` view above the editor: the menu and the
        completion give way, the editor leaves the floor, and the standing
        picker takes the new rows or a fresh one mounts with the focus."""
        if self._bar is not None:
            self.show_notice(f"(panel {name!r} waits: answer the bar first)")
            return
        self.close_menu()
        self.close_commands()  # the floating panels never share the floor
        self._floor(False)
        panel = self._panel
        if panel is None:
            panel = OptionsPanel(self, name, view)
            self._panel = panel
            self._float_above_prompt(panel)
        else:
            panel.show(name, view)

    def close_panel(self) -> None:
        """Take the pending panel down -- the bar, the floating picker, or
        both -- and put the editor back on the floor; with nothing pending
        there is nothing to do. The gate's own panel answers the ribbon on
        its way down."""
        bar, self._bar = self._bar, None
        panel, self._panel = self._panel, None
        if bar is None and panel is None:
            return
        if bar is not None:
            self.query_one("#approval-bar", BarSurface).hide()
            if bar[0] == APPROVAL:
                self.approval_answered()
        if panel is not None:
            panel.remove()
        self._floor(True)

    def _floor(self, on: bool) -> None:
        """Hand the editor the floor or take it away: off the floor the
        editor can take no focus, so a stray y lands on the bar, never in
        the draft."""
        editor = self.query_one("#prompt-editor", TextArea)
        editor.can_focus = on
        if on:
            editor.focus()

    def submit_panel(self, name: str, value: str) -> None:
        """One action on the pending panel -- the bar's button or bound key,
        the picker's row: the surface comes down at once -- the answer reads
        snappy -- and the submission crosses to the panel server, where the
        panel's ``submit`` resolves it."""
        if self._bar is None and self._panel is None:
            return
        self.close_panel()
        self._bridge.intent(Intent("submit", name, value))

    def open_panel(self, name: str) -> None:
        """Ask the panel server for a panel's first view."""
        self._bridge.intent(Intent("open", name))

    def _press(self, key: str) -> None:
        """A bound action key (``y`` is approve, ``n`` refuse): the pending
        bar's action bound to that key submits; nothing pending, nothing."""
        if self._bar is None:
            return
        name, view = self._bar
        for action in view.actions:
            if action.key == key:
                self.submit_panel(name, action.value)
                return

    def action_approve(self) -> None:
        """y: the pending bar's approve action; nothing pending, nothing."""
        self._press("approve")

    def action_refuse(self) -> None:
        """n: the pending bar's refuse action."""
        self._press("refuse")

    def show_user(self, text: str, images: Sequence[ImagePart] = ()) -> None:
        self._append(
            UserBlock(
                text,
                accent=self._token("accent", "cyan"),
                images=images,
                muted=self._token("text-muted", "dim"),
            )
        )

    def show_assistant(self, text: str) -> None:
        self._append(AgentBlock(text))

    def show_reasoning(self, text: str) -> None:
        """Append one reasoning fragment to the live thinking block.

        The first fragment mounts the block. Fragments only accumulate -- the
        spinner tick repaints, so the event path never re-renders -- and the
        block folds itself once the body starts or the call finishes.
        Reasoning is rendered where it arrives: every shipped adapter streams
        it before the body, so the first body fragment folds this block; a
        provider sending it after body text would have the block appear after
        that text, folded when the call finishes.
        """
        self._reasoning_pending += text
        block = self._reasoning
        if block is None:
            block = ReasoningBlock(accent=self._token("accent", "cyan"), muted=self._token("text-muted", "dim"))
            self._reasoning = block
            self._append(block)

    def _collapse_reasoning(self) -> None:
        """Fold the live thinking block and hand it to ctrl+t; the fold line's
        count covers the unpainted tail, so it flushes first."""
        block, self._reasoning = self._reasoning, None
        if block is None:
            return
        if self._reasoning_pending:
            block.extend(self._reasoning_pending)
            self._reasoning_pending = ""
        block.collapse()
        self._remember_detail(block)

    def show_delta(self, text: str) -> None:
        """Append one streamed fragment to the live reply block.

        The first body fragment folds the thinking block that preceded it,
        and the first non-empty one retires the thinking row -- the body is
        speaking, so the thinking label has nothing left to announce.
        Fragments only fill the pending buffer -- the spinner tick repaints,
        keeping the Markdown re-parse off the event path.
        """
        self._collapse_reasoning()
        block = self._live
        if block is None:
            block = AgentBlock()
            self._live = block
            self._append(block)
        if text:
            self._thinking_hide()
        self._pending += text

    def finish_assistant(self, reply: str) -> None:
        """Close the live block with the authoritative reply.

        The reply wins when non-empty; an empty one (failure or cancel) keeps
        what the block streamed. A thinking block from the same call folds
        here too -- a reasoning-only call leaves just its summary line. With
        no live block -- the call never streamed -- a non-empty reply lands as
        a finished block, and an empty one adds nothing.
        """
        self._collapse_reasoning()
        block, self._live = self._live, None
        accumulated = (block.text if block is not None else "") + self._pending
        self._pending = ""
        if block is not None:
            block.finalize(reply or accumulated)
            self._transcript().scroll_end(animate=False)
        elif reply:
            self.show_assistant(reply)

    def show_usage(self, detail: Mapping[str, str]) -> None:
        """One committed call's token accounting: appended when the finish
        carries both counts, so the ``ctx`` segment reads the newest call and
        ctrl+u lists them all; a finish without counts is not a record."""
        try:
            pair = (int(detail["input_tokens"]), int(detail["output_tokens"]))
        except (KeyError, TypeError, ValueError):
            return
        self._usage_log.append(pair)
        self._paint_ribbon()

    def _paint_live(self) -> None:
        """Feed the unpainted text to the live block and follow it.

        The paint re-renders the whole accumulated reply, so past
        ``_LIVE_PAINT_LIMIT`` characters it is throttled: an unthrottled long
        stream spends the app thread's time re-parsing Markdown and starves
        input. The pending text is not lost -- it accumulates and lands in the
        next paint, and the finish renders whatever is left.
        """
        block = self._live
        if block is None or not self._pending:
            return
        now = time.monotonic()
        if not _paint_due(self._last_live_paint, len(block.text) + len(self._pending), now):
            return
        block.extend(self._pending)
        block.repaint()
        self._pending = ""
        self._last_live_paint = now
        self._transcript().scroll_end(animate=False)

    def _paint_reasoning(self) -> None:
        """Flush the unpainted reasoning into the block, repaint it, follow it.

        Reasoning is plain text, not Markdown, but a long thinking block still
        lays out its whole content per paint -- a 50k-character stream was
        measured delaying input by roughly a third of a second. The same budget
        as the reply applies; the pending text lands in the next paint or the
        fold.
        """
        block = self._reasoning
        if block is None or not self._reasoning_pending:
            return
        now = time.monotonic()
        if not _paint_due(self._last_reasoning_paint, len(block.result) + len(self._reasoning_pending), now):
            return
        block.extend(self._reasoning_pending)
        self._reasoning_pending = ""
        block.repaint()
        self._last_reasoning_paint = now
        self._transcript().scroll_end(animate=False)

    def show_tool(self, detail: Mapping[str, str], view: ToolView | None = None) -> None:
        """One tool event: a start mounts a running block; a result updates the
        block its ``call`` id -- or, without one, the last running block of the
        same tool -- names, and lands a completed block when no start was seen.

        ``tool`` is optional: a replayed transcript (``load_history``) carries
        the call id and the result, but the tool's name lived only in the live
        events -- the rail then renders the result under a bare glyph. ``view``
        is the contributors' rendering of the call, resolved by the front
        before the event crossed to this thread; None is the generic rail.
        """
        tool = detail.get("tool", "")
        call = detail.get("call")
        if "result" not in detail:
            self._append(self._tool_block(tool, detail.get("args", ""), call, view=view))
            return
        block = self._running_tool(call, tool)
        if block is None:
            block = self._tool_block(tool, detail.get("args", ""), call, detail["result"], view=view)
            self._append(block)
            self._remember_detail(block)
            return
        block.update_finished(detail["result"], view)
        self._remember_detail(block)
        self._transcript().scroll_end(animate=False)

    def _remember_detail(self, block: _Foldable) -> None:
        """A completed call that can be unfolded -- or the thinking block just
        folded -- joins the navigable foldables, oldest first, and becomes the
        selection; the ribbon hint follows it. A result already on the rail in
        full is skipped: its fold would show nothing new, and pointing at it
        would promise text that is already there."""
        if not (block.expanded or block.has_detail):
            return
        if block not in self._details:
            self._details.append(block)
        self._select_detail(len(self._details) - 1)

    def _select_detail(self, index: int) -> None:
        """Point alt+up/alt+down at one foldable, clamped into the list.

        The block the selection leaves and the one it lands on repaint so the
        accent marker follows, and the ribbon names the new target.
        """
        if not self._details:
            self._detail_index = -1
            self._paint_ribbon()
            return
        index = max(0, min(index, len(self._details) - 1))
        previous = self._detail_target
        self._detail_index = index
        current = self._detail_target
        for block in (previous, current):
            if block is not None:
                block.selected = block is current
                block.repaint()
        self._paint_ribbon()

    @property
    def _detail_target(self) -> _Foldable | None:
        """The foldable the selection points at, or ``None`` with none."""
        if not self._details or self._detail_index < 0:
            return None
        index = min(self._detail_index, len(self._details) - 1)
        return self._details[index]

    def show_notice(self, text: str) -> None:
        self._append(NoticeBlock(text, warn=self._token("warning", "yellow")))

    def show_review(self, text: str) -> None:
        """One review report: a dim plain line, never markup."""
        self._append(Static(Text(text, style=self._token("text-muted", "dim"))))

    def export_transcript(self, argument: str) -> None:
        """Write what the screen shows to a Markdown file and report the path.

        The full-screen app keeps the transcript out of the terminal's own
        scrollback, so copying it by selecting text is not available; this is
        the copy path. ``argument`` names the file (expanduser applied, a
        quoting pair stripped); empty picks a timestamped name in the working
        directory so a second export never overwrites the first. A write
        failure is a notice -- the transcript stays on screen.
        """
        name = argument.strip().strip("\"'") if argument else ""
        path = (
            Path(name).expanduser()
            if name
            else Path(f"coco-transcript-{time.strftime('%Y%m%d-%H%M%S')}.md")
        )
        try:
            path.write_text(self._transcript_markdown(), encoding="utf-8")
        except OSError as exc:
            self.show_notice(f"(export failed: {exc})")
            return
        self.show_notice(f"exported transcript to {path.resolve()}")

    def _transcript_markdown(self) -> str:
        """The transcript blocks as Markdown, in mount order, blocks separated
        by one blank line. The banner is the front's own placeholder, not part
        of the conversation."""
        log = self._transcript()
        width = max(_NARROW, self.size.width)
        parts = [
            _export_block(child, width)
            for child in log.children
            if isinstance(child, Static)
            and not child.has_class("banner")
            and not child.has_class("thinking-row")
        ]
        return "\n\n".join(part for part in parts if part.strip()) + "\n"

    def load_history(self, messages: Sequence[Message]) -> None:
        """Replay a session's messages onto a cleared transcript.

        The replay is the render entry points themselves, the same ones a live
        turn paints with: a user message, an assistant reply's text, a tool
        result as a completed rail block keyed to its call id. An assistant
        message's reasoning replays as a folded thinking block above its reply
        -- the same widget, fold line and ctrl+t surface the live path folds
        to. Assistant tool_calls themselves are not rendered -- only their text
        content. The placeholder belongs to an empty session, so a non-empty
        history retires it and an empty one leaves it standing; ctrl+t's target
        resets with the transcript it pointed into.
        """
        log = self._transcript()
        for child in list(log.children):
            child.remove()
        self._details = []
        self._select_detail(-1)
        # The crossing state belongs to the session it came from: the token
        # ledger and the thinking row do not survive a switch either.
        self._usage_log = []
        self._thinking_hide()
        self._ring()
        for message in messages:
            if message.reasoning:
                # A message that thinks shows its thinking, whatever role it
                # rides under -- the compaction summary is user-role and
                # carries the fold's reasoning. The block lands folded,
                # exactly as the live path folds it when the body starts.
                block = ReasoningBlock(accent=self._token("accent", "cyan"), muted=self._token("text-muted", "dim"))
                block.extend(message.reasoning)
                block.collapse()
                self._append(block)
                self._remember_detail(block)
            if message.role == "user":
                self.show_user(message.text, images=message.images)
            elif message.role == "assistant":
                # A tool round's assistant message carries only tool calls --
                # nothing to say, so it would land as a stray blank bubble.
                if message.text:
                    self.show_assistant(message.text)
            elif message.role == "tool":
                detail: dict[str, str] = {"result": message.text}
                if message.tool_call_id is not None:
                    detail["call"] = message.tool_call_id
                self.show_tool(detail)
        log.scroll_end(animate=False)

    def show_model(self, selection: str | None) -> None:
        """The drive's active ``provider/model`` selection; None clears it."""
        self._selection = selection
        self._paint_ribbon()

    def set_review(self, enabled: bool) -> None:
        """The drive's review guard state: the status row badges an enabled
        reviewer and shows nothing when review is off or absent."""
        self._review = enabled
        self._paint_ribbon()

    def turn_started(self) -> None:
        """A turn opened: the ribbon starts thinking and the clock runs.

        Blocks still standing belong to a cancelled turn whose finish never
        came, so they are finalized from what they streamed first.
        """
        self.finish_assistant("")
        self._turn_started = time.monotonic()
        self._frame = 0
        self._state = "thinking"
        self._thinking_show()
        self._paint_ribbon()

    def tool_started(self, tool: str) -> None:
        """One call began: the ribbon names it; the clock keeps running."""
        self._state = "running"
        self._tool = tool
        self._thinking_hide()
        self._paint_ribbon()

    def tool_finished(self) -> None:
        """A call settled: back to thinking until the turn ends."""
        self._state = "thinking"
        self._thinking_show()
        self._paint_ribbon()

    def turn_finished(self) -> None:
        """The turn ended: ready, and the clock stops."""
        self._turn_started = None
        self._state = "ready"
        self._thinking_hide()
        self._paint_ribbon()

    def approval_waiting(self) -> None:
        """The approval bar holds the floor."""
        self._state = "waiting"
        self._thinking_hide()
        self._paint_ribbon()

    def approval_answered(self) -> None:
        """The answer landed: the turn is thinking again."""
        self._state = "thinking"
        self._thinking_show()
        self._paint_ribbon()

    def action_toggle_detail(self) -> None:
        """ctrl+t: fold or unfold the selected result or thinking block --
        the one alt+up/alt+down last chose, newest by default.

        Unflushed reasoning paints first: a toggle must show the full text,
        not the painted prefix.
        """
        self._paint_reasoning()
        block = self._detail_target
        if block is not None:
            block.toggle()
            self._paint_ribbon()

    def action_open_detail(self) -> None:
        """ctrl+o: the selected foldable's whole text in the viewer; with none
        selected, the live reply's complete buffer -- including the head the
        tail window keeps off screen."""
        block = self._detail_target
        if block is not None:
            text = block.result
            title = f"{block.label} · {_char_count(len(text))} chars"
        else:
            live = self._live
            if live is None:
                return
            text = live.text + self._pending
            title = f"reply · {_char_count(len(text))} chars"
        self.push_screen(ViewerScreen(title, text))

    def action_open_usage(self) -> None:
        """ctrl+u: the token ledger in the viewer -- every committed call's
        input/output counts and the session's totals; with no record the key
        does nothing."""
        if not self._usage_log:
            return
        lines = [
            f"call {index}  in {_char_count(tokens_in)}  out {_char_count(tokens_out)}"
            for index, (tokens_in, tokens_out) in enumerate(self._usage_log, 1)
        ]
        total_in = sum(pair[0] for pair in self._usage_log)
        total_out = sum(pair[1] for pair in self._usage_log)
        calls = len(self._usage_log)
        lines.extend(("", f"total  in {_char_count(total_in)}  out {_char_count(total_out)}"))
        title = f"usage · {calls} call" + ("" if calls == 1 else "s")
        self.push_screen(ViewerScreen(title, "\n".join(lines)))

    def action_detail_up(self) -> None:
        """alt+up: the selection moves one foldable older; at the oldest it
        stays. The ribbon hint names whatever it lands on."""
        self._select_detail(self._detail_index - 1)

    def action_detail_down(self) -> None:
        """alt+down: one foldable newer, clamped at the newest."""
        self._select_detail(self._detail_index + 1)

    def _tick(self) -> None:
        """Advance the spinner, repainting a dirty live reply or thinking
        block first; a running turn's tick also repaints the ribbon (the
        elapsed clock moves) and the thinking row (the frame advances)."""
        self._paint_live()
        self._paint_reasoning()
        self._paint_thinking()
        if self._exit_armed is not None and time.monotonic() - self._exit_armed > _EXIT_WINDOW:
            self._exit_armed = None
            self._paint_ribbon()
        if self._turn_started is None:
            return
        self._frame = (self._frame + 1) % len(_SPINNER)
        self._paint_ribbon()
        self._paint_thinking()

    def _paint_ribbon(self) -> None:
        """Repaint the status block under the editor: the segment line per the
        layout read from ``status.yaml`` (each side's named segments, in
        order) and, only while one applies, a contextual hint line -- the fold
        hint appears when there is a result to fold, and retires with it."""
        slots = _two_column(
            self._bar_side(self._status_left), self._bar_side(self._status_right)
        )
        hint = self._fold_hint()
        content: Table | Group = slots if hint is None else Group(slots, Text(hint, style="dim"))
        self.query_one("#status", Static).update(content)

    def _bar_side(self, segments: Sequence[str]) -> Text:
        """One side of the bar: the named segments in order, two spaces apart;
        a segment with no text is skipped rather than padded."""
        line = Text()
        for name in segments:
            piece = self._segment(name)
            if not piece.plain:
                continue
            if line.plain:
                line.append("  ")
            line.append_text(piece)
        return line

    def _segment(self, name: str) -> Text:
        """One segment's text: empty when it has nothing to say, so a laid-out
        slot collapses instead of leaving a gap."""
        if name == "model":
            return Text(self._model_label())
        if name == "review":
            if not self._review:
                return Text()
            return Text("🛡 auto-review", style=self._token("success", "green"))
        if name == "ctx":
            if not self._usage_log:
                return Text()
            return Text(f"ctx {_char_count(self._usage_log[-1][0])}")
        if name == "tok":
            total = self._usage_total()
            return Text(f"tok {_char_count(total)}") if total else Text()
        if name == "state":
            return Text("" if _is_narrow(self.size.width) else self._state_text())
        return Text()

    def _fold_hint(self) -> str | None:
        """The contextual hint line: a pending ctrl+c exit outranks the fold
        hint, which appears only while a completed result or folded thinking
        text can actually be expanded or collapsed; nothing else is ever hinted
        at, and a result already shown in full is not."""
        if self._exit_armed is not None and time.monotonic() - self._exit_armed <= _EXIT_WINDOW:
            return "ctrl+c again to quit"
        block = self._detail_target
        if block is None or not block.has_detail:
            return None
        return f"ctrl+t {'collapse' if block.expanded else 'expand'} · {block.label}"

    def on_resize(self, _event: object) -> None:
        """The ribbon's right side depends on the width; repaint when it changes."""
        self._paint_ribbon()

    def _model_label(self) -> str:
        """The left half: the selected choice's label -- provider, model name
        and wire id; with no selection it says so, and a selection the catalogue
        no longer knows shows verbatim."""
        selection = self._selection
        if selection is None:
            return "no model selected"
        choice = next((found for found in self.choices if found.selection == selection), None)
        return choice.label if choice is not None else selection

    def _thinking_show(self) -> None:
        """Mount the in-place thinking row at the transcript tail: the
        ``⠋ thinking`` line with its right-aligned elapsed, refreshed by the
        tick, retired by any state change. Never part of the record."""
        if self._thinking is not None:
            return
        self._thinking = Static(classes="thinking-row")
        self._transcript().mount(self._thinking)
        self._paint_thinking()

    def _thinking_hide(self) -> None:
        """Remove the thinking row: the record keeps no spinner."""
        row, self._thinking = self._thinking, None
        if row is not None:
            row.remove()

    def _paint_thinking(self) -> None:
        """One paint of the thinking row: the frame and the elapsed, muted."""
        if self._thinking is None:
            return
        left = Text(f"{_SPINNER[self._frame]} thinking", style=self._token("text-muted", "dim"))
        right = Text("" if _is_narrow(self.size.width) else self._clock_and_tokens())
        self._thinking.update(_two_column(left, right))
        self._transcript().scroll_end(animate=False)

    def _clock_and_tokens(self) -> str:
        """The thinking row's right side: the elapsed clock and, once the
        session has token accounting, its running total."""
        clock = self._elapsed()
        total = self._usage_total()
        return f"{clock} · {_char_count(total)} tok" if total else clock

    def _usage_total(self) -> int:
        """Every committed call's tokens, input and output together."""
        return sum(inputs + outputs for inputs, outputs in self._usage_log)

    def _state_text(self) -> str:
        """The state segment's text: ready, the running and waiting lines
        with their elapsed. Thinking names nothing here -- it shows in the
        transcript's own row, so the state side stays empty while it runs."""
        if self._state == "ready":
            return "ready"
        elapsed = self._elapsed()
        if self._state == "running":
            return f"▸ running {self._tool}  {elapsed}"
        if self._state == "waiting":
            return "⚠ waiting for approval"
        return ""

    def _elapsed(self) -> str:
        """Seconds since TURN_STARTED as mm:ss; 0:00 before the first turn."""
        started = self._turn_started
        seconds = 0 if started is None else int(time.monotonic() - started)
        return f"{seconds // 60}:{seconds % 60:02d}"

    def _tool_block(
        self,
        tool: str,
        arguments: str,
        call: str | None,
        result: str | None = None,
        view: ToolView | None = None,
    ) -> ToolBlock:
        """One tool block painted with the app's state colours."""
        return ToolBlock(
            tool,
            arguments,
            call=call,
            result=result,
            view=view,
            accent=self._token("accent", "cyan"),
            ok=self._token("success", "green"),
            error=self._token("error", "red"),
            muted=self._token("text-muted", "dim"),
        )

    def _running_tool(self, call: str | None, tool: str) -> ToolBlock | None:
        """The block a result belongs to: its call id when the event carries
        one, else the last still-running block of the same tool."""
        for block in reversed(self._transcript().children):
            if not isinstance(block, ToolBlock):
                continue
            if call is not None:
                if block.call_id == call:
                    return block
            elif block.tool == tool and block.state == "running":
                return block
        return None

    #: Semantics under NO_COLOR: the glyph and weight carry the meaning that
    #: colour carries elsewhere.
    _NO_COLOR_STYLES: ClassVar[dict[str, str]] = {
        "accent": "bold",
        "success": "",
        "warning": "bold",
        "error": "bold",
        "text-muted": "dim",
    }

    def _token(self, name: str, fallback: str) -> str:
        """One theme colour as a Rich style; the fallback covers themes that
        do not define it, and NO_COLOR swaps every colour for weight.

        Textual theme values are CSS colour expressions, not Rich styles:
        ``text-muted`` resolves to ``auto 60%``, which Rich refuses. A value
        Rich parses -- a colour or a style such as ``dim`` or ``red on black``
        -- is used as-is; anything else falls back to the Rich-native style.
        """
        if os.environ.get("NO_COLOR"):
            return self._NO_COLOR_STYLES.get(name, "")
        value = self.theme_variables.get(name, fallback)
        try:
            Style.parse(value)
        except StyleSyntaxError:
            return fallback
        return value

    def _append(self, block: Static) -> None:
        """Mount one block at the tail and follow it. The prompt's placeholder
        belongs to an empty session, so the first block retires it. The
        thinking row always stays the transcript's last child."""
        log = self._transcript()
        log.mount(block)
        if self._thinking is not None:
            log.move_child(self._thinking, after=block)
        log.scroll_end(animate=False)
        self.query_one("#prompt-editor", TextArea).placeholder = ""

    def _transcript(self) -> VerticalScroll:
        return self.query_one("#log", VerticalScroll)


@dataclass(frozen=True, slots=True)
class Front:
    """What the front knows before the app starts: every selectable model, the
    configured providers, the adapter types a new provider may name, the
    remembered selection, and whether the menu takes the first surface.

    ``error`` carries a catalogue that failed to parse: the front still starts
    -- with no choices -- and reports why instead of dying at setup. ``notice``
    carries a remembered selection that no longer resolves, so it is shown at
    mount instead of racing the app loop.
    """

    choices: tuple[ModelChoice, ...]
    providers: tuple[ProviderInfo, ...]
    types: tuple[str, ...]
    selection: str | None
    open_menu: bool
    error: str | None = None
    notice: str | None = None


class ChatUI(Plugin, Gate, Console):
    """The UI plugin: a textual chat front on a tty, line mode everywhere else.

    ``Gate`` and ``Console`` are implemented against whichever front won at
    setup. On a tty that front is a ``ChatApp`` on a daemon thread, joined at
    shutdown; the ``Bridge`` is the only object either side shares. Off a tty,
    ``Gate`` refuses everything -- line mode has no prompt surface, and the
    loop turns a refusal into the call's result text -- while ``Console``
    reads stdin lines in a worker thread (a blocking read must not park the
    loop), reports through ``typer.echo``, and owns the cancel wake the
    drive's watcher awaits.

    ``front`` names the entry's contract: ``"tui"`` requires a terminal and
    refuses to start without one, ``"line"`` never starts the TUI, and
    ``"auto"`` keeps the tty probe. The ``coco agent`` and ``coco chat``
    commands inject the two fixed-front subclasses; ``ChatUI`` itself stays
    automatic for direct use and tests.
    """

    provides = ((Gate, "ui"), (Console, "ui"))

    #: ``"auto"``, ``"tui"`` or ``"line"``; see the class docstring.
    front: ClassVar[FrontMode] = "auto"

    #: Whether stdout carries only each turn's authoritative reply (the print
    #: front's ``--final-only``); :class:`LineUI`'s constructor sets it, every
    #: other front keeps it off.
    final_only: bool = False

    def __init__(self) -> None:
        self._wake = anyio.Event()
        self._bridge: Bridge | None = None
        self._app: ChatApp | None = None
        self._thread: threading.Thread | None = None
        #: Set on the app thread once mounted; front calls that arrive while
        #: the app is still starting (a resumed session's replay) queue here
        #: and flush on mount instead of being dropped by a suppressed
        #: ``call_from_thread``.
        self._ready = threading.Event()
        self._pending: list[tuple[Callable[..., None], tuple[object, ...]]] = []
        #: Whether the current model call has streamed in line mode.
        self._streamed = False
        #: The TUI's binding list; ``setup`` replaces it with ``keymap.yaml``'s
        #: overrides. Line mode never uses it.
        self._bindings: list[BindingType] = keymap.default_bindings()
        #: The bar's segment layout; ``setup`` replaces it with ``status.yaml``'s
        #: sides. Line mode never uses it.
        self._status: tuple[tuple[str, ...], tuple[str, ...]] = statusbar.DEFAULTS
        #: The ``tool_view`` relay, captured at setup once the spec is declared;
        #: None when the front never got a context that carries hooks.
        self._tool_view: Callable[..., Sequence[ToolView | None]] | None = None
        #: The setup context the panel server and the gate's ask read the
        #: panel registry through; loop-bound, touched on the trio thread only.
        self._ctx: Context | None = None
        #: The panel names a clash was already reported under.
        self._clashes: set[str] = set()

    async def setup(self, ctx: Context) -> None:
        # The specs come first, so the extension points exist before any event
        # flows -- with or without a contributor -- and the relay captured
        # here already sees every implementation registered later. The panel
        # registry is read per request instead, never captured.
        ctx.register_hookspecs(UiSpec)
        ctx.register_hookspecs(PanelSpec)
        self._ctx = ctx
        self._tool_view = getattr(ctx.hook, "tool_view", None)
        self._bindings, problems = keymap.read()
        for problem in problems:
            typer.echo(f"coco: {problem}", err=True)
        left, right, problems = statusbar.read()
        for problem in problems:
            typer.echo(f"coco: {problem}", err=True)
        self._status = (left, right)
        ctx.provide(Gate, "ui", self)
        ctx.provide(Console, "ui", self)
        front = self._front(self._types())
        if self._use_tui():
            await self._start_tui(ctx, front)
        else:
            self._line_notice(front)
        ctx.subscribe(
            self._render,
            kinds=(
                EventKind.TURN_STARTED,
                EventKind.ASSISTANT_REASONING,
                EventKind.ASSISTANT_DELTA,
                EventKind.ASSISTANT_FINISHED,
                EventKind.TOOL_STARTED,
                EventKind.TOOL_FINISHED,
                EventKind.REVIEW,
                EventKind.TURN_FINISHED,
            ),
            # Streaming multiplies the per-turn event count; the mailbox bound
            # leaves room for a burst without ever filling.
            capacity=1024,
            name="render",
        )

    def _use_tui(self) -> bool:
        """Whether this plugin starts the TUI.

        ``coco agent`` declares ``front = "tui"``: without a terminal it fails
        loud, pointing at the print entry, instead of silently degrading into
        a mode the user did not ask for. ``coco chat`` declares ``"line"`` and
        never probes the terminal. The automatic default keeps the historical
        behavior for direct use.
        """
        if self.front == "line":
            return False
        tty = sys.stdin.isatty() and sys.stdout.isatty()
        if self.front == "tui" and not tty:
            raise CocoError(NEEDS_TERMINAL)
        return tty

    @staticmethod
    def _line_notice(front: Front) -> None:
        """Line mode has no menu: name the selection command, or why the
        catalogue could not be read. The menu itself stays terminal-only."""
        if front.notice is not None:
            typer.echo(f"coco: {front.notice}", err=True)
        elif front.error is not None:
            typer.echo(f"coco: {front.error}", err=True)
        elif front.selection is None:
            typer.echo(
                "coco: no model selected; use `/model <provider>/<model>` (the menu needs a terminal)",
                err=True,
            )

    async def _start_tui(self, ctx: Context, front: Front) -> None:
        """The tty branch: build the bridge, start the app on its own thread
        and the panel server on the loop's."""
        bridge = Bridge()
        await bridge.start()
        plugin = ctx.try_select(PromptHistory)
        app = ChatApp.configured(self._bindings)(
            bridge,
            choices=front.choices,
            providers=front.providers,
            types=front.types,
            selection=front.selection,
            open_menu=front.open_menu,
            commands=self._commands(ctx),
            notice=front.notice or front.error,
            history_of=plugin.current if plugin is not None else None,
            on_history=plugin.append if plugin is not None else None,
            status=self._status,
            on_ready=self._on_app_ready,
        )
        bridge.ask_ui = self._ask_ui
        self._bridge = bridge
        self._app = app
        ctx.task(self._serve(ctx, bridge, app))
        self._thread = threading.Thread(
            target=self._run_app, args=(app, bridge), daemon=True, name="coco-tui"
        )
        self._thread.start()
        ctx.on_shutdown(self._join)

    def _ask_ui(self, question: str) -> None:
        """The gate's question, posted from the loop's thread: the approval
        panel's view for it, shown on the app thread.

        With no view -- the profile contributes no approval panel, or its
        ``open`` failed, which is reported -- the ask resolves as refused
        here and now. A missing panel must not park the gate on a bar that
        never came: the call is denied, the turn goes on, and the notice
        says why.
        """
        view = self._open_panel(APPROVAL, question)
        app = self._app
        if view is None:
            self.report(f"(no {APPROVAL!r} panel in this profile: refusing)")
            if self._bridge is not None:
                self._bridge.answer(False)
            return
        if app is not None:
            self._to_app(app.show_panel, APPROVAL, view)

    def _panel(self, name: str) -> Panel | None:
        """The panel a contributor addressed ``name``, or None.

        The registry is read fresh on every call -- the hook answers with
        what is registered now, so setup order is nobody's problem -- and the
        first panel under the name wins; a second is a clash, reported once
        per name. A contributor whose ``panels`` raises is reported and goes
        without: a broken plugin never costs the front its other panels.
        """
        ctx = self._ctx
        if ctx is None:
            return None
        caller = getattr(ctx.hook, "panels", None)
        if caller is None:
            return None
        try:
            found = [panel for batch in caller() or () for panel in batch]
            matching = [panel for panel in found if panel.name == name]
        except Exception as exc:  # panels are display only; they fail open
            self.report(f"(panels failed: {exc})")
            return None
        if not matching:
            return None
        if len(matching) > 1 and name not in self._clashes:
            self._clashes.add(name)
            self.report(f"(two panels named {name!r}: the first delivered wins)")
        return matching[0]

    def _open_panel(self, name: str, payload: str | None = None) -> PanelView | None:
        """A panel's first view, or None when the front goes without one: no
        plugin contributes a panel under the name, or the panel's ``open``
        raised -- reported, as a broken view is, so a broken panel never
        stops the front."""
        panel = self._panel(name)
        ctx = self._ctx
        if panel is None or ctx is None:
            return None
        try:
            return panel.open(ctx, payload)
        except Exception as exc:
            self.report(f"(panel {name!r} failed to open: {exc})")
            return None

    async def _serve(self, ctx: Context, bridge: Bridge, app: ChatApp) -> None:
        """The panel server, on the loop's thread: every intent the front
        queued -- an open, a submission -- is answered here, where the
        context is live and a panel's ``submit`` may await, and the outcome
        crosses back to the app as a view, a close or a notice. ``None`` from
        the bridge ends the loop: the front closed. A failure inside one
        intent closes the panel, is reported, and the server goes on -- an
        unhandled one would reach the driver's task group, so nothing here
        may raise."""
        while True:
            intent = await bridge.next_intent()
            if intent is None:
                return
            try:
                await self._handle(intent, ctx, bridge, app)
            except Exception as exc:  # a panel is display only; it must not stop the front
                self._to_app(app.close_panel)
                self.report(f"(panel {intent.name!r} failed: {exc})")

    async def _handle(self, intent: Intent, ctx: Context, bridge: Bridge, app: ChatApp) -> None:
        """One intent. An open shows the panel's first view, or says the
        profile has none. A submission hands the value to the panel with the
        bridge as its host, and the panel's answer decides what follows: a
        string closes the panel and reports, a view re-renders the panel in
        place, ``None`` closes it silently."""
        name = intent.name
        if intent.action == "open":
            view = self._open_panel(name)
            if view is None:
                self.report(f"(no panel {name!r} in this profile)")
            else:
                self._to_app(app.show_panel, name, view)
            return
        panel = self._panel(name)
        value = intent.value
        if panel is None:
            self._to_app(app.close_panel)
            self.report(f"(no panel {name!r} in this profile)")
        elif not isinstance(value, (str, Mapping)):
            self._to_app(app.close_panel)
            self.report(f"(panel {name!r}: a submission is a string or a form, not {type(value).__name__})")
        elif isinstance(result := await panel.submit(ctx, value, bridge), str):
            self._to_app(app.close_panel)
            self.report(result)
        elif isinstance(result, PanelView):
            self._to_app(app.show_panel, name, result)
        else:
            self._to_app(app.close_panel)

    @staticmethod
    def _commands(ctx: Context) -> list[tuple[str, str]]:
        """The completion catalogue: the front's bare ``/model`` entry, the
        drive's built-ins, then every plugin command whose name they do not
        already own -- built-ins win, so a plugin can never shadow them."""
        commands = [
            ("model", "switch the model, or pick one"),
            ("reload", "reload config and credentials"),
            ("new", "start a fresh session"),
            ("sessions", "list, switch or start saved sessions"),
            ("compact", "fold old turns into a summary"),
            ("quit", "leave the session"),
        ]
        caller = getattr(ctx.hook, "commands", None)
        if caller is not None:
            seen = {name for name, _ in commands}
            for batch in caller() or ():
                for command in batch:
                    if command.name not in seen:
                        seen.add(command.name)
                        commands.append((command.name, command.summary))
        return commands

    @staticmethod
    def _front(types: Sequence[str]) -> Front:
        """What the front needs before the app starts: the catalogue read from
        configuration, the adapter types a new provider may name, and the
        remembered selection when the catalogue still resolves it.

        A catalogue that does not parse empties the menu and carries its error
        instead of killing setup. A stale remembered selection is dropped and
        carried as a notice; a missing or malformed state file is simply no
        selection. No selection opens the menu as the session's first surface.
        """
        error = None
        try:
            config = load()
            found_choices = choices(config.plugin_config)
            found_providers = providers(config.plugin_config)
        except CatalogueError as exc:
            error = f"cannot read the model catalogue: {exc}"
            found_choices, found_providers = (), ()
        selection = state.read_selection()
        notice = None
        if error is not None:
            # The catalogue is unreadable: show the error and the add path,
            # and leave the remembered selection for the drive to keep.
            selection = None
        elif selection is not None and all(choice.selection != selection for choice in found_choices):
            notice = f"last model {selection!r} is not configured; run /model <provider>/<model>"
            selection = None
        return Front(
            choices=found_choices,
            providers=found_providers,
            types=tuple(types),
            selection=selection,
            open_menu=selection is None,
            error=error,
            notice=notice,
        )

    @staticmethod
    def _types() -> tuple[str, ...]:
        """The adapter names a new provider may use: every discovered plugin
        that provides ``Model``, by implementation name, sorted for display."""
        try:
            found = plugins()
        except DiscoveryError:
            return ()
        names = {
            impl
            for discovered in found.values()
            for capability, impl in discovered.cls.provides
            if capability is Model and impl != ECHO_IMPL
        }
        return tuple(sorted(names))

    def _on_app_ready(self) -> None:
        """The app thread's mount hook: open the gate and flush what queued
        while the loop was starting. Runs on the TUI thread."""
        self._ready.set()
        pending, self._pending = self._pending, []
        for method, args in pending:
            method(*args)

    @staticmethod
    def _run_app(app: ChatApp, bridge: Bridge) -> None:
        """The TUI thread body: textual's own event loop, nothing of ours.

        The Linux driver installs its signal handlers (resize, suspend) from
        wherever ``run`` executes, but ``signal.signal`` only works on the
        main thread -- and the trio session owns it. The shim forwards those
        installs onto the trio loop, so the unmodified driver keeps full
        resize and ctrl+z behaviour; every other caller of ``signal.signal``
        is unaffected (a main-thread call passes straight through).
        """
        real = signal.signal

        def threaded(sig: signal.Signals, handler: Any) -> Any:
            if threading.current_thread() is threading.main_thread():
                return real(sig, handler)
            bridge.run_on_loop(partial(real, sig, handler))
            return None

        signal.signal = threaded
        try:
            app.run()
        finally:
            signal.signal = real

    def _join(self) -> None:
        """End the front: close the bridge, ask the app to leave, wait briefly.

        The quit action already closed the bridge and left; this is the path
        for every other way the session can end.
        """
        if self._bridge is not None:
            self._bridge.close()
        if self._app is not None:
            with contextlib.suppress(RuntimeError):  # already running down, or gone
                self._app.call_from_thread(self._app.exit)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(2.0)
            if thread.is_alive():
                print("coco: the TUI thread did not stop within 2s")

    def _to_app(self, method: Callable[..., None], *args: object) -> None:
        """Run one app method on the TUI thread.

        Calls that arrive before the app mounts (a resumed session's replay,
        a startup notice) queue and flush on mount; calls that arrive after
        the app is leaving are dropped.
        """
        app, bridge = self._app, self._bridge
        if app is None or (bridge is not None and bridge.closed()):
            return
        if not self._ready.is_set():
            self._pending.append((method, args))
            return
        with contextlib.suppress(RuntimeError):  # the app is leaving; drop it
            app.call_from_thread(method, *args)

    async def _render(self, event: Event) -> None:
        """Deliver the turn's flow to whichever front is attached: streamed
        reasoning and body fragments, each model call's finish and its token
        accounting, tool starts and results, and the turn boundaries. The reply arrives as deltas and
        is pinned by ``ASSISTANT_FINISHED``; ``TURN_FINISHED`` only stops the
        ribbon. The TUI takes the ribbon's state per event (thinking, running,
        ready) and shows reasoning as a dim thinking block; line mode streams
        only the body deltas to stdout and closes the line once per call.
        With ``final_only`` line mode holds stdout to one block per turn --
        exactly ``TURN_FINISHED``'s reply -- and reasoning, deltas and the
        per-call finish are suppressed; diagnostics keep to stderr."""
        detail = event.detail or {}
        tool_line = event.kind in (EventKind.TOOL_STARTED, EventKind.TOOL_FINISHED)
        if self._app is not None:
            if event.kind is EventKind.TURN_STARTED:
                self._to_app(self._app.turn_started)
            elif event.kind is EventKind.ASSISTANT_REASONING:
                self._to_app(self._app.show_reasoning, detail["text"])
            elif event.kind is EventKind.ASSISTANT_DELTA:
                self._to_app(self._app.show_delta, detail["text"])
            elif event.kind is EventKind.ASSISTANT_FINISHED:
                self._to_app(self._app.finish_assistant, detail["reply"])
                self._to_app(self._app.show_usage, detail)
            elif event.kind is EventKind.REVIEW:
                self._to_app(self._app.show_review, detail["text"])
            elif tool_line:
                self._to_app(self._app.show_tool, detail, self._tool_view_of(detail))
                if event.kind is EventKind.TOOL_STARTED:
                    self._to_app(self._app.tool_started, detail["tool"])
                else:
                    self._to_app(self._app.tool_finished)
            else:
                self._to_app(self._app.turn_finished)
            return
        if event.kind is EventKind.TURN_STARTED:
            self._streamed = False
        elif event.kind is EventKind.ASSISTANT_DELTA:
            if not self.final_only:
                typer.echo(detail["text"], nl=False)
                self._streamed = True
        elif event.kind is EventKind.ASSISTANT_FINISHED:
            if not self.final_only:
                if self._streamed:
                    typer.echo()
                elif detail["reply"]:
                    typer.echo(detail["reply"])
                self._streamed = False
        elif tool_line:
            if event.kind is EventKind.TOOL_STARTED:
                typer.echo(f"● {detail['tool']} {detail['args']}", err=True)
            else:
                typer.echo(f"  └ {detail['result']}", err=True)
        elif event.kind is EventKind.REVIEW:
            typer.echo(detail["text"], err=True)
        elif event.kind is EventKind.TURN_FINISHED and self.final_only and detail.get("reply"):
            # ``--final-only``: stdout carries exactly this -- the turn's
            # authoritative reply -- and nothing streamed before it; an empty
            # reply (a failed or cancelled turn) prints nothing.
            typer.echo(detail["reply"])
        # The default keeps ``TURN_FINISHED`` silent -- the reply already
        # streamed or landed -- and reasoning has no line-mode branch:
        # thinking stays off stdout in either mode.

    def _tool_view_of(self, detail: Mapping[str, str]) -> ToolView | None:
        """The view the contributors give this tool event, or None for the
        generic rail.

        The relay is first non-``None`` wins over what pluggy delivers. It
        runs here, on the loop's thread, and the frozen view crosses to the
        app thread beside the event. A contributor that raises is reported
        once and the call renders generic: the display layer fails open, so a
        broken view never costs the rail its line. A duration that does not
        parse is simply absent.
        """
        caller = self._tool_view
        if caller is None:
            return None
        tool = detail.get("tool", "")
        try:
            duration = float(detail["duration"])
        except (KeyError, ValueError):
            duration = None
        try:
            relay = caller(
                tool=tool,
                arguments=_view_arguments(detail.get("args", "")),
                result=detail.get("result"),
                duration=duration,
            )
        except Exception as exc:  # a view is display only; it must not stop the front
            self.report(f"(tool view for {tool} failed: {exc})")
            return None
        for view in relay:
            if view is not None:
                return view
        return None

    async def receive(self) -> str | None:
        """The next line, or ``None`` at EOF / a closed front.

        Line mode's read blocks, so it runs in a worker thread: the loop stays
        free for the bus dispatcher and the turn while the user thinks.
        """
        if self._bridge is not None:
            return await self._bridge.receive()
        line = await anyio.to_thread.run_sync(sys.stdin.readline)
        return line or None

    def request_cancel(self) -> None:
        """Flag the cancel and wake the watcher; harmless when no turn runs."""
        if self._bridge is not None:
            self._bridge.cancel()
        else:
            self._wake.set()

    async def wait_cancel(self) -> None:
        """Block until :meth:`request_cancel` fires, then re-arm so the next
        turn gets a fresh wake. In line mode Ctrl-C never travels this channel:
        it arrives as the process's SIGINT inside the nursery, and the cli
        unwraps it there.
        """
        if self._bridge is not None:
            await self._bridge.wait_cancel()
            return
        await self._wake.wait()
        self._wake = anyio.Event()

    def report(self, text: str) -> None:
        """One out-of-band line; rendering is the frontend's, not the drive's."""
        if self._app is not None:
            self._to_app(self._app.show_notice, text)
        else:
            # Line mode keeps stdout for the reply: out-of-band reports ride
            # stderr so `coco chat > out` stays pipe-clean.
            typer.echo(text, err=True)

    def set_model(self, selection: str | None) -> None:
        """The drive's active ``provider/model`` selection; None clears it."""
        if self._app is not None:
            self._to_app(self._app.show_model, selection)
        elif selection is None:
            typer.echo("(no model selected)", err=True)
        else:
            typer.echo(f"model -> {selection}", err=True)

    def set_review(self, enabled: bool) -> None:
        """The drive's review guard state: the tty front badges it in the
        status row. Line mode has no status row and does nothing."""
        if self._app is not None:
            self._to_app(self._app.set_review, enabled)

    def refresh_models(self) -> None:
        """The drive's configuration changed: re-read the catalogue on the app
        thread. Line mode has no menu and does nothing."""
        if self._app is not None:
            self._to_app(self._app.refresh_catalogue)

    def load_history(self, messages: Sequence[Message]) -> None:
        """Replay a loaded session onto the front; line mode has no transcript
        to clear, so it does nothing there."""
        if self._app is not None:
            self._to_app(self._app.load_history, list(messages))

    def open_panel(self, name: str) -> bool:
        """Open a contributed panel by name -- the drive's entry, called on
        the loop's thread: a bare ``/sessions`` asks for the sessions panel.

        The panel's first view resolves here, where the context is live and
        the store the panel lists is touched on its own thread, and crosses
        straight to the app: no bridge hop, the hop the app's own requests
        take through the panel server. No panel under the name is a notice
        and nothing mounted. The answer is whether this front has a panel
        surface at all: line mode has none, and the drive falls back to its
        numbered list.
        """
        app = self._app
        if app is None:
            return False
        view = self._open_panel(name)
        if view is None:
            self.report(f"(no panel {name!r} in this profile)")
        else:
            self._to_app(app.show_panel, name, view)
        return True

    async def ask(self, tool: str, preview: str) -> bool:
        """One approval. The tty front asks its approval panel; line mode has
        no prompt surface, so nothing can be approved interactively -- the
        loop turns the refusal into the call's result text."""
        if self._bridge is not None:
            return await self._bridge.ask(preview)
        return False


class AgentUI(ChatUI):
    """The ``coco agent`` front: the TUI, and only the TUI."""

    front: ClassVar[FrontMode] = "tui"


class LineUI(ChatUI):
    """The ``coco chat`` front: stdin lines and plain output, never the TUI.

    With ``final_only`` stdout carries only the authoritative per-turn reply,
    written exactly once at each ``TURN_FINISHED``; reasoning and deltas are
    suppressed and status, tool and review lines keep to stderr -- the mode a
    machine driver reads.
    """

    front: ClassVar[FrontMode] = "line"

    def __init__(self, *, final_only: bool = False) -> None:
        super().__init__()
        self.final_only = final_only
