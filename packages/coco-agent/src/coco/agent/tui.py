"""The UI plugin: a textual chat front on a tty, line mode everywhere else.

``Gate`` and ``Console`` are the whole front contract (``coco.agent.capabilities``
documents both), so the drive never learns which frontend it got. On a tty the
front is a textual app on its own thread; a ``Bridge`` carries lines, cancels
and approvals across the thread boundary. Off a tty this file is the line-mode
implementation: stdin lines, typer.echo rendering, no prompts.
"""

import contextlib
import signal
import sys
import threading
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, ClassVar

import anyio
import typer
from coco.agent.bridge import Bridge
from coco.agent.capabilities import Console, Gate
from coco.api.context import Context
from coco.api.models import Event, EventKind
from coco.api.plugin import Plugin
from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Input, RichLog, Static


class ApprovalScreen(ModalScreen[bool]):
    """The y/n modal over the transcript; dismissing hands the answer over."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "approve", "approve"),
        Binding("n", "refuse", "refuse"),
        Binding("escape", "refuse", "refuse"),
    ]

    def __init__(self, question: str) -> None:
        super().__init__()
        self._question = question

    def compose(self) -> ComposeResult:
        with Container(id="approval") as box:
            box.border_title = "approve?"
            yield Static(self._question)
            yield Static("y approve  ·  n refuse", id="approval-hint")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_refuse(self) -> None:
        self.dismiss(False)


class ChatApp(App[None]):
    """The chat front: transcript, status bar, prompt, approval modal.

    Runs on its own thread under textual's event loop. The trio side never
    touches widgets directly -- every entry point below is either called by
    the app's own loop (key handlers) or crossed onto it via
    ``call_from_thread``. Rendering is deliberately markup-free: model output
    is data, not markup to interpret.
    """

    #: One dim banner the app writes for itself on mount; the keys are the
    #: app's, not the model's or the profile's.
    WELCOME = "coco chat · /model /tools /quit · ctrl+c cancel · ctrl+d quit · ctrl+p/ctrl+n history"

    CSS = """
    RichLog { height: 1fr; }
    Static#status { height: 1; background: $panel; color: $text-muted; padding: 0 1; }
    Input { border: round $panel; }
    Input:focus { border: round $primary; }
    #approval { border: round $primary; background: $panel; padding: 1 2; width: auto; max-width: 80; }
    """

    # Priority: the input owns ctrl+c/ctrl+d for copy/delete otherwise. The
    # history keys are the readline pair -- arrows stay with cursor movement
    # inside the input; walking submitted lines rides ctrl+p/ctrl+n instead.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "cancel_turn", "cancel", priority=True),
        Binding("ctrl+d", "quit", "quit", priority=True),
        Binding("ctrl+p", "history_prev", "prev", priority=True),
        Binding("ctrl+n", "history_next", "next", priority=True),
    ]

    def __init__(self, bridge: Bridge) -> None:
        super().__init__()
        self._bridge = bridge
        self._history: list[str] = []
        self._cursor = 0  # index into the ring; len() is the bottom (newest+1)
        self._draft = ""

    def compose(self) -> ComposeResult:
        yield Header()
        yield RichLog(markup=False, highlight=False, id="log")
        yield Static("ready", id="status")
        yield Input(placeholder="message  (/model, /tools, /quit)")
        yield Footer(show_command_palette=False)  # ctrl+p is history, not the palette

    def on_mount(self) -> None:
        self._transcript().write(Text(self.WELCOME, style="dim"))
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """The raw line crosses the bridge; the drive owns what it means."""
        line = event.value
        self._bridge.send(line)
        self._remember(line)
        # The prompt clears on submit, so the transcript would lose the
        # question; echoing it here is the front's own rendering. Slash
        # commands stay out -- the drive answers them with notices.
        if line and not line.startswith("/"):
            self.show_user(line)
        event.input.value = ""

    def _remember(self, line: str) -> None:
        """Ring the submitted lines: adjacent dupes collapse, the cursor resets."""
        if line and (not self._history or line != self._history[-1]):
            self._history.append(line)
        self._cursor = len(self._history)
        self._draft = ""

    def action_history_prev(self) -> None:
        """Step back through submitted lines; the bottom entry is saved as draft."""
        if self.focused is not self.query_one(Input):
            return
        if self._cursor == len(self._history):
            self._draft = self.query_one(Input).value
        if self._cursor > 0:
            self._cursor -= 1
            self.query_one(Input).value = self._history[self._cursor]

    def action_history_next(self) -> None:
        """Step forward; past the newest entry the saved draft comes back."""
        if self.focused is not self.query_one(Input):
            return
        if self._cursor < len(self._history):
            self._cursor += 1
            self.query_one(Input).value = (
                self._history[self._cursor] if self._cursor < len(self._history) else self._draft
            )

    def action_cancel_turn(self) -> None:
        self._bridge.cancel()

    async def action_quit(self) -> None:
        """ctrl+d: the polite exit -- close the bridge, then leave."""
        self._bridge.close()
        self.exit()

    def ask_approval(self, question: str) -> None:
        """Show the approval modal; its dismissal answers through the bridge."""
        self.show_status("waiting for approval…")
        self.push_screen(ApprovalScreen(question), callback=self._answer)

    def _answer(self, ok: bool | None) -> None:
        self.show_status("thinking…")
        self._bridge.answer(bool(ok))

    def show_user(self, text: str) -> None:
        self._transcript().write(Text())
        self._transcript().write(Text("you", style="bold cyan") + Text("  ") + Text(text))

    def show_assistant(self, text: str) -> None:
        self._transcript().write(Markdown(text))
        self._transcript().write(Text())

    def show_tool(self, detail: Mapping[str, str]) -> None:
        """One tool line: a start (name and arguments) or a result, by key."""
        if "result" in detail:
            self._transcript().write(Text(f"│ {detail['result']}", style="dim"))
        else:
            self._transcript().write(
                Text("● ", style="bold")
                + Text(detail["tool"], style="bold")
                + Text(f" {detail['args']}", style="dim")
            )

    def show_notice(self, text: str) -> None:
        self._transcript().write(Text(text, style="yellow italic"))

    def show_status(self, text: str) -> None:
        """One line of turn state; the trio side drives it from the render flow."""
        self.query_one("#status", Static).update(text)

    def _transcript(self) -> RichLog:
        return self.query_one(RichLog)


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
    """

    provides = ((Gate, "ui"), (Console, "ui"))

    def __init__(self) -> None:
        self._wake = anyio.Event()
        self._bridge: Bridge | None = None
        self._app: ChatApp | None = None
        self._thread: threading.Thread | None = None

    async def setup(self, ctx: Context) -> None:
        ctx.provide(Gate, "ui", self)
        ctx.provide(Console, "ui", self)
        if sys.stdin.isatty() and sys.stdout.isatty():
            await self._start_tui(ctx)
        ctx.subscribe(
            self._render,
            kinds=(
                EventKind.TURN_STARTED,
                EventKind.TOOL_STARTED,
                EventKind.TOOL_FINISHED,
                EventKind.TURN_FINISHED,
            ),
            name="render",
        )

    async def _start_tui(self, ctx: Context) -> None:
        """The tty branch: build the bridge, start the app on its own thread."""
        bridge = Bridge()
        await bridge.start()
        app = ChatApp(bridge)
        bridge.ask_ui = lambda question: app.call_from_thread(app.ask_approval, question)
        self._bridge = bridge
        self._app = app
        self._thread = threading.Thread(
            target=self._run_app, args=(app, bridge), daemon=True, name="coco-tui"
        )
        self._thread.start()
        ctx.on_shutdown(self._join)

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

        The polite exit already ran when the user pressed ctrl+d; this is the
        path for every other way the session can end.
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
        """Run one app method on the TUI thread; late renders are dropped."""
        app, bridge = self._app, self._bridge
        if app is None or (bridge is not None and bridge.closed()):
            return
        with contextlib.suppress(RuntimeError):  # the app is leaving; drop it
            app.call_from_thread(method, *args)

    async def _render(self, event: Event) -> None:
        """Deliver the turn's flow to whichever front is attached: each tool's
        start and result, then the reply -- the drive's old reply echo lives
        here now. The TUI also gets one status line per event (thinking /
        running / ready); line mode keeps its plain echo, no status."""
        detail = event.detail or {}
        tool_line = event.kind in (EventKind.TOOL_STARTED, EventKind.TOOL_FINISHED)
        if self._app is not None:
            if event.kind is EventKind.TURN_STARTED:
                self._to_app(self._app.show_status, "thinking…")
            elif tool_line:
                self._to_app(self._app.show_tool, detail)
                if event.kind is EventKind.TOOL_STARTED:
                    self._to_app(self._app.show_status, f"running {detail['tool']}…")
                else:
                    self._to_app(self._app.show_status, "thinking…")
            else:
                self._to_app(self._app.show_assistant, detail["reply"])
                self._to_app(self._app.show_status, "ready")
            return
        if tool_line:
            if event.kind is EventKind.TOOL_STARTED:
                typer.echo(f"● {detail['tool']} {detail['args']}")
            else:
                typer.echo(f"  └ {detail['result']}")
        elif event.kind is EventKind.TURN_FINISHED:
            typer.echo(detail["reply"])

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
            typer.echo(text)

    async def ask(self, tool: str, preview: str) -> bool:
        """One approval. The tty front asks its modal; line mode has no prompt
        surface, so nothing can be approved interactively -- the loop turns
        the refusal into the call's result text."""
        if self._bridge is not None:
            return await self._bridge.ask(preview)
        return False
