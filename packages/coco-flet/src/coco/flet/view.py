"""Per-runtime view state and the thread-safe ``RuntimeView`` implementation.

A :class:`FletRuntimeView` is created by the front controller for one runtime.
The runtime host calls its semantic methods from the runtime's own thread; every
call is marshalled through a :class:`Dispatcher` onto the Flet UI loop, where
:class:`RuntimeViewState` owns the transcript blocks, composer draft, changes,
usage and panel state for that runtime.  Keeping one state object per runtime
means switching sessions never rebuilds the drive.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coco.agent.present import FileChange, char_count, file_change
from coco.api.front import FrontSnapshot, RuntimeRef
from coco.api.models import Message
from coco.api.tasks import TaskInfo
from coco.api.ui import PanelView
from coco.flet import icons
from coco.flet.blocks import (
    AgentBlock,
    NoticeBlock,
    ReasoningBlock,
    ThinkingRow,
    ToolBlock,
    UserBlock,
    change_notice_block,
)
from coco.flet.inspector import ChangeCard

logger = logging.getLogger("coco.flet")


class TrioLoopAdapter:
    """Make a Trio token look like an asyncio loop's thread-safe scheduler.

    Flet runs on asyncio; tests and embedders on anyio/trio still want the
    same dispatcher handoff without a second event loop.
    """

    def __init__(self, token: Any) -> None:
        self._token = token

    def call_soon_threadsafe(self, callback: Callable[..., Any], *args: Any) -> None:
        self._token.run_sync_soon(callback, *args)

    def is_closed(self) -> bool:
        return False


class Dispatcher:
    """Thread-safe handoff onto one UI event loop.

    Calls arriving before the loop is bound queue here and flush on
    :meth:`bind`; calls after :meth:`close` are dropped.  Tests can bind a
    small duck-typed loop exposing ``call_soon_threadsafe`` or inspect the
    queue before flushing.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Any = None
        self._queue: deque[Callable[[], None]] = deque()
        self._closed = False

    @property
    def bound(self) -> bool:
        with self._lock:
            return self._loop is not None

    def bind(self, loop: Any) -> None:
        with self._lock:
            if self._loop is loop:
                return
            self._loop = loop
            pending = list(self._queue)
            self._queue.clear()
        for callback in pending:
            self._post(loop, callback)

    def _post(self, loop: Any, callback: Callable[[], None]) -> None:
        with contextlib.suppress(RuntimeError, AttributeError):
            loop.call_soon_threadsafe(self._run, callback)

    def schedule(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._closed:
                return
            loop = self._loop
            if loop is None:
                self._queue.append(callback)
                return
        self._post(loop, callback)

    def _run(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._closed:
                return
        try:
            callback()
        except Exception:
            # The display layer fails open; a broken view never stops the drive.
            logger.exception("front delivery failed")

    def drain(self) -> int:
        """Run queued callbacks now; returns how many ran (test/helper seam)."""
        with self._lock:
            pending = list(self._queue)
            self._queue.clear()
        for callback in pending:
            self._run(callback)
        return len(pending)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._queue.clear()


@dataclass
class ApprovalNotice:
    """One pending or submitted approval shown in the inbox and workbench."""

    id: str
    runtime: str
    view: PanelView
    tool: str = ""
    session: str | None = None
    created_at: float = field(default_factory=time.time)
    submitted: str | None = None

    @property
    def preview(self) -> str:
        return self.view.question

    @property
    def pending(self) -> bool:
        return self.submitted is None


def _approval_tool(question: str) -> str:
    """The leading tool name in an approval preview, when it names one."""
    head = question.strip().split(None, 1)
    if not head:
        return "tool"
    return head[0].strip(":")[:64]


class RuntimeViewState:
    """All display state owned by one runtime's front view."""

    def __init__(
        self,
        ref: RuntimeRef,
        *,
        width: int = 880,
        code_theme: str = "auto",
        on_focus_change: Callable[[int], None] | None = None,
        on_show_more: Callable[[], None] | None = None,
    ) -> None:
        self.ref = ref
        self.width = width
        self.code_theme = code_theme
        self.on_focus_change = on_focus_change
        self.on_show_more = on_show_more

        self.labels: dict[str, str] = {}
        self.selection: str | None = None
        self.context_window: int | None = None
        self.review = False
        self.commands: list[tuple[str, str]] = []
        self.status_left: tuple[str, ...] = ("model", "review")
        self.status_right: tuple[str, ...] = ("ctx", "tok", "state")
        self.tasks: dict[str, TaskInfo] = {}
        self.session: str | None = ref.session
        self.title = ""
        self.error: str | None = None
        self.connected = False
        self.pending_open_panel: str | None = None
        self.closed = False

        self.blocks: list[Any] = []
        self.details: list[Any] = []
        self.detail_index = -1
        self.live: AgentBlock | None = None
        self.pending_live = ""
        self.reasoning: ReasoningBlock | None = None
        self.pending_reasoning = ""
        self.thinking: ThinkingRow | None = None
        self.usage_log: list[tuple[int, int]] = []
        self.changes: list[ChangeCard] = []
        self.selected_change = 0
        self.state = "ready"
        self.tool = ""
        self.turn_started: float | None = None
        self.turn_active = False
        self.frame = 0

        self.draft = ""
        self.history: list[str] = []
        self.history_cursor = 0
        self.history_draft = ""
        self.attached_preview = ""

        self.bar: tuple[str, PanelView] | None = None
        self.panel: tuple[str, PanelView] | None = None
        self.approval: ApprovalNotice | None = None
        self.pending_questions: list[str] = []

    # -- snapshot / status helpers -----------------------------------------

    def model_label(self) -> str:
        if self.selection is None:
            return "no model selected"
        return self.labels.get(self.selection, self.selection)

    def elapsed(self) -> str:
        started = self.turn_started
        seconds = 0 if started is None else int(time.monotonic() - started)
        return f"{seconds // 60}:{seconds % 60:02d}"

    def usage_total(self) -> int:
        return sum(i + o for i, o in self.usage_log)

    def elapsed_seconds(self) -> float:
        started = self.turn_started
        return 0.0 if started is None else max(0.0, time.monotonic() - started)

    def apply_snapshot(self, snapshot: FrontSnapshot | None) -> None:
        if snapshot is None:
            return
        if snapshot.ref is not None:
            self.ref = snapshot.ref
            if snapshot.ref.session:
                self.session = snapshot.ref.session
        self.labels = dict(snapshot.labels)
        if snapshot.selection is not None or not self.connected:
            self.selection = snapshot.selection
        window = snapshot.context_window
        self.context_window = (
            window
            if isinstance(window, int) and not isinstance(window, bool) and window > 0
            else None
        )
        self.commands = list(snapshot.commands)
        self.status_left = tuple(snapshot.status_left)
        self.status_right = tuple(snapshot.status_right)
        self.tasks = {task.id: task for task in snapshot.tasks}
        self.connected = True
        if snapshot.error:
            self.error = snapshot.error
            self.blocks.append(NoticeBlock(snapshot.error, width=self.width))
        if snapshot.notice:
            self.blocks.append(NoticeBlock(snapshot.notice, width=self.width))
        if snapshot.open_panel is not None:
            self.pending_open_panel = snapshot.open_panel

    # -- transcript ---------------------------------------------------------

    def append(self, block: Any) -> None:
        self.blocks.append(block)

    def remember_detail(self, block: Any) -> None:
        if not getattr(block, "has_detail", False) and not getattr(block, "expanded", False):
            return
        if block not in self.details:
            self.details.append(block)
        self.detail_index = len(self.details) - 1

    @property
    def detail_target(self) -> Any:
        if not self.details or self.detail_index < 0:
            return None
        return self.details[min(self.detail_index, len(self.details) - 1)]

    def select_detail(self, index: int) -> None:
        if not self.details:
            self.detail_index = -1
            return
        index = max(0, min(index, len(self.details) - 1))
        previous = self.detail_target
        self.detail_index = index
        current = self.detail_target
        for block in (previous, current):
            if block is not None:
                block.selected = block is current
                if hasattr(block, "repaint"):
                    block.repaint()

    def add_user(self, text: str, images: Sequence[Any] = ()) -> None:
        if text:
            first = next((line.strip() for line in text.splitlines() if line.strip()), "")
            if first and not self.title:
                self.title = first[:48]
        self.append(UserBlock(text, images=images, width=self.width))

    def add_notice(self, text: str) -> None:
        self.blocks.append(NoticeBlock(text, width=self.width))

    def add_review(self, text: str) -> None:
        self.blocks.append(NoticeBlock(text, glyph=icons.symbol("notice"), tone="muted", width=self.width))

    def show_reasoning(self, text: str) -> None:
        self.pending_reasoning += text
        if self.reasoning is None:
            block = ReasoningBlock(on_toggle=self.remember_detail, width=self.width)
            self.reasoning = block
            self.append(block)
            self.remember_detail(block)

    def collapse_reasoning(self) -> None:
        block, self.reasoning = self.reasoning, None
        if block is None:
            return
        if self.pending_reasoning:
            block.extend(self.pending_reasoning)
            self.pending_reasoning = ""
        block.collapse()
        self.remember_detail(block)
        if self.state == "thinking":
            self.thinking_hide()

    def show_delta(self, text: str) -> None:
        self.collapse_reasoning()
        if self.live is None:
            block = AgentBlock(code_theme=self.code_theme, width=self.width)
            self.live = block
            self.append(block)
        if text:
            self.thinking_hide()
        self.pending_live += text

    def finish_assistant(self, reply: str) -> None:
        self.collapse_reasoning()
        block, self.live = self.live, None
        accumulated = (block.text if block is not None else "") + self.pending_live
        self.pending_live = ""
        if block is not None:
            block.finalize(reply or accumulated)
        elif reply:
            done = AgentBlock(code_theme=self.code_theme, width=self.width)
            done.finalize(reply)
            self.append(done)

    def show_assistant(self, text: str) -> None:
        block = AgentBlock(code_theme=self.code_theme, width=self.width)
        block.finalize(text)
        self.append(block)

    def show_usage(self, detail: Mapping[str, object]) -> None:
        try:
            pair = (int(str(detail["input_tokens"])), int(str(detail["output_tokens"])))
        except (KeyError, ValueError):
            return
        self.usage_log.append(pair)

    def show_tool(self, detail: Mapping[str, str], view: Any = None) -> None:
        tool = detail.get("tool", "")
        call = detail.get("call")
        if "result" not in detail:
            block = ToolBlock(
                tool,
                detail.get("args", ""),
                call=call,
                view=view,
                code_theme=self.code_theme,
                width=self.width,
                on_toggle=self.remember_detail,
            )
            self.append(block)
            return
        block = self._running_tool(call, tool)
        if block is None:
            block = ToolBlock(
                tool,
                detail.get("args", ""),
                call=call,
                result=detail["result"],
                view=view,
                code_theme=self.code_theme,
                width=self.width,
                on_toggle=self.remember_detail,
            )
            self.append(block)
            self.remember_detail(block)
            self.record_change(detail)
            return
        block.update_finished(detail["result"], view)
        self.remember_detail(block)
        self.record_change(detail)

    def _running_tool(self, call: str | None, tool: str) -> ToolBlock | None:
        for block in reversed(self.blocks):
            if not isinstance(block, ToolBlock):
                continue
            if call is not None:
                if block.call_id == call:
                    return block
            elif block.tool == tool and block.state == "running":
                return block
        return None

    def record_change(self, detail: Mapping[str, str]) -> None:
        change = file_change(detail)
        if change is None:
            return
        index = len(self.changes)
        self.changes.append(ChangeCard(change))
        focus = self.on_focus_change
        block = change_notice_block(
            change,
            on_click=(lambda: focus(index)) if focus is not None else (lambda: None),
            width=self.width,
        )
        self.append(block)
        if not self.selected_change:
            self.selected_change = index

    def thinking_show(self) -> None:
        if self.thinking is None:
            self.thinking = ThinkingRow(width=self.width)
            self.blocks.append(self.thinking)
        self.paint_thinking()

    def thinking_hide(self) -> None:
        row, self.thinking = self.thinking, None
        if row is not None and row in self.blocks:
            self.blocks.remove(row)

    def paint_thinking(self) -> None:
        if self.thinking is not None:
            self.thinking.update(self.elapsed(), self.usage_total())

    def flush(self) -> bool:
        """Apply buffered streaming chunks; returns whether anything moved."""
        moved = False
        if self.reasoning is not None and self.pending_reasoning:
            self.reasoning.extend(self.pending_reasoning)
            self.pending_reasoning = ""
            self.reasoning._body.value = self.reasoning.result
            self.reasoning._summary.value = f"{icons.symbol('hidden')} {char_count(len(self.reasoning.result))} chars"
            moved = True
        if self.live is not None and self.pending_live:
            self.live.extend(self.pending_live)
            self.pending_live = ""
            self.live.repaint()
            moved = True
        if self.turn_started is not None:
            self.frame += 1
            if self.thinking is not None:
                self.paint_thinking()
                moved = True
        return moved

    def load_history(self, messages: Sequence[Message]) -> None:
        self.blocks = []
        self.details = []
        self.detail_index = -1
        self.usage_log = []
        self.changes = []
        self.selected_change = 0
        self.live = None
        self.pending_live = ""
        self.reasoning = None
        self.pending_reasoning = ""
        self.thinking = None
        self.title = ""
        for message in messages:
            if message.reasoning:
                block = ReasoningBlock(on_toggle=self.remember_detail, width=self.width)
                block.extend(message.reasoning)
                block.collapse()
                self.append(block)
                self.remember_detail(block)
            if message.role == "user":
                self.add_user(message.text, images=message.images)
            elif message.role == "assistant":
                if message.text:
                    self.show_assistant(message.text)
            elif message.role == "tool":
                detail: dict[str, str] = {"result": message.text}
                if message.tool_call_id is not None:
                    detail["call"] = message.tool_call_id
                self.show_tool(detail)

    def transcript_markdown(self) -> str:
        parts: list[str] = []
        for block in self.blocks:
            if isinstance(block, UserBlock):
                line = f"{icons.symbol('user')} {block.text}"
                for image in block.images:
                    line += f"\n  {icons.symbol('reasoning')} {image.name or 'image'}"
                parts.append(line)
            elif isinstance(block, AgentBlock):
                if block.text:
                    parts.append(block.text)
            elif isinstance(block, ReasoningBlock):
                parts.append(block.result)
            elif isinstance(block, ToolBlock):
                parts.append(block.export_text())
            elif isinstance(block, NoticeBlock):
                parts.append(block.text)
        return "\n\n".join(part for part in parts if part.strip()) + "\n"

    def export_transcript(self, argument: str) -> tuple[Path | None, str]:
        name = argument.strip().strip("\"'") if argument else ""
        path = (
            Path(name).expanduser()
            if name
            else Path(f"coco-transcript-{time.strftime('%Y%m%d-%H%M%S')}.md")
        )
        try:
            path.write_text(self.transcript_markdown(), encoding="utf-8")
        except OSError as exc:
            return None, f"(export failed: {exc})"
        return path, f"exported transcript to {path.resolve()}"


class FletRuntimeView:
    """``RuntimeView`` that marshals every runtime call onto the Flet thread."""

    def __init__(
        self,
        ref: RuntimeRef,
        port: Any,
        controller: Any,
        *,
        dispatcher: Dispatcher | None = None,
    ) -> None:
        self.ref = ref
        self.port = port
        self.controller = controller
        self.dispatcher = dispatcher or controller.dispatcher
        self.state = RuntimeViewState(
            ref,
            width=controller.transcript_width(),
            code_theme=controller.config.code_theme,
            on_focus_change=lambda index: controller.focus_change(ref.runtime, index),
        )
        self._closed_posted = False
        # Runtime threads enqueue calls here; a single scheduled UI callback
        # drains the outbox in order and merges adjacent streaming chunks so a
        # burst of tokens costs one UI-loop turn instead of one per token.
        self._outbox_lock = threading.Lock()
        self._outbox: deque[tuple[Callable[..., None], tuple[Any, ...]]] = deque()
        self._outbox_scheduled = False

    # -- thread handoff -----------------------------------------------------

    def _post(self, fn: Callable[..., None], *args: Any) -> None:
        schedule = False
        with self._outbox_lock:
            if (
                self._outbox
                and self._outbox[-1][0] == fn
                and fn in (self._show_delta, self._show_reasoning)
                and len(args) == 1
                and isinstance(args[0], str)
            ):
                tail_fn, tail_args = self._outbox.pop()
                self._outbox.append((tail_fn, (tail_args[0] + args[0],)))
            else:
                self._outbox.append((fn, args))
            if not self._outbox_scheduled:
                self._outbox_scheduled = True
                schedule = True
        if schedule:
            self.dispatcher.schedule(self._drain_outbox)

    def _drain_outbox(self) -> None:
        while True:
            with self._outbox_lock:
                if not self._outbox:
                    self._outbox_scheduled = False
                    return
                fn, args = self._outbox.popleft()
            try:
                self._deliver(fn, args)
            except Exception:
                # The display layer fails open; keep draining the queue.
                logger.exception("front delivery failed")

    def _deliver(self, fn: Callable[..., None], args: tuple[Any, ...]) -> None:
        before = (
            len(self.state.blocks),
            self.state.live is not None,
            self.state.reasoning is not None,
            self.state.thinking is not None,
            self.state.approval is not None,
            self.state.bar is not None,
            self.state.panel is not None,
        )
        fn(*args)
        after = (
            len(self.state.blocks),
            self.state.live is not None,
            self.state.reasoning is not None,
            self.state.thinking is not None,
            self.state.approval is not None,
            self.state.bar is not None,
            self.state.panel is not None,
        )
        # Incremental reasoning/live text chunks mutate already-mounted blocks;
        # RuntimeViewState.flush() repaints those controls directly and the
        # tick loop sends a light page update. Avoid forcing a full app/sidebar
        # rebuild for every streamed token.
        if fn in (self._show_delta, self._show_reasoning) and before == after:
            return
        notify = getattr(self.controller, "notify", None)
        if callable(notify):
            notify()

    # -- RuntimeView --------------------------------------------------------

    def configure(self, snapshot: FrontSnapshot) -> None:
        self._post(self._configure, snapshot)

    def show_panel(self, name: str, view: object) -> None:
        self._post(self._show_panel, name, view)

    def close_panel(self) -> None:
        self._post(self._close_panel)

    def show_notice(self, text: str) -> None:
        self._post(self._show_notice, text)

    def show_user(self, text: str, images: Sequence[object] = ()) -> None:
        self._post(self._show_user, text, tuple(images))

    def show_reasoning(self, text: str) -> None:
        self._post(self._show_reasoning, text)

    def show_delta(self, text: str) -> None:
        self._post(self._show_delta, text)

    def finish_assistant(self, reply: str) -> None:
        self._post(self._finish_assistant, reply)

    def show_usage(self, detail: Mapping[str, object]) -> None:
        self._post(self._show_usage, detail)

    def show_review(self, text: str) -> None:
        self._post(self._show_review, text)

    def show_tool(self, detail: Mapping[str, str], view: object = None) -> None:
        self._post(self._show_tool, detail, view)

    def tool_started(self, tool: str) -> None:
        self._post(self._tool_started, tool)

    def tool_finished(self) -> None:
        self._post(self._tool_finished)

    def turn_started(self) -> None:
        self._post(self._turn_started)

    def turn_finished(self) -> None:
        self._post(self._turn_finished)

    def show_model(self, selection: str | None) -> None:
        self._post(self._show_model, selection)

    def set_review(self, enabled: bool) -> None:
        self._post(self._set_review, enabled)

    def set_model_labels(self, labels: Mapping[str, str]) -> None:
        self._post(self._set_model_labels, labels)

    def load_history(self, messages: Sequence[Message]) -> None:
        self._post(self._load_history, list(messages))

    def close(self) -> None:
        self._post(self._close_view)

    def exit(self) -> None:
        self.close()

    # -- UI-thread implementations -----------------------------------------

    def _configure(self, snapshot: FrontSnapshot) -> None:
        self.state.apply_snapshot(snapshot)

    def _show_panel(self, name: str, view: object) -> None:
        if not isinstance(view, PanelView):
            self.state.add_notice(f"(unsupported panel view for {name!r})")
            return
        if view.kind == "bar":
            self.state.panel = None
            self.state.bar = (name, view)
            if name == "approval":
                notice = ApprovalNotice(
                    id=f"{self.ref.runtime}:approval:{int(time.time() * 1000)}",
                    runtime=self.ref.runtime,
                    view=view,
                    tool=_approval_tool(view.question),
                    session=self.state.session,
                )
                self.state.approval = notice
                self.state.state = "waiting"
                self.state.thinking_hide()
                self.state.pending_questions.append(view.question)
            return
        if self.state.bar is not None:
            self.state.add_notice(f"(panel {name!r} waits: answer the bar first)")
            return
        self.state.panel = (name, view)
        if view.kind == "info":
            self.state.bar = None

    def _close_panel(self) -> None:
        bar, self.state.bar = self.state.bar, None
        self.state.panel = None
        if bar is not None and bar[0] == "approval":
            self.state.approval = None
            self.state.state = "thinking" if self.state.turn_active else "ready"
            if self.state.turn_active:
                self.state.thinking_show()
        if self.state.turn_active:
            self.state.state = "thinking"
        elif self.state.state == "waiting":
            self.state.state = "ready"

    def _show_notice(self, text: str) -> None:
        self.state.add_notice(text)

    def _show_user(self, text: str, images: Sequence[Any] = ()) -> None:
        self.state.add_user(text, images)

    def _show_reasoning(self, text: str) -> None:
        self.state.state = "thinking"
        self.state.show_reasoning(text)

    def _show_delta(self, text: str) -> None:
        self.state.show_delta(text)

    def _finish_assistant(self, reply: str) -> None:
        self.state.finish_assistant(reply)

    def _show_usage(self, detail: Mapping[str, object]) -> None:
        self.state.show_usage(detail)

    def _show_review(self, text: str) -> None:
        self.state.add_review(text)

    def _show_tool(self, detail: Mapping[str, str], view: Any = None) -> None:
        self.state.show_tool(detail, view)

    def _tool_started(self, tool: str) -> None:
        self.state.state = "running"
        self.state.tool = tool
        self.state.thinking_hide()

    def _tool_finished(self) -> None:
        self.state.state = "thinking"
        self.state.thinking_show()

    def _turn_started(self) -> None:
        self.state.finish_assistant("")
        self.state.changes = []
        self.state.selected_change = 0
        self.state.turn_started = time.monotonic()
        self.state.turn_active = True
        self.state.frame = 0
        self.state.state = "thinking"
        self.state.thinking_show()

    def _turn_finished(self) -> None:
        self.state.turn_started = None
        self.state.turn_active = False
        self.state.state = "ready"
        self.state.thinking_hide()
        if self.state.approval is not None and self.state.approval.submitted is not None:
            self.state.approval = None
            self.state.bar = None

    def _show_model(self, selection: str | None) -> None:
        self.state.selection = selection

    def _set_review(self, enabled: bool) -> None:
        self.state.review = enabled

    def _set_model_labels(self, labels: Mapping[str, str]) -> None:
        self.state.labels = dict(labels)

    def _load_history(self, messages: Sequence[Message]) -> None:
        self.state.load_history(messages)

    def _close_view(self) -> None:
        if self._closed_posted:
            return
        self._closed_posted = True
        self.state.closed = True
        on_close = getattr(self.controller, "on_view_closed", None)
        if callable(on_close):
            on_close(self.ref.runtime)

    # -- UI-thread helpers used by workbench/composer ----------------------

    def show_user_now(self, text: str, images: Sequence[Any] = ()) -> None:
        self._show_user(text, images)
        self.controller.notify()

    def show_notice_now(self, text: str) -> None:
        self._show_notice(text)
        self.controller.notify()

    def local_delta(self, text: str) -> None:
        self.state.show_delta(text)
        self.controller.notify()

    def local_turn_started(self) -> None:
        self._turn_started()
        self.controller.notify()

    def local_turn_finished(self) -> None:
        self._turn_finished()
        self.controller.notify()


__all__ = [
    "ApprovalNotice",
    "Dispatcher",
    "FletRuntimeView",
    "RuntimeViewState",
    "TrioLoopAdapter",
]
